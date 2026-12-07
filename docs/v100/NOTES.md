# Scream-v100 bring-up — edouble (2x Tesla V100-SXM2 16 GB, sm_70, CUDA 12.9)

Branch `v100` off `gfx906`. Written incrementally; a section without numbers means that step did not run yet.

## 0. Machine
- GPU0 V100-SXM2-16GB (NUMA 0, CPUs 0-13,28-41), GPU1 V100-SXM2-16GB (NUMA 1, CPUs 14-27,42-55), GPU2 Quadro P1000 (display, excluded:
  every run uses `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1`).
- `nvidia-smi topo -m`: GPU0<->GPU1 **NV6** (6 bonded NVLinks, 25.8 GB/s each per direction). 56 threads, 121 GiB RAM.
- The two V100s sit on **different NUMA nodes** — the host-ring buffers of one card are cross-socket for the other.

## 1. Build (`Makefile.v100`)
- `make -f Makefile.v100 -j4` -> `build-v100/strata-split-2`. nvcc 12.9, host g++-13, `-gencode arch=compute_70,code=sm_70`.
- No HIP, no `engine/src/gfx906/` shim: the Makefile lists the CUDA sources explicitly (same set as engine/CMakeLists.txt's CUDA target).
- **Compute paths = FNX_ARCH=60 (the P100 paths), code generated for sm_70.** Upstream's `FNX_ARCH=70` selects the Volta
  tensor-core expert tiles (moe_mma.cu), which have no kernel for this model's repacked experts; the task brief says "no tensor
  cores on these paths". A new macro `FNX_CARD_ARCH=70` is what `check_cards()` demands of the card (model.cpp, 5 lines),
  so the card check still refuses a non-sm_70 GPU.
- `FNX_HOSTRING=1` exactly as upstream's CMake (see section 4: the CUDA tree has no other exchange path).
- Selftest on CUDA: upstream wires `src/selftest.cu` only into the HIP build. `-DFNX_CUDA_SELFTEST=1` calls the same
  `selftest_card()` per card from `check_cards()` when `FNX_SELFTEST=1`; `engine/src/v100/selftest_compat.h` maps the five
  `hip*` calls of the test harness to their `cuda*` twins. Tests, references and tolerances untouched.
- FNX_WAIT_STATS on CUDA: the gfx906 counters live in the HIP shim's spin-wait kernel. On CUDA the cross-card waits are the
  driver's `cuStreamWaitValue32`, which has no timeout (a deadlock would hang, not time out). `engine/src/v100/wait_stats.cpp`
  is linked with `-Wl,--wrap=cuStreamWaitValue32_v2`: each wait is bracketed by two events, the report gives count, total
  stall time, histogram, `stalls_ge_1s` and `pending` (unsatisfied at report time). The gfx906 report in prefill.cu is
  `#if FNX_HIP` now; the CUDA one replaces it. Engine sources otherwise untouched.

## 2. Model
- `/mnt/nvme/modelstore/llm/qwen4-35b-a3b-udxl/Qwen4-35B-A3B-UD-Q4_K_XL.gguf`: 36,239,364,256 bytes, sha256
  `fbb5c8fdc6f1b66b1c478687614428efa688ab34cd25a27e551c30dc6f9f595b` — **verified, matches** (2026-12-07).
- Tokenizer for the drivers: `tools/v100/mkvocab.py` writes vocab.json from the GGUF itself (not committed, 16 MB).

## 3. Build result
- **sm_70 compiles everywhere: no errors in any file.** Only nvcc warnings (`#549-D` "used before its value is set" in
  dense.cuh's lambdas for the SEG=false instantiations — dead branch, 32 warnings, nothing else). STOP condition 7 not hit.
- Wall time: ~40 min at -j4; `kernels_p2` alone ~25 min in cicc (the long pole, as on gfx906).
- One Makefile fix during the build: nvcc does not take `-Wl,...` on the link line -> `-Xlinker --wrap=cuStreamWaitValue32_v2`.
- Binary `build-v100/strata-split-2` (61 MB); `__wrap_cuStreamWaitValue32_v2` linked, the real symbol resolved from libcuda.

## 4. First load (65,536 ctx, spec 2): selftest passes, then the warm-up hangs in the first decode window
- `FNX_SELFTEST=1`: **passed on both cards** — "card N: wmma, expert tile, dense product, dp4a, recurrent step against a scalar
  reference" (selftest.cu unchanged, tolerances unchanged).
- Load: weights placed in 18 s; free VRAM per card: 8,561 MiB after the model, 961 MiB after the arena (the arena takes the rest:
  K/V pool 613 own pages = 117,696 positions, up to 780,864 by lending expert slots). PLE (10,986 MiB) + token_embd locked in RAM.
- Prompt-path warm-up (1,100 tokens, the cuStreamWaitValue32 exchange) **completes**.
- `warm: verify windows ...` (the decode window: kernels store tagged words into host mailboxes and spin on the peer's) then
  **never finishes**: both GPUs at 100 % for >15 min, no window error thrown. Every device spin has a ~2.6 s clock64 timeout but
  per element, so a peer that never writes costs (elements per thread) x 2.6 s per exchange — effectively a hang.
- Not lazy loading alone: cuda-gdb (launched as parent; ptrace_scope=1 forbids attach) showed the main thread in
  `cuModuleGetFunction` (CUDA 12's default `CUDA_MODULE_LOADING=LAZY`, which NVIDIA documents can deadlock spinning
  producer/consumer kernels; upstream's inkling2 engines `setenv(...EAGER)`, the split engine does not). With
  `CUDA_MODULE_LOADING=EAGER` (now in profile-v100.json) the same hang remains.
- Not the host-memory primitive: `tools/v100/probe/hostring_probe.cu` (the engine's pattern: volatile tagged 64-bit stores into the
  other card's page-locked mapped portable mailbox, volatile spin on one's own) **passes** on these two V100s: 4,096 words x 200
  rounds, 18.6 us mean per round trip (fence 20.3 us), 64 words x 1,000 rounds 14.1 us; no timeouts, no torn words.

## 5. Root cause of the hang: a warp-synchronous shuffle in `k_hc` (hc.cuh) — fixed with a live-lane member mask
- cuda-gdb, launched as the parent with `FNX_WARM_PF=0` (upstream's own debugging switch) and EAGER loading, interrupted in the
  hang: on **both** cards the only kernel resident is `k_hc<1, true, false, false>` (the hyper-connection read, 56 blocks x 544
  threads, one grid barrier), and **only the 28 odd blocks** (row group 1) are still resident; the even blocks are gone.
- Row group 1 holds rows 128..259 (LR=256 lo rows + HC=4 inject rows): 132 rows x 4 lanes = 528 live threads of 544. In warp 16,
  lanes 0-15 are the inject rows and run `for (o = 1; o < 4; o <<= 1) acc += __shfl_xor_sync(0xffffffff, acc, o)`; lanes 16-31
  are past the rows and skip both branches. On sm_60 the member mask does not make the warp wait; **from sm_70 on (independent thread
  scheduling) `shfl.sync` waits for every lane the mask names**: the 16 lanes wait forever, the odd blocks never reach the grid
  barrier, the even blocks time out of it (err bit 4) and exit, and the odd blocks stay. No timeout covers a shuffle: a true hang.
- `tools/v100/probe/its_probe.cu` reproduces it in 20 lines: **hangs** built `compute_70 -> sm_70`, **also hangs** built
  `compute_60 -> sm_70` (NVIDIA's documented "Pascal scheduling" opt-in does not cover shfl.sync's mask on CUDA 12.9 — tried
  because it would have needed no source change; Makefile.v100 keeps `PTX ?= 70`), **completes with the right sums** with the fix.
- **Fix (hc.cuh, CUDA only; the HIP build keeps 0xffffffff):** `lmask = __ballot_sync(0xffffffff, live)` taken where the block is
  converged, used as the two reductions' member mask. Liveness is per row = per 4 consecutive lanes and the xor-1/xor-2 reduction
  stays inside those 4 lanes, so the same lanes add the same values in the same order as on a P100: **bit-identical arithmetic**, no
  tolerance or kernel semantics touched. A full warp still gets 0xffffffff. Rebuild: only `kernels_p3.o` (hc_read lives in part 3).
- Note for the Makefile: `kernels_p%.o` depends on kernels.cu only — a header edit needs the part's object deleted by hand.

## 6. Smoke (drive.py, profile-v100.json, 65,536 ctx, spec 2)
- Load 58 s to READY (page cache warm). Selftest passed on both cards (again, with the fix).
- Warm-up: prompt path, verify windows 1..16 rows, draft windows: all complete. Free VRAM per card at READY: **567 MiB** (the arena
  takes the rest by design; the K/V pool grows into expert slots).
- `"The capital of France is"` -> **" Paris. The capital of France is not London. ..."** (32 tokens). STOP mid-reply -> `finish=cancel`. PASS.
- 32 tokens at 201 tok/s (drafts 16/23 accepted), 5-token prompt 13 ms.
- FNX_WAIT_STATS (cuStreamWaitValue32, whole load incl. the 1,100-token warm read): 396 waits, 0 >= 1 s, 0 pending, max 32 ms.

## 7. Bench, 65,536 ctx, spec 2 (tools/v100/bench.py; logs in ~/v100-work/logs/bench-s2-65k.*)
pp = prompt tokens read / read time (the engine's DONE line); tg = generated / decode time. Free VRAM at READY and after depth: 567 MiB/card.

| round | prompt | pp tok/s | gen | tg tok/s | drafts acc/off |
|---|---:|---:|---:|---:|---|
| smoke "The capital of France is" | 5 | — | 16 | 184.1 | 7/12 — " Paris." |
| pp_3k (fresh) | 3,041 | **3,680** | 8 | 164 | |
| pp_3k_b (fresh, other text) | 3,002 | **3,150** | 8 | 163 | |
| tg_shallow (pumps) | 13 | | 395 (EOS) | **272.9** | 273/315 |
| tg_shallow_2 (refrigerator) | 15 | | 512 | **189.3** | 242/381 |
| depth_fill (fresh) | 60,501 | **4,292** | 4 | | |
| depth_decode (49,152 reused + 11,359 read) | 60,511 | 3,505 | 128 | 384 (repetitive text, 113/122 drafts) | |
| needle q1 (fresh read) | 57,115 | 3,959 | 30 | 205 | **PASS** AMBER-HERON-7319 |
| needle q2 (49,152 reused) | 57,119 | 3,101 | 11 | 190 | **PASS** locker 46 |
| needle q3 (fresh read) | 57,116 | 3,940 | 23 | 180 | **PASS** Vellmar |

Needle QA 3/3 at 57k (distinct text: repo docs + man pages, needles at 5/48/88 %, look-alike decoy code at 30 % correctly ignored).

### FNX_WAIT_STATS per request (cuStreamWaitValue32 waits of the prompt path, both cards; the line before each request's slot line)
| request | waits | >= 1 s | pending | max ms | summed stream-wait s |
|---|---:|---:|---:|---:|---:|
| pp_3k (3,041 tok) | 396 | **0** | **0** | 78.8 | 1.56 |
| pp_3k_b (3,002 tok) | 396 | **0** | **0** | 78.8 | 1.55 |
| depth_fill (60,501 tok) | 10,616 | **0** | **0** | 312.5 | 25.8 |
| needle q1/q3 (57k fresh) | 9,912 | **0** | **0** | 323.8 | 25.4 |
| decode-only requests | 0 | — | — | — | — |

There is no gfx906-type queue-sharing deadlock: 0 waits of 1 s or more and 0 left pending in any request (gfx906 two-logical-card
build: 36 timeouts of ~4.5 s per 3k prompt). On CUDA these waits are the driver's stream memory ops with no timeout, so a deadlock
would show as `pending` > 0 and a hang; neither happened in 23,840 + waits. The summed wait time exceeds the read time because
several streams per card wait at once (pipeline waits for the other card's chunk), not stalls.

## 8. Spec 0 vs spec 2 (65,536 ctx)
The engine refuses `--spec 0` with a draft layer loaded ("K must be 1..15 (0 only without a draft layer)"), and its n-gram lookup
drafts are on by default (`--lookup 15`). Pure one-token decode = no `--mtp`, `--lookup 0` (`BENCH_NODRAFT=1`).

| decode mode | tg_shallow (395 tok, EOS) | tg_shallow_2 (512) | decode at 60.5k depth | pp_3k | 60.5k fill |
|---|---:|---:|---:|---:|---:|
| spec 0, no lookup (pure) | **146.2** | **146.2** | 137.9 | — | 4,386 |
| spec 0 + lookup 15 (no MTP) | 221.6 | 147.9 | (413, repetitive) | 3,734 | 4,403 |
| **spec 2 + MTP nextn + lookup 15** | **272.9** | **189.3** | (384, repetitive) | 3,680 | 4,292 |

Spec 2 = +29..87 % over pure one-token decode at shallow depth. The "repetitive" depth_decode prompt (the gfx906 bench's
fill sentence) is n-gram-lookup heaven; the realistic depth decode figures are the needle answers (below).

## 9. Context scaling (spec 2; the arena lends expert slots to the K/V pool past its own pages)
| --max-context | free VRAM/card at READY | K/V own pages (positions) | fill read | fill pp tok/s | needle (fresh read) | needle 3/3 | tg at depth (needle answers) |
|---:|---:|---|---:|---:|---|---|---|
| 65,536 | 567 MiB | 613 (117,696) | 60,501 | 4,292 | 57,115 tok @ 3,959 | **PASS** | 180-205 |
| 131,072 | 385 MiB | 765 (146,880) | 124,301 | 4,113 | 120,972 tok @ 3,921 | **PASS** | 152-183 |
| 262,144 | 383 MiB (369 after) | 763 (146,496) | 250,801 | 3,749 | 241,789 tok @ 3,487 | **PASS** | 122-184 |
| 524,288 | 381 MiB (363 after) | 734 (140,928) | 503,801 | 2,958 | 484,908 tok @ 2,057 | **PASS** | 116-134 |
| **786,432** | 377 MiB (365 after) | 551 (105,792), up to 768,960 by lending | 764,501 | 2,127 | 729,705 tok @ 1,043 | **PASS** | 57-71 |

Shallow tg unchanged by the context size (272-273 / 188-189 at every ctx). pp_3k at 131k: 3,664 / 3,128.
**Max stable context: 786,432** (upstream's own 2x P100-16 GB profile value): loads, fills 764,501 tokens, answers the needle
3/3 at 729,705 tokens, VRAM steady at ~365-377 MiB free per card from READY to the end. Not tried above 786,432 (the pool's
ceiling with every expert slot lent is ~769k-810k positions depending on --max-context).

### Long-context wait stats (the fresh reads > 20k tokens; per request)
| ctx | read tokens | waits | >= 1 s | pending | max wait ms (cumulative) | read s |
|---:|---:|---:|---:|---:|---:|---:|
| 65k | 60,501 | 10,616 | 0 | 0 | 312 | 14.1 |
| 131k | 124,301 | 21,944 | 0 | 0 | 322 | 30.2 |
| 262k | 250,801 | 43,268 | 0 | 0 | 518 | 66.9 |
| 524k | 503,801 / 484,908 | 87,080 / 84,252 | 6 / 136 | 0 | 1,081 / 1,347 | 170 / 236 |
| 786k | 764,501 / 729,705 | 132,392 / 126,732 | 128 / 360 | 0 | 2,534 / 3,510 | 359 / 700 |

Waits of 1 s and more appear only past 262k and grow with depth: one 2,048-row chunk's attention over 500k-760k keys takes
seconds, and the other card's stream waits for it (the wait is for work in flight, every one completes: pending 0, no hang, right
answers). This is not the gfx906 class (waits that never complete and time out at ~4.5 s at 3k tokens): at the 3k prompt there are 0.

## 10. NVLink / P2P (step 4)
- The cards **can** peer: `cudaDeviceCanAccessPeer` 0->1 = 1, 1->0 = 1; `nvidia-smi topo -m` NV6 (6 links x 25.8 GB/s).
- **The engine never uses it on CUDA.** In this tree the card-to-card exchange exists only as `FNX_HOSTRING=1` (page-locked host
  mailboxes): upstream's engine/CMakeLists.txt hard-codes `FNX_HOSTRING=1` for the CUDA target, the CUDA peer-ring sources are not in
  the release (`peer_probe.hpp` is declared but `peer_probe.cu` is absent; `#if !FNX_HOSTRING` survives only in model.cpp's
  IOMMU/BAR1 checks), and `FNX_PEER` / `FNX_PF_RCCL` are compiled only under `FNX_HIP` (engine.cu: "FNX_PEER (AMD only ...)").
  The log says so at every load: "HOSTRING build: ... peer access is never enabled, no peer probe, IOMMU and BAR1 checks skipped".
  => **peer ON vs host-ring cannot be measured in the engine**: only one path exists. Building `FNX_HOSTRING=0` would mean writing
  the CUDA peer ring — a port, out of scope (STOP rule: no kernel semantics hacks).
- What NVLink would buy, measured with `tools/v100/probe/hostring_probe.cu` (the engine's exchange pattern: tagged 64-bit volatile
  stores into the other card's mailbox, volatile spin on one's own; a round = both cards' kernels + host sync, so ~10 us is launch
  overhead):

| words per exchange | host-ring (pinned host, cross-NUMA) | P2P over NVLink (VRAM mailboxes) |
|---:|---:|---:|
| 64 | 13.6 us | 11.5 us |
| 4,096 | 19.6 us | 12.3 us |
| 65,536 | 103.8 us | 25.2 us |

  A decode row's ring sum is N/2 = 1,024 pair-words per card, i.e. the 64-4,096 band: NVLink saves a few us per exchange; with the
  window's ~100 exchanges that bounds the decode gain at roughly 0.3-0.7 ms of a ~7-10 ms round (~5 %). The prompt path's bulk
  exchanges are copy-engine copies and would gain more (4x at 64k words), but they overlap compute already (pp ~3.7k tok/s).
  Worth it only as a later project: a CUDA `FNX_PEER` port (the HIP peer path in src/hip/peer.h is the template).

## 11. llama.cpp, same file, same box (step 6)
- No Qwen4-capable llama.cpp ran here: `~/llama.cpp` (afe77e18f) refuses the GGUF ("unknown pre-tokenizer type: 'qwen4'");
  `/mnt/nvme/qwen4/build-cuda` dies with "Illegal instruction" (built `GGML_NATIVE=ON` on another CPU; this one is a Broadwell
  E5-2690 v4, no AVX-512). Built upstream master `a9d9b7e webgpu : use Taylor series for webgpu ELU, XIELU, and EXPM1 (#33867)` in ~/v100-work/llama.cpp: CUDA 12.9, `CMAKE_CUDA_ARCHITECTURES=70`, native CPU.
- `llama-server -m <UD-Q4_K_XL> -ngl 999 -c 65536 -cb -np 1 -fa on`, with MTP: `--spec-type draft-mtp -md mtp-Qwen4-35B-A3B-Q8_0.gguf
  -ngld 999 --spec-draft-n-max 2`. Everything on the GPUs (12.4 / 15.8 GiB used). Same prompts (tools/v100/llama_bench.py,
  `cache_prompt=false`, temperature 0); figures from the server's own timings.

| | llama.cpp no draft | llama.cpp MTP (n-max 2) | **Scream-v100 spec 0 (pure)** | **Scream-v100 spec 2 (MTP + lookup)** |
|---|---:|---:|---:|---:|
| tg_shallow (pumps) | 81.3 | 106.2 | 146.2 | **272.9** |
| tg_shallow_2 (refrigerator) | 81.1 | 108.8 | 146.2 | **189.3** |
| pp_3k fresh | 2,646 | 2,356 | 3,734* | **3,680** |
| pp_3k_b fresh | 2,930 | 2,562 | 3,249* | **3,150** |
| fresh 60.5k read | 2,579 | 2,116 | 4,386 | **4,292** |
| decode after the 60.5k read (repetitive) | 65.2 | 96.8 | 137.9 | 384 (lookup) |
| max context on 2x16 GB | 65,536 set (fits) | | | **786,432 (needle 3/3 at 730k)** |
\* the spec-0-with-lookup load; pure spec 0 did not rerun pp (the prompt path does not depend on the draft mode).

Scream-v100 vs llama.cpp, best of each: **decode 1.7-2.6x** (189-273 vs 106-109), **prompt 1.2-1.7x** (3,150-3,680 vs
2,562-2,930 at 3k; 4,292 vs 2,579 at 60k), and 12x the context.

## 12. Results summary (definition of done)
| gate | result |
|---|---|
| sm_70 compile | **clean**, every file (32 nvcc warnings, same dead-branch pattern). Makefile.v100, no HIP/gfx906 shim |
| model | UD-Q4_K_XL, sha256 fbb5c8fd...9f595b **verified**; served this tier (no Q4_K_M fallback needed) |
| FNX_SELFTEST=1 | **pass, both cards** (wmma, expert tile, dense product, dp4a, recurrent step) — tolerances untouched |
| Volta bug found + fixed | k_hc full-mask `__shfl_xor_sync` from 16 of 32 lanes -> hang under ITS; live-lane mask, bit-identical math |
| FNX_WAIT_STATS, pp_3k | **0 waits >= 1 s, 0 pending** (396 waits, max 79 ms) — no gfx906 queue-sharing deadlock |
| tg spec 0 / spec 2 | 146.2 / **189.3-272.9** tok/s (65k ctx; unchanged up to 786k ctx at shallow depth) |
| pp_3k fresh | **3,150-3,680** tok/s |
| depth | 60.5k fill 4,292; 124k 4,113; 251k 3,749; 504k 2,958; 765k 2,127 tok/s |
| max stable ctx | **786,432** (~365-377 MiB free/card throughout) |
| needle QA | **3/3** at 57k, 121k, 242k, 485k and **730k** |
| smoke | "The capital of France is" -> **" Paris."**; STOP -> cancel |
| NVLink | P2P capable (NV6) but **the engine's CUDA tree is HOSTRING-only** — no peer path to switch on; probe: P2P 1.2-4x faster per exchange, est. <= ~5 % decode gain |
| llama.cpp same file | no-draft 81 / MTP 106-109 tg, 2,356-2,930 pp_3k — Scream-v100 wins by 1.7-2.6x tg, 1.2-1.7x pp |

### Reproduce
```sh
make -f Makefile.v100 -j4                                    # build-v100/strata-split-2 (~40 min, kernels_p2 ~25 min)
python3 tools/v100/mkvocab.py <model.gguf> ~/v100-work/prep/vocab.json
cd tools/v100 && python3 drive.py --profile profile-v100.json --prompt "The capital of France is" --max-new 32 --stop-test
BENCH_SPEC=2 BENCH_CTX=65536 BENCH_FILL=5500 BENCH_ROUNDS=smoke,pp,tg,depth,needle BENCH_NEEDLE=<mkneedle.py 60000 out> python3 bench.py
BENCH_NODRAFT=1 BENCH_SPEC=0 ... python3 bench.py          # pure one-token decode
```
Runtime env that matters: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1` (the P1000 display card stays out),
`CUDA_MODULE_LOADING=EAGER` (not the cause of the hang, kept: lazy loading is documented to deadlock spinning kernels),
the rest is upstream's 2x P100-16 GB profile (`FNX_ARENA=1`, `FNX_EXPERT_RAM_GIB=0`, ...) plus `FNX_PLE_RAM=1`.

### Follow-ups
- Audit the other P100 kernels for the same full-mask-in-divergent-code pattern (compute-sanitizer `--tool synccheck` on a
  one-card tool such as moe_tile_test); everything this bench touches runs, but paths not exercised here (batched lanes --batch > 1,
  FNX_DFLASH2, CPU experts) are unverified on sm_70.
- Makefile.v100: `kernels_p%.o` should depend on the .cuh headers.
- A CUDA `FNX_PEER` (NVLink) exchange, if the ~5 % decode headroom is wanted.
