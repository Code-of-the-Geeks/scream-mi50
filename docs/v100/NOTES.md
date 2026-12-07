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
Shallow tg unchanged by the context size (272 / 189 at every ctx). pp_3k at 131k: 3,664 / 3,128.
