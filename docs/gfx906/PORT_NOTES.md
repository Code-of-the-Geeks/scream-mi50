# PORT_NOTES — Scream-P100 engines -> MI50 (gfx906, ROCm 6.3.4), Task C (compile-only)

Build copy: `~/scream-work/engine-port/repo/` (copy of ~/scream-mi50 @ 20e8f0b; the real repo is untouched).
Status is at the bottom ("GATE STATUS") and is updated as the build progresses.

## Strategy (as PORTMAP)
`FNX_HIP=1` (host/API half: hipHostMalloc, streams, graphs, hipBLAS) + `FNX_ARCH=60` (the P100 no-tensor-core compute paths)
+ new `FNX_GFX906=1`. The cuda* spellings in the engine are NOT renamed (engine-32g patch anchors match them): a force-included shim maps them.
The repo's RDNA `FNX_HIP` compute branches and the missing Strata `hip_compat` tree are bypassed.

## Substantive changes vs upstream (all inside the build copy)

### New files
| File | Why |
|---|---|
| `engine/src/gfx906/gfx906_compat.h` | The one shim, force-included (`-include`) and reached via `cuda_runtime.h`/`cuda_fp16.h` forwarders. cuda*->hip* runtime macros (incl. `cudaHostAlloc`->`hipHostMalloc`, 3-arg `cudaGraphInstantiate`, template `cudaFuncSetAttribute`); wave64: `__shfl_{xor,up,down,}_sync` -> width-32 `__shfl*` (mask ignored), `__ballot_sync` -> `fnx_ballot32` (half-wave bits), `__any/__all_sync`, `__syncwarp` no-op; `__ldg` plain load; 16-byte `__ldcg(uint4)` (fnx_hip.h's template only does 4/8 B); `__ldcv`; `CUDART_CB`; `__nanosleep`->`s_sleep`; `fnx_globaltimer()`=`wall_clock64()*10`; **`__dp4a`, `fnx_dp4a_vmad`, `fnx_dp4a_xmad`, `ggml_cuda_dp4a` all -> native `__builtin_amdgcn_sdot4` (`v_dot4_i32_i8`)**. Replaces `engine/p100_compat.h` (vmad/xmad PTX emulations, no longer force-included). `__hfma2` is already native `v_pk_fma_f16`, nothing to change. |
| `engine/src/gfx906/{cuda_runtime.h,cuda_fp16.h,cuda_profiler_api.h}` | forwarders to the shim so repo `#include`s resolve unchanged |
| `engine/src/gfx906/cublas_v2.h` | cuBLAS -> hipBLAS (`HIPBLAS_V2`; `CUDA_R_16F`->`HIP_R_16F`; algo ids -> `HIPBLAS_GEMM_DEFAULT`; `cublasSetMathMode` no-op: no tensor ops on gfx906) |
| `engine/src/gfx906/mma.h` | empty `nvcuda::wmma` namespace (gfx906: no WMMA/MFMA). Shadows `src/hip/mma.h` (RDNA-only) because `src/gfx906` is first on `-I`. |
| `engine/src/gfx906/common.cuh` (+`type_traits.cuh`) | stand-in for ggml-cuda `common.cuh` (the real one drags ggml's HIP vendor header whose `__shfl*` macros collide). Provides `ggml.h`, `ggml-common.h` (block structs/tables, `GGML_COMMON_DECL/IMPL_CUDA`), `__vsubss4/__vsub4/__vcmpne4`, e8m0/ue4m3 converters, and `ggml_cuda_type_traits` (copied verbatim from llama.cpp 3cf03257 common.cuh:981-1174, MIT). |
| `Makefile.gfx906` | replaces the CUDA-only CMake (`LANGUAGES CXX CUDA`, CUDA arch checks). Same source list as `engine/CMakeLists.txt` (+`selftest.cu`, which the HIP list adds), same 9-way `kernels.cu` FNX_KPART split, same defines (`FNX_NCARD=2 FNX_ARCH=60 FNX_27B=0 FNX_Q35=1 FNX_HOSTRING=1 FNX_HIP=1 FNX_GFX906=1 FNX_PF_JOB=96`). Copies `vecdotq.cuh` next to our `common.cuh` shim into `build/ggml-shim/` because it uses a quote-include (`"common.cuh"` resolves in its own dir first). Flags: `-O3 -fno-fast-math -ffp-contract=fast` (NOT `-ffast-math`: bit-reproducible sums, CPU_EXACT). |
| `build-gfx906.sh` | build.sh flow for gfx906, incl. `--32g` (see commands) |
| `engine-q4e/build-gfx906.sh` | q4e raw hipcc build |
| `../ggml-pinned/` | `git archive 3cf03257f219afbe7334045ff7c6a06ac68c627d ggml` from ~/llmstuff/llama.cpp-q4 (object store only; checkouts there are at other commits). Headers only. `scripts/gen_iq3s_x.sh` on it reproduces `engine/src/iq3s_x.cuh` byte-for-byte (verified: IQ3SX_MATCH), so the pinned-header contract holds. |

### Edited sources (engine/src)
| File | Change | Why |
|---|---|---|
| `qsa.cuh:431,436`, `topk.cuh:59,64` | `#if FNX_HIP` -> `FNX_HIP && !FNX_GFX906` (both guards) | `__match_any_sync` is 64-lane semantics on wave64; falls to the existing `atomicAdd(&hist[bin],1)` fallback (slower, correct). |
| `kernels.cu`, `moe_mma.cu` (shfl/hip_compat blocks) | `#if FNX_HIP` -> `#if FNX_HIP && !FNX_GFX906` for the two blocks that undef our shuffle macros and redefine them via Strata `hip_compat::` | the Strata tree is not in this repo; our shim owns the macros |
| `moe.cuh:336`, `engine.cu:1527` | `asm("mov.u64 %globaltimer")` -> `fnx_globaltimer()` under `FNX_GFX906` | PTX |
| `dense.cuh:263` | `asm("prmt.b32")` -> `__byte_perm` | PTX (`v_perm_b32`) |
| `hc.cuh:301-303` | PTX `prefetch.global.L2` x3 compiled out under `FNX_GFX906` | no prefetch insn on gfx906 |
| `selftest.cu` | wmma kernel + `test_wmma` + its `tests[]` entry compiled out under `FNX_GFX906`; `h16()` uses memcpy instead of `__half_as_ushort` | no WMMA; overload mismatch in ROCm 6.3 |
| `engine-q4e/src/q4e_win.cuh:3580` (`k_l2`) | PTX prefetch -> volatile load under `Q4E_GFX906` | PTX |

### k_moe_mma / mma_884 decision
`moe_mma.cu` already has `#if FNX_ARCH < 70` -> forwards `moe_gate_up_mma`/`moe_down_mma` to `p100_moe` (FP16 HFMA2 expert kernel) and never includes `moe_mma.cuh` (where the Volta `mma.sync` asm lives). With `FNX_ARCH=60` the Volta kernel is **not compiled**; the p100_moe route is the decision. (If someone builds with `FNX_ARCH>=70 && FNX_GFX906`, the `#else` branch would hit the PTX asm and fail at parse time — intentional hard error.)

### NCARD
`FNX_NCARD` stays compile-time **2** (model.hpp static-asserts `ncard_ok`, `card_split.hpp:13` requires n>=2, the host-ring/gather code is 2-card shaped). The binary is `strata-split-2`. It builds for 2 logical cards; single-MI50 operation is a runtime/host-code job (below).

## Build commands (exact)
```
cd ~/scream-work/engine-port/repo
# primary, plain engine (q35):
make -f Makefile.gfx906 -j4 MODEL=q35 B=$PWD/build-gfx906
# primary, --32g flow (copy of engine/, engine-32g patches, then compile):
bash build-gfx906.sh --32g          # MODEL=q35 default; output build-32g-gfx906/strata-split-2
# secondary:
bash engine-q4e/build-gfx906.sh     # output engine-q4e/build-gfx906/q4e
```
Core compile line (from Makefile.gfx906):
`/opt/rocm-6.3.4/bin/hipcc -x hip --rocm-path=/opt/rocm-6.3.4 -isystem /opt/rocm-6.3.4/include -isystem /usr/include/c++/15 -isystem /usr/include/x86_64-linux-gnu/c++/15 -O3 -std=c++17 -fno-fast-math -ffp-contract=fast -w -fno-gpu-rdc --offload-arch=gfx906 <DEFS> -I build/ggml-shim -I engine/src/gfx906 -I engine/src/hip -I engine/src -I engine/tools -I ggml-pinned/ggml/{src/ggml-cuda,src,include} -include engine/src/gfx906/gfx906_compat.h -include engine/src/hip/fnx_hip.h -c X -o X.o`
Link: `hipcc ... -L/opt/rocm-6.3.4/lib -Wl,-rpath,/opt/rocm-6.3.4/lib --offload-arch=gfx906 -lhipblas -lamdhip64 -lpthread -ldl` (without the -L/rpath, the Ubuntu libamdhip64.so.7 is picked and the binary dies at runtime on `hsa_amd_memory_get_preferred_copy_engine`).
Build use: ~1.5-3 GB RAM per compile job; box has ~13 GB free with :8191 resident -> `-j4` max (a -j6 run was OOM-killed once).

## Task E — required runtime surgery (single MI50) — NOT done here
1. **`model.cpp::check_cards` (HIP branch, ~l.147)**: allow-list is gfx1201/1200/1100-1103 only -> add `gfx906` (`strncmp(prop.gcnArchName,"gfx906",6)`), else the engine refuses the MI50 at start. Also `selftest_decide(...)` runs `selftest_card` on every non-gfx1201 card (set `FNX_SELFTEST=0` or accept the run: wmma case already removed).
2. **Device loops**: `for (c=0;c<NCARD;++c)` / `m.cards[c].dev` in `engine.cu` (111 refs), `engine_common.cu` (88), `prefill.cu` (76), `pf_common.cuh`, `batch.cpp`: both "cards" must map to device 0 *or* NCARD must become 1. Needs `ncard_ok` relaxed to `n>=1` (`card_split.hpp:13`, `model.hpp` static_assert), `NQH % NCARD`, `FF/32>=n` re-checked, and a `-DFNX_NCARD=1` build (target `strata-split-1`; the Makefile has `NCARD=`; CMake-only guards `[234]` are gone here). Rings/`(c+1)%NCARD`/`1-c` neighbour logic must degrade to identity.
3. **Peer sync / probes**: `engine.cu:173` (`peer_decide` / `peer_enable_and_probe`), `hip/peer.h`, `hip/rccl.h` (`engine.cu:27`), `PEER_DEFAULT_ON`: run with `FNX_PEER=0` and `FNX_PF_RCCL=0`; better compile out under `NCARD==1`. `build.sh`'s `nm -D | grep -i peer` guard will fail while those objects link: check `hipDeviceEnablePeerAccess`/`hipMemcpyPeer` references (the ported build-gfx906.sh warns instead of dying).
4. **BAR1/IOMMU**: `check_cards` BAR1 check is skipped by `FNX_HOSTRING=1` (already compiled that way); keep it.
5. **Grid barrier (`hc.cuh`)**: grid sized from `cudaDevAttrMultiProcessorCount` (=60 CUs on MI50) — needs all blocks co-resident; verify occupancy with `hipOccupancyMaxActiveBlocksPerMultiprocessor`, watch for hangs (`FNX_HC_GRID` env exists). `hc.cuh` `__nanosleep` is now `s_sleep 1`.
6. **fnx_hip.h defaults** `FNX_PRECAP=1`, `FNX_CAPTURE_AFTER=2`, `FNX_BATCH_DRAFT=1` were measured on RDNA: A/B on gfx906. Graph capture + `fnx_memcpy` side-stream trick is HIP-generic.
7. **Not-built-on-HIP stubs**: `FNX_VRAM_ELASTIC` (elastic.cpp) and the Store holder/worker (store.cpp) throw on HIP — fine for the 32g path.
8. **engine-q4e**: `Card k[2]` (q4e.cu:790), `cudaDeviceEnablePeerAccess`/`cudaMemcpyPeerAsync` exchange in `q4e_pf_read.cuh:523,565,616-617`, ~77 `k[0]/k[1]` sites: the q4e binary built here is the 2-card binary; one card needs the PORTMAP §2.2 redesign (all rows on one card, exchange stage a no-op).
9. **Correctness**: first run `selftest` (dp4a, expert tile, dense, recurrent) + CPU_EXACT; wave64 `fnx_ballot32` assumes blockDim%32==0 and tid-aligned halves; `__shfl_up/down` pinned to width 32.
10. Retune after correctness: PF_JOB, `__launch_bounds__`, tile sizes (P100-tuned).

## GATE STATUS (final)
- **PRIMARY engine/ MODEL=q35 + --32g: LINKED.** `repo/build-32g-gfx906/strata-split-2` (54 MB, sha256 8104372c...7ee7). All four engine-32g patches (ssd, ssd3, ssd3f, ssd3g) applied unchanged against the CUDA-spelled anchors. Links against `/opt/rocm-6.3.4/lib/libamdhip64.so.6`, libhipblas.so.2. Zero compile errors (warnings suppressed with `-w`).
  Also linked: plain engine `repo/build-gfx906/strata-split-2` (no 32g patches).
- **SECONDARY engine-q4e: LINKED.** `repo/engine-q4e/build-gfx906/q4e` (6.4 MB), 2-card (`Card k[2]`) as-is; additions needed vs. PORTMAP: `__ldcg` (4/8/16-byte) and peer/hostregister name maps in the shim, `k_l2` prefetch asm. `-DQ4E_GFX906=1`.
- Not run (compile-only; card busy). Nothing in ~/scream-mi50 modified (copy only).
- Known link-time note: both binaries still import `hipDeviceCanAccessPeer`/`hipDeviceEnablePeerAccess` (runtime-gated by `FNX_PEER=0`); upstream build.sh's "no peer symbols" check is replaced by a warning. Task E item 3.
- Caveats: flags `-w` hide warnings; the `--32g` rebuild after the last shim edit produced an identical binary hash. Compile times with -j4: plain engine ~12-15 min (kernels_p2 is the long pole), q4e.cu a few minutes.

---
# ADDENDUM — Task E-prep (2026-12-06): single-card surgery + bring-up kit (compile-only, nothing run on the GPU)
Diff of this step vs the Task C state: `~/scream-work/bringup/taskE-prep.diff` (originals: `~/scream-work/bringup/prep-orig/*.taskC`).
Build: `make -f Makefile.gfx906 -j4 MODEL=q35 B=$PWD/build-gfx906-bringup` -> `repo/build-gfx906-bringup/strata-split-2` (log: `~/scream-work/bringup/build-bringup.log`).

## Source changes (all in the build copy, all marked "gfx906 Task E")
| # | File | Change |
|---|---|---|
| 1 | `engine/src/model.cpp` (PLE type check, ~l.1647) | accept `T_Q5_0` for `per_layer_token_embd.weight` (the Q4_K_M quant ships it as Q5_0, 14.08 GB, ne=[128,160003584]) |
| 1 | `engine/src/engine.cu` `Engine::embed_rows` (~l.1497) | Q5_0 branch in the host PLE gather: 22 B blocks (f16 d, u32 qh, 16 B qs); `x = ((qs nibble) | (qh bit j / j+16) << 4) - 16`, `dst = d*x` (low nibbles -> 0..15, high -> 16..31, ggml order) |
| 2 | `engine/tools/sfnx.cpp` (args l.116, load l.1151/1161) | `--mtp` optional: without it `--spec 0` is required and `--batch 1` only; `mtp.emplace` and `e->mtp_attach` skipped when absent |
| 2 | `engine/src/engine.hpp` | `Engine::has_mtp()` |
| 2 | `engine/src/session.cpp` | `Session` accepts K=0 *only* without a draft layer (and K>0 only with one): skips `draft_one` (d1=-1), n-gram lookup drafts still run (`lookup_drafts` already handles d1<0; drafts are "fixed" = empty `Dist`, which the speculative accept handles), else a 1-row window instead of the MTP chain |
| 2 | `engine/src/model.cpp` Q35 geometry check (~l.1595) | **found during this task, not in BUDGET:** the file has `block_count=40` and NO `nextn_predict_layers` -> the old check (`block_count != NL+1 || !has(nextn)`) threw "not Qwen4-35B-A3B's". Now: nextn = 0 if absent; require `nextn<=1 && block_count == NL+nextn`; prints a line when there is no draft layer |
| 3 | `engine/src/model.cpp` `check_cards` HIP branch | under `FNX_GFX906`: accept `gcnArchName` "gfx906" / "gfx906:..." only (the RDNA list kept for non-gfx906 builds). Note: the old `strncmp(...,7)` would NOT have matched "gfx906" (6 chars + ':'), so the length is explicit |
| 3 | `engine/src/model.cpp` self-test | `selftest_decide` runs the self-test on every arch but gfx1201 regardless of `FNX_SELFTEST`; under `FNX_GFX906`, `FNX_SELFTEST=0` now really skips it (loud line). Run once with `FNX_SELFTEST=1` |
| 4 | `engine/src/model.cpp` `Model::Model` ndev check | under `FNX_GFX906`: `ndev==1 && NCARD>1` accepted with a line; every other mismatch still throws |
| 4 | `engine/src/gfx906/gfx906_compat.h` | **logical->physical card map**: logical card c -> device `c % ndev`. `cudaSetDevice/GetDevice/GetDeviceProperties/DeviceGetAttribute/DeviceGetPCIBusId/DeviceCanAccessPeer/DeviceEnablePeerAccess/MemcpyPeerAsync` go through `fnx_*` wrappers. The current *logical* card is thread-local, so `cudaGetDevice` returns the logical id and all per-card caches keyed by it (hc_grid_, IQ tables, smem-set flags, `own_dev` releases, lat_check) stay per logical card. Identity when ndev >= NCARD. `CanAccessPeer` on one physical device -> 0 |
| 4 | `engine/src/hip/fnx_hip.h` | its `cudaDeviceGetPCIBusId` macro skipped under `FNX_GFX906` (the shim owns it) |
| 4 | `engine/src/engine.cu` peer/RCCL decision | when cards share a device (`fnx_phys_ndev() < NCARD`), FNX_PEER / FNX_PF_RCCL are forced "0" (host exchange) whatever the env says |

## Verification done (CPU only)
- **PLE Q5_0 dequant vs gguf-py: bit-exact.** `~/scream-work/bringup/ple-verify/`: `dump_ref.py` (gguf-py from llama.cpp-q4) dumps 256 real rows of `per_layer_token_embd.weight` (rows 0, 1, mid, last + 252 random) + `gguf.quants.dequantize`; `check.cpp` compiles the **Q5_0 branch extracted verbatim from engine.cu** (`q5_branch.inc`) + the engine's `h2f` (`h2f.inc`): `rows=256 dim=128 values=32768 bit-exact=32768 (100%) max_abs_err=0 max_rel_err=0 ref_absmax=1.039`.
- MTP-absent paths (grep): every `mtp_->` dereference is inside `mtp_attach`, `mtp_enqueue[_lanes]`, `draft`, `draft_lanes`, `prefill_draft` or dflash2. `draft`/`draft_lanes` throw on `!mtp_`; `prefill_draft` is only called under `if (mtp_ && ...)` (prefill.cu:2246) and the prompt path skips the last layer's draft-only work on `!mtp_`; `warm_graphs` drafts only `if (mtp_)`; `state_pieces` takes `mtp_ != nullptr`. The callers of `draft` are Session (now skipped at K=0), BatchDecoder (refused without --mtp), fnx_run (not built). FNX_DFLASH2 needs the draft layer (`d2_attach` throws): leave it unset.
- GGUF facts (gguf-py): `qwen4exp.block_count=40`, no nextn key, 0 `blk.40.*` tensors, `token_embd` Q4_K (-> Q8_0 by `convert_small_tensors`, merged tensors present per BUDGET §5.5), PLE Q5_0, `PLE_DIM` 128 matches.
- Protocol: `drive.py --parse-test` ok; `drive.py` against **q4e-mock** (CPU build of the same line protocol, `serve/build_mock.sh`; upstream `serve/test_protocol.py` passes 11/11 against it): 5-token prompt -> T stream -> DONE parsed (tok/s from `decode_ms`), and STOP while writing -> `DONE ... cancel`.

## Residual runtime risks (single MI50 carrying NCARD=2 logical cards) — not fixed, by design of this step
1. **Cross-card device spin waits (highest risk).** `k_ring_big` (`kernels.cu` `rb_signal`/`rb_wait`, ~l.1634-1648) has card c's kernel spin on a flag written by the *other* card's ring kernel (host-ring memory). On one GPU that only completes if both cards' ring kernels are resident at the same time on different HW queues. If the second can't be scheduled (CUs held by the first, or queued behind other work on its stream), the wait runs to its ~4e9-clock timeout (~2-3 s at 1.7 GHz) and sets the error bit -> the engine fails or crawls. Watch for multi-second windows or ring error lines at the first GEN. Real fix = a `FNX_NCARD=1` build (PORT_NOTES item 2: `ncard_ok` n>=1, ring degrades to identity) or the per-device ring short-circuit.
2. **hc grid barrier co-residency** (`hc.cuh` `grid_sync`, 2e9-clock timeout): each logical card's grid = min(60 CUs, cap) blocks, sized as if it had the GPU alone. Two cards' hc kernels in flight on one GPU compete for CUs; a partially resident barrier grid waits for blocks that can't launch. Lever: `FNX_HC_GRID=30` (half the CUs per card) if hangs/timeouts show up.
3. **`cudaMemGetInfo` is per physical device**: both cards see the same free VRAM. Anything that sizes per card from it (FNX_ARENA=1 arena/KV fit loop engine.cu:525-570, expert cache with numeric FNX_EXPERT_RAM_GIB, dflash2, elastic) over-commits ~2x -> OOM. The profile uses `FNX_ARENA=0` + `FNX_EXPERT_RAM_GIB=off` (all experts resident, no free-memory sizing): **keep it**. KV pool there is sized from `--max-context` (131072), BUDGET §2.
4. `cudaDeviceSynchronize` / `fnx_zero_dev` / `fnx_side_stream` (keyed by *physical* `hipGetDevice` in fnx_hip.h) are shared by both logical cards: over-synchronization only (per thread, synchronous), not a correctness issue.
5. Host-ring exchange goes through pinned host memory even though both cards are the same GPU: extra PCIe traffic per layer -> tg/pp ceiling well below a single-card design. Expected; Milestone 1 is "any speed".
6. Per-card buffers are doubled (BUDGET §2 assumes this) and model load runs both cards' upload threads against one device concurrently (fine for HIP, slower).
7. Self-test skipped with `FNX_SELFTEST=0` (contract setting). The wave64 shim (`fnx_ballot32`, width-32 shuffles) has never run: first bring-up should do one `FNX_SELFTEST=1` start; it loops dev<NCARD so it runs twice on device 0 (harmless).
8. `--spec 0` decode is plain 1-row windows except where the n-gram lookup finds a run: tg will be lower than an MTP build. MTP stays Milestone 2 (UD-Q4_K_XL or converting `mtp-Qwen4-35B-A3B-Q8_0.gguf` which IS on disk at /mnt/modelstore/llm/qwen4-35b-a3b/).
9. Direct `hip*` calls in `hip/peer.h`, `hip/rccl.h`, `tools/selftest_main.cpp` see physical ids; peer/RCCL are force-disabled on a shared device so they are not reached.
10. RAM: `FNX_PLE_RAM=1` locks the 14.08 GB Q5_0 PLE table in RAM (+ token_embd). Needs :8191 stopped (BUDGET §3).
11. Serving: `profile-bringup.json` `"drafting": "lookup"` and `"tokenizer"` (dir not created) are for Strata v0.2.9, which is not on this box — unverified. `drive.py` uses its own pure-Python byte-level BPE from the GGUF vocab (`bringup/prep/vocab.json`); the pre-tokenizer regex approximates `\p{L}/\p{N}` with stdlib `re` (valid ids, round-trips; may differ from the canonical split on rare inputs). Don't use it for token-count benchmarks.

## Bring-up kit (`~/scream-work/bringup/`)
| File | What |
|---|---|
| `profile-bringup.json` | profile.json minus `--mtp nextn`/`--draft-vocab`, `--spec 0 --lookup 15`, port 8192 (verified free with `ss -tlnp`; only 100.64.0.6:8191 listens), exe -> `build-gfx906-bringup/strata-split-2`, env incl. FNX_PEER=0 FNX_PF_RCCL=0 FNX_SELFTEST=0 FNX_PLE_RAM=1 FNX_PF_ROWS=2048 HIP_VISIBLE_DEVICES=0 |
| `drive.py` | stdio driver (GEN/STOP/QUIT, token-id csv, INFO/READY/PP/RESUME/T/DONE/ERR), tokenizer from the GGUF vocab, prints decoded answer + tg/pp tok/s from DONE's ms fields; `--parse-test`, `--cmd` (mock), `--stop-test` |
| `run-bringup.sh` | `env` (source: ROCM_PATH=/opt/rocm-6.3.4, LD_LIBRARY_PATH=$ROCM_PATH/lib, FNX_* + the profile's env), `drive` (nohup setsid drive.py -> logs/server.log, logs/server.pid), `serve` (nohup setsid engine on FIFO logs/server.in -> logs/server.out), `status`, `stop`. Refuses without FREE_CARD_CONFIRMED=1, if :8191 listens, if the binary resolves libamdhip64.so.7 |
| `smoke-check.sh` | guard (FREE_CARD_CONFIRMED=1 or `env FREE-CARD-CONFIRMED=1`; also refuses while :8191 listens), then drive.py with a 5-token prompt ("The capital of France is" = 760,6511,314,9338,369), expects DONE + decoded answer + STOP->cancel; PASS/FAIL, logs/smoke.log |
| `prep/mkvocab.py`, `prep/vocab.json` | tokenizer extraction (gguf-py) |
| `ple-verify/` | the PLE check (above) |
| `mock/q4e-mock` | CPU mock of the protocol, for dry runs |
Note: `FREE-CARD-CONFIRMED` is not a valid shell variable name, so `export FREE-CARD-CONFIRMED=1` fails; use `FREE_CARD_CONFIRMED=1` or `env FREE-CARD-CONFIRMED=1 ./smoke-check.sh`.

## GATE STATUS — Task E-prep
- **Compile: LINKED.** `repo/build-gfx906-bringup/strata-split-2` (53.9 MB, sha256 764280f287e488dc..., EXIT=0, no compile errors; `-w` still hides warnings). ldd -> /opt/rocm-6.3.4/lib/libamdhip64.so.6, libhipblas.so.2. New strings present (Q5_0 check, no-nextn line, gfx906 allow-list, ndev==1 line, --mtp optional). The older binaries (`build-gfx906/`, `build-32g-gfx906/`) are untouched and do NOT have these changes. The --32g flow and engine-q4e were not rebuilt (the shim's device map would apply to them on rebuild; identity on >=2 devices).
- **PLE Q5_0 dequant: VERIFIED bit-exact vs gguf-py** (32768/32768 values, max abs err 0).
- **Bring-up kit: present; drive.py protocol: VERIFIED** offline (--parse-test) and against the CPU mock (5-token GEN -> DONE, STOP -> cancel).
- **Not done (by contract):** nothing executed on the GPU, the engine binary was never started, smoke-check.sh not run (guard verified to refuse). Nothing committed. ~/scream-mi50 untouched.
