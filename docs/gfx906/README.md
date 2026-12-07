# Scream-MI50: running the Scream engines on one AMD MI50 (gfx906)

Port of [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100) (MIT) from
CUDA/sm_60 to HIP/gfx906 via ROCm 6.3.4 — the P100's no-tensor-core compute paths map
almost one-for-one onto Vega 20, and where they don't, gfx906 is *better*: native
`dp4a` (`v_dot4_i32_i8`) and packed fp16 (`v_pk_fma_f16`) replace their emulations.

Target hardware: single MI50 32 GB (gfx906), 30 GB host RAM, ROCm 6.3.4. Both logical
cards of `strata-split-2` map to device 0 (`FNX_PEER=0 FNX_PF_RCCL=0`, `FNX_HC_GRID=30`).

## Status (2026-12-07)

| | |
|---|---|
| Engines link for gfx906 | ✅ `strata-split-2` (+32g variant), `q4e` |
| Correct answers on MI50 | ✅ smoke: prompt→'Paris', long answers sensible, STOP→cancel |
| Decode | ✅ **~70 tok/s shallow, ~62 tok/s at 88k depth** (no MTP; lookup drafts only) — matches llama.cpp's MTP-tuned 72 t/s and beats its depth curve (45@66k, 30.7@132k) |
| Cached-prefix reuse | ✅ 528 tok/s re-prefill of the new part |
| Fresh prefill | ❌ ~33–37 tok/s vs llama.cpp's 919 — under investigation (expert-tile self-test fails on gfx906: 1317/4320 values wrong; engine falls back to normal layer split) |
| Kernel self-test | ❌ expert tile check failing; fix in progress |

Known model-file constraint: the Qwen4-35B-A3B Q4_K_M GGUF needs two small patches to
load (PLE lookup table is Q5_0 — gather branch added, bit-exact vs gguf-py; no `blk.40`
MTP tensors — `--mtp` made optional, `--spec 0 --lookup 15`).

## Layout

- `docs/gfx906/PORTMAP.md` — per-file CUDA→gfx906 verdicts, intrinsics inventory, strategy.
- `docs/gfx906/SPIKE-RESULTS.md` — probe kernels: compile + launch + CPU-verified (bit-exact MoE tile loader).
- `docs/gfx906/PORT_NOTES.md` — every substantive change vs upstream, exact build commands, runtime surgery list.
- `docs/gfx906/BUDGET.md` — measured VRAM/RAM budget for one MI50 + realistic context sizing (~128k).
- `patches/gfx906/` — port diff vs upstream commit `20e8f0b` + the Task-E source patch.
- `tools/gfx906/bringup/` — stdio line-protocol driver, profile, bench script, guarded smoke test.

## Build (ROCm 6.3.4)

```sh
export ROCM_PATH=/opt/rocm-6.3.4
make -f Makefile.gfx906 -j4 MODEL=q35 B=$PWD/build-gfx906   # ~12-15 min; -j4 max on a 30 GB RAM box
# link must use: -L/opt/rocm-6.3.4/lib -Wl,-rpath,/opt/rocm-6.3.4/lib
```

## Attribution & license

Upstream MIT license retained (`LICENSE`, `NOTICE.md`); port work (C) Code of the Geeks,
same MIT terms. This branch (`gfx906`) is based on upstream `20e8f0b`; `main` tracks upstream.
