<div align="center">

# 😱 Scream MI50

**The Scream engines on one AMD MI50 (gfx906). Same trick, different retired card.**

A fork of [Scream-P100](https://github.com/Megla123/Scream-P100) (MIT) — big MoE serving engines
ported from CUDA/sm_60 to HIP/gfx906 via ROCm 6.3.4. On one 32 GB MI50 it runs
**Qwen4-35B-A3B UD-Q4_K_XL faster than llama.cpp does on the same card**:

| | llama.cpp (same card, MTP) | **1x MI50 32 GB** (`strata-split-1`, spec 2) | **2x MI50 16 GB** (`strata-split-2`, spec 2) |
|---|---:|---:|---:|
| ✍️ Writing | 72 tok/s | **82 tok/s** | **142 tok/s** |
| 📖 Reading (fresh) | 919 tok/s | **~1,150 tok/s** | **~1,693 tok/s** |
| 📖 Reading at depth | 714 @88k | **~1,080 @88k** | **~1,633 @55k** |
| ✍️ Writing at depth | 45 @66k, 30.7 @132k | **62-70 flat** | **~207 @55k** |
| Context | 65k practical | **262,144 fits** (~1.1 GiB VRAM spare) | **65,536** (~1.8 GiB VRAM spare/card) |

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![GPU: MI50](https://img.shields.io/badge/GPU-MI50%2032%20GB%C2%B7gfx906-c71f45)
![ROCm 6.3.4](https://img.shields.io/badge/ROCm-6.3.4-c71f45)
![API: OpenAI-compatible](https://img.shields.io/badge/API-OpenAI--compatible-412991)

</div>

Correctness gates passed: kernel selftest (4 checks), draft/expert conversions **bit-exact vs
gguf-py on 2,762,496 values**, needle-in-haystack QA at 83k tokens (3/3), coherent continuations,
STOP mid-stream cancels. Engineering log: [docs/gfx906/PORT_NOTES.md](docs/gfx906/PORT_NOTES.md).

## Quick start (ROCm 6.3.4)

```bash
git clone -b gfx906 https://github.com/Code-of-the-Geeks/scream-mi50.git && cd scream-mi50
export ROCM_PATH=/opt/rocm-6.3.4
# hipcc needs the distro-header pins (see docs/gfx906/README.md); link rpath -> /opt/rocm-6.3.4/lib
make -f Makefile.gfx906 MODEL=q35 NCARD=1 B=$PWD/build-gfx906-n1 -j4   # single-card engine, ~12-15 min
```

Model: [Unsloth Qwen4-35B-A3B UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
(36 GB merged single file; Apache-2.0). Serve through Strata v0.2.9's server with a terminal
config pointing `exe` at `strata-split-1`; bring-up kit and profiles (256k, spec 2):
[tools/gfx906/bringup/](tools/gfx906/bringup/). Runtime for one card:
`FNX_PEER=0 FNX_PF_RCCL=0 FNX_HC_GRID=60 FNX_ARENA=0`, `FNX_SELFTEST=1` once per build.

## What the port changed

- **`FNX_GFX906` shim** (`engine/src/gfx906/gfx906_compat.h`): `cuda* -> hip*`, warp32 semantics
  pinned on wave64, native `v_dot4_i32_i8` / `v_pk_fma_f16` replacing the P100's emulations.
  No `cuda*` symbols renamed; the repo's RDNA HIP branch is not used (needs WMMA).
- **Single-card build (`FNX_NCARD=1`)**: two logical cards on one GPU deadlock on spin-waits
  shared with HIP's hardware-queue multiplexing (36 silent 4.5 s stalls per 3k prompt). One card,
  no cross-card waits: fresh prefill **31x** faster (37 → 1153 tok/s).
- **Q5_0/Q5_K PLE + draft-layer support**, MTP optional (`--mtp nextn --spec 2`), gfx906 accepted
  in `check_cards`, selftest reference fixed (its tolerance was RDNA-only; the kernel was bit-exact).

Everything with numbers and dead ends: [docs/gfx906/README.md](docs/gfx906/README.md) ·
ISA findings: [docs/gfx906/FINDINGS.md](docs/gfx906/FINDINGS.md) ·
dual-MI50 16 GB bring-up: [docs/gfx906/HANDOVER-DUAL-MI50.md](docs/gfx906/HANDOVER-DUAL-MI50.md) ·
per-file port map: [docs/gfx906/PORTMAP.md](docs/gfx906/PORTMAP.md) ·
patches vs upstream: [patches/gfx906/](patches/gfx906/).

### Dual-card (2x MI50 16 GB) status

`strata-split-2` now loads and serves end to end on two physical MI50 16 GB cards
(UD-Q4_K_XL, `--max-context 65536`). Cross-card wait-timeouts are **0** across a
3k-prompt and a 55k-depth prompt, confirming the single-GPU-only deadlock class
(HANDOVER-DUAL-MI50.md section 6) does not reproduce with two physical GPUs.

Two bugs surfaced only on this config (both masked on the 32 GB single-card build,
where `ffs` is too large for `sh_in` or for Q6_K half-block repacking to trigger) and
needed a fix in `engine/src/moe.cuh` / `engine/src/engine.cu`: a fixed 32-wide unit
size in the generic down-projection kernel that does not divide K-quant block sizes
(`ERR moe_down: shape or type does not fit the units`), and the generic MoE dispatch
not covering this engine's own `T_Q6_KH` ("Q6_K half-block") type, used only when
card-folding halves `ffs` (`ERR moe: expert type 46 not handled`). The first is fixed
inside the generic kernel, which now tiles in units of the weight type's own block width
(`dn_unit`: 256 for the K-quants, 32 for everything else); `T_Q6_KH` now rides the
existing `p100_moe_rows` kernel, which already supported it.

## Branches & provenance

- `gfx906` — our port (default branch). Based on upstream `20e8f0b`.
- `main` — tracks upstream tip, clean for merges.
- Upstream [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100) (MIT) by Megla123;
  LICENSE and NOTICE.md retained unmodified, the original README preserved in
  [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md). Port work (C) Code of the Geeks, same MIT terms.
  The P100 story — 145 tok/s on two Tesla P100s, `q4e` multi-chat, Inkling 2 — is upstream's;
  support them at [ko-fi.com/megla123](https://ko-fi.com/megla123).
