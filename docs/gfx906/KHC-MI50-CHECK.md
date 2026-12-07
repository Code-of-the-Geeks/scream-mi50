# k_hc live-lane shuffle mask: MI50 (gfx906) check, 2026-12-07

## Verdict
- Self-test: PASS (4 of 4 checks).
- Greedy A/B old vs new: **NOT identical** (5 of 6 streams identical, `pp_3k` differs at token index 2). **No runtime bit-exact convergence claim.**
- Static comparison: old and new have the same GPU and host machine code apart from the embedded build path (below).

## What and why
`engine/src/hc.cuh`: `k_hc`'s two `__shfl_xor_sync` calls now take `lmask`. This is the fix from v100 commit 25d9e89 (Volta hang: a full
member mask in a warp where only 16 lanes arrive). Under `FNX_HIP`, `lmask` is the constant `0xffffffffu`, as before.

## Untracked build inputs
`fork/gfx906` (3b654b4) did not contain `engine/src/gfx906/`, which `Makefile.gfx906` needs, so a clean checkout could not build. This branch
adds its 8 headers; nothing was skipped. With them the worktree built with no other file copied from the main tree.

## Build
Worktree on branch `gfx906-khc-fix`; `ggml-pinned` beside it.

    ROCM_PATH=/opt/rocm-6.3.4 nice -n 10 make -f Makefile.gfx906 -j4 ENGINE=$PWD/engine B=$PWD/build-gfx906-khcfix MODEL=q35 NCARD=1

18:25:45 to 18:35:44, rc 0. sha256 new `a02682573b6254ec...`, old (`repo/build-gfx906-n1/strata-split-1`) `beb38f262af2d340...`.

## Machine code, old vs new
- GPU: the disassembly of the gfx906 code object is identical in all 15 objects that carry one, including every `k_hc` symbol.
- Host: 21 of 24 objects have identical disassembly. `engine.o` and `engine_common.o` differ only in string-table offsets. `model.o` also
  differs in the length and copy of the `FNX_DIR "/data/expert-routes.bin"` path (`repo-khc` is 4 characters longer) and the resulting addresses.
- `engine/` of the two trees differs only in `src/hc.cuh` (`diff -rq`).

## Self-test
`engine/tools/selftest_main.cpp` linked with the new objects (all but `sfnx.o`), run with the service's environment: `selftest_main 0`

    fnx: FNX_PF_JOBV 6: the prompt path's expert kernel with fitted lanes
    device 0: AMD Radeon Graphics (gfx906:sramecc+:xnack-), 60 CUs, 32.0 GiB
    self-test PASSED in 303 ms: card 0: expert tile, dense product, dp4a, recurrent step against a scalar reference

The in-engine self-test (`FNX_SELFTEST=1`) passed in both A/B loads. Neither covers `k_hc`.

## Greedy A/B
One load per binary, with the service config's args and env, `temperature=0`, same GEN order. tg and pp in tokens/s.

| stream | tokens | old vs new | tg old / new | pp old / new |
|---|---|---|---|---|
| smoke | 32 | identical | 81.9 / 81.6 | 173.0 / 173.6 |
| pp_3k | 64 | **differs at index 2** | 84.0 / 95.5 | 1153.0 / 1150.8 |
| tg_pump #0 | 400 | identical | 82.0 / 81.9 | 81.5 / 81.5 |
| tg_story #0 | 400 | identical | 71.5 / 71.5 | 122.1 / 122.0 |
| tg_pump #1 | 400 | identical | 81.9 / 81.8 | 148.2 / 147.4 |
| tg_story #1 | 400 | identical | 71.3 / 71.4 | 121.9 / 122.3 |

First divergence (`pp_3k`, a repeated sentence to continue; 0-based index 2):

    old ids 16, 24, 15, ...   "1908: The first automatic telephone exchange ..."
    new ids 16, 24, 337, ...  "19th century, 20th century, ..."

The `pp_3k` tg figures are not comparable, as the two texts differ.

### What is and is not known about the divergence
- Inference, not tested: since both binaries run the same instructions, the mask is unlikely to be the cause; run-to-run variation is the
  likelier one. `tg_story` had different draft counts (old 163/318, new 164/321) with identical tokens, so the rounds are not the same in every run.
- Against that: two earlier runs of the old binary (`--spec 2` and `4`, context 131072; 8 tokens kept) gave the same 8 `pp_3k` tokens as today's
  old run. An earlier `--spec 1` run of the old binary differed from them at index 1, so this continuation does depend on how it is decoded.
- Missing control: repeated `pp_3k` runs of old and of new at identical settings. Not run (it needs another service stop).
- Confirmed after the run: `/data/expert-routes.bin` does not exist on this host and the service env does not reference it, so the `FNX_DIR` path-length difference in `model.o` is benign — neither binary can find a routes file and both take the same no-routes path.

## Service timings (host clock, UTC)
Stop 18:38:08 (VRAM used afterwards: 10 MiB). Start 18:46:46, old binary, config unchanged. `/health` ok, `loaded: true`, and one chat completion
("The capital of Australia is Canberra.") at 18:50:38. Down about 12.5 minutes.

Scripts and logs on the host: `~/scream-work/taskP2/` (`gpu.sh`, `ab.py`, `cmp.py`, `logs/`), `/tmp/build-khcfix.log`.
