# Confirmatory analysis: Metal and CUDA

`compare.py` and `analysis/report_details.py` wrote these files from the sealed Metal and CUDA sessions:

- `analysis.json`: every pre-registered and amended analysis number, in strict JSON.
- `summary.md`: the same results as tables, each row labelled measured, calculated or estimated.
- `report_details.json`: power coverage, energy to each primary target, sampled process memory and clock diagnostics.
- `times_lost.json`: copy of the CUDA session's amendment 11 declaration (`confirmatory/times_lost.json`).
- `../../charts/`: the report's seven figures, an SVG and a CSV for each.
- `verify/`: `verify.py`'s reports on the sealed Metal and CUDA sessions.
- `SHA256SUMS`: the SHA-256 of each of these files.

To check the committed analysis, charts and verification records without access to the private `runs/` directories:

```sh
(cd bench/cross-platform/results/confirmatory && shasum -a 256 -c SHA256SUMS)
```

## How they were made

From the repository root, with the sealed inputs at their original paths:

```sh
python3 bench/cross-platform/compare.py \
    --metal bench/cross-platform/runs/metal/confirmatory-20261216 \
    --cuda bench/cross-platform/runs/cuda/cuda-20261217T212322Z/confirmatory \
    --metal-power bench/cross-platform/runs/metal/power/confirmatory-20261216.txt \
    --charts bench/cross-platform/charts \
    --metal-sizes bench/cross-platform/runs/metal/sizes-20261216T172208Z \
    --cuda-sizes bench/cross-platform/runs/cuda/cuda-20261217T212322Z/sizes
python3 bench/cross-platform/analysis/report_details.py \
    --metal bench/cross-platform/runs/metal/confirmatory-20261216 \
    --cuda bench/cross-platform/runs/cuda/cuda-20261217T212322Z/confirmatory \
    --metal-power bench/cross-platform/runs/metal/power/confirmatory-20261216.txt \
    --out bench/cross-platform/results/confirmatory/report_details.json
python3 bench/cross-platform/verify.py \
    bench/cross-platform/runs/metal/confirmatory-20261216 \
    bench/cross-platform/runs/metal/sizes-20261216T172208Z \
    --out bench/cross-platform/results/confirmatory/verify/verify_metal_seals.json
python3 bench/cross-platform/verify.py \
    bench/cross-platform/runs/cuda/cuda-20261217T212322Z --reevaluate 3 \
    --out bench/cross-platform/results/confirmatory/verify/verify_cuda_reevaluate3.json
python3 bench/cross-platform/verify.py \
    bench/cross-platform/runs/cuda/cuda-20261217T212322Z --reevaluate 40 --seed 20261218 \
    --out bench/cross-platform/results/confirmatory/verify/verify_cuda_reevaluate40_seed20261218.json
```

The earlier Metal re-evaluation checks (`verify_reevaluate3.json` and `verify_reevaluate40_seed20261216.json`,
recorded at commit `fbedbc0`) remain unchanged in `verify/`. The analysis uses only Python's standard library, and
its bootstrap is seeded, so a repeat run writes the exact same bytes for `analysis.json`, `summary.md`,
`report_details.json` and all 14 chart files.

## Inputs (measured)

| Input | SHA-256 |
|---|---|
| `runs/metal/confirmatory-20261216/SHA256SUMS`: 100 Metal runs, evaluations and native evaluations (2,534 files) | `cc364ff90b590c3713b57a83feb8dae04bec45e7ba1722f4de3f9098ce4877f0` |
| `runs/metal/sizes-20261216T172208Z/SHA256SUMS`: amendment 4's 12 Metal runs (38 files) | `62fb6edd45be2a2be82eedfe0b5d2e49122d8dbc946f79c06ea52707696ca402` |
| `runs/metal/power/confirmatory-20261216.txt`: the owner's `powermetrics` capture | `9b656a149707e2b3aca01b7c3010c1ed917f50ee9eb496ce27f819cd12b8834e` |
| `runs/cuda/cuda-20261217T212322Z/SHA256SUMS`: parity, 24 tuning trials, 100 confirmatory runs, 60 native evaluations, 12 size runs and `confirmatory/times_lost.json` (4,309 files; `46be7918eda342d3592812181463f16754642101739e501a12a939f83950e6fb` across the 4,308 entries before `times_lost.json`) | `60c2a2d61c073b85e5ce1e352acb8e4622d40dad45531fc49bcb9c9d1264e312` |
| `runs/cuda/cuda-20261217T212322Z/confirmatory/times_lost.json`: amendment 11 declaration | `437eadc9f49ffcf61cdcf8ebd8551c4ee59e906477aec5e8a2cf139243425471` |

The raw sessions are not in git. Their records hold machine identifiers and network addresses, so they are not for
publication as they are.

## Verification (measured)

All `verify.py` passes succeeded with zero problems:
- every sealed file across both Metal sessions (2,534 and 38 files) and the CUDA session (4,309 files) matches its
  `SHA256SUMS`, and none is missing or unlisted (both sessions were sealed before amendment 11 added `MTIMES`);
- each session ran the planned jobs with the exact commands from the committed configuration, and the CUDA session
  passed amendment 8's parity gate at the pinned PufferLib revision;
- in the CUDA confirmatory session, the surviving whole-second file times fit amendment 11's reconstruction in 100 of
  100 runs;
- on Metal, all 60 Track C runs have a native evaluation whose reference side reproduced the Mac evaluator's final
  score, and 43 randomly sampled checkpoints (3 default seed, 40 seed 20261216) matched on re-evaluation;
- on CUDA, re-evaluating the 15 kept tuning checkpoints on the Mac selected trial 13 again, all 60 Track C runs have
  a native evaluation of their final checkpoint, and 43 randomly sampled confirmatory checkpoints (3 default seed,
  40 seed 20261218) were re-evaluated with the Mac evaluator build (`325e9821…8665`) with every field except wall
  time matching.
