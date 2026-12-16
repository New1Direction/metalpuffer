# Confirmatory analysis: Metal side

`compare.py` wrote these files from the sealed Metal sessions. The CUDA side has not run, so every PufferLib number
and every comparison in them is pending.

- `analysis.json`: every number, in strict JSON.
- `summary.md`: the same results as a table, each row labelled measured, calculated, estimated or pending.
- `../../charts/`: the report's charts, an SVG and a CSV for each.
- `verify/`: `verify.py`'s reports on the same sessions.
- `SHA256SUMS`: the SHA-256 of each of these files.

## How they were made

At commit `fbedbc0` on `bench/pufferlib-parity`, from the repository root:

```sh
python3 bench/cross-platform/compare.py \
    --metal bench/cross-platform/runs/metal/confirmatory-20261216 \
    --metal-power bench/cross-platform/runs/metal/power/confirmatory-20261216.txt \
    --charts bench/cross-platform/charts \
    --metal-sizes bench/cross-platform/runs/metal/sizes-20261216T172208Z
python3 bench/cross-platform/verify.py bench/cross-platform/runs/metal/confirmatory-20261216 \
    bench/cross-platform/runs/metal/sizes-20261216T172208Z --reevaluate 3 \
    --out bench/cross-platform/results/confirmatory/verify/verify_reevaluate3.json
python3 bench/cross-platform/verify.py bench/cross-platform/runs/metal/confirmatory-20261216 \
    --reevaluate 40 --seed 20261216 \
    --out bench/cross-platform/results/confirmatory/verify/verify_reevaluate40_seed20261216.json
```

The analysis needs no GPU and only Python's standard library. Its bootstrap is seeded, so a second run wrote the
same bytes for both files and all 14 chart files.

## Inputs (measured)

| Input | SHA-256 |
|---|---|
| `runs/metal/confirmatory-20261216/SHA256SUMS`: 100 runs, their evaluations and native evaluations | `cc364ff90b590c3713b57a83feb8dae04bec45e7ba1722f4de3f9098ce4877f0` |
| `runs/metal/sizes-20261216T172208Z/SHA256SUMS`: amendment 4's 12 runs | `62fb6edd45be2a2be82eedfe0b5d2e49122d8dbc946f79c06ea52707696ca402` |
| `runs/metal/power/confirmatory-20261216.txt`: the owner's `powermetrics` capture | `9b656a149707e2b3aca01b7c3010c1ed917f50ee9eb496ce27f819cd12b8834e` |

The raw sessions are not in git. Their records hold the Mac's serial number, hardware UUID and host name, so they
are not for publication as they are.

## Verification (measured)

Both `verify.py` runs passed with no problem and no note:
- every session file matches its `SHA256SUMS`, and none is missing or unlisted;
- each session ran exactly the jobs, with exactly the commands, that the committed configuration plans;
- all 60 Track C runs have a native evaluation whose reference side reproduced the evaluator's final score;
- 43 checkpoints drawn at random (3 with the default seed, 40 with seed 20261216) were evaluated again with the
  same evaluator build, SHA-256 `325e9821…8665`, and every field but wall time matched.
