# Cross-platform benchmark: MetalPuffer and PufferLib 5.0 on Breakout

This directory benchmarks MetalPuffer (this repository, Metal, Apple M4 Mac mini) against PufferLib 5.0 (CUDA, NVIDIA
RTX 5090) on the same Breakout task. It is built so that someone with access to neither machine can check it:
- tests show that the two engines run the same task;
- the plan was fixed before any confirmatory run;
- every run is recorded with its exact command and checksums;
- the analysis runs on any computer with Python 3.10 and nothing else.

| Document | Contents |
|---|---|
| [BENCHMARK_PLAN.md](BENCHMARK_PLAN.md) | The question, tracks, seeds, metrics and analysis. It was frozen on 2026-12-16, before any confirmatory run, and later changes are dated amendments |
| [compatibility.md](compatibility.md) | What each engine computes, item by item, and every way a throughput number could overstate the work done |
| [METHOD.md](METHOD.md) | How each part was built, and how each part was checked |
| [RESULTS.md](RESULTS.md) | The report and the current status. Every number is labelled measured, calculated, estimated or pending |

**Completed on December 18, 2026.** Both engines finished 100 confirmatory runs. The RTX 5090 passed the
amended CUDA parity test. The copy lost sub-second checkpoint times, so both engines use training clocks for
the primary comparison. All 30 decisions agreed under both reconstructed launch-time bounds.
See the [results](RESULTS.md) and [verification instructions](results/confirmatory/README.md).

## Revisions

| | Revision |
|---|---|
| PufferLib | https://github.com/PufferAI/PufferLib, branch `5.0`, commit `64e45702080a4fd60873ba0fbd0de6f08a16520b`. It was the newest commit on 2026-12-15; the newest tag, `5.0-experiments`, is older |
| MetalPuffer | this repository. The benchmark work began at `4df2a6f2745e45a110574d662c6019c99f1531c0`, and every run records the commit it ran |

## Running it

Run every command from the repository root.

### Requirements

- **Metal side:** an Apple silicon Mac with the Xcode command-line tools and Python 3.10 or later. The runner, the
  evaluator and the analysis use only Python's standard library and the system compilers. MetalPuffer gains no
  dependency.
- **CUDA side:** Linux with one NVIDIA GPU and the CUDA toolkit. `runner/doctor.py` checks everything else
  PufferLib's build needs. On Debian or Ubuntu, `--install-deps` installs what is missing.

### Metal

```sh
bash bench/cross-platform/run_metal.sh tuning
python3 bench/cross-platform/runner/select_tuned.py bench/cross-platform/runs/metal/<tuning session> metalpuffer --write
bash bench/cross-platform/run_metal.sh confirmatory
PYTHONPATH=bench/cross-platform python3 -m runner.evaluate bench/cross-platform/runs/metal/<confirmatory session>/*/
PYTHONPATH=bench/cross-platform python3 -m runner.native_eval \
    bench/cross-platform/runs/metal/<confirmatory session>/defaults-*/ \
    bench/cross-platform/runs/metal/<confirmatory session>/tuned-*/
bash bench/cross-platform/run_metal.sh sizes
```

- **Tuning:** Track B, 24 trials, each evaluated as soon as it finishes.
- **Selection:** writes `configs/tuned_metalpuffer.json`.
- **Confirmatory:** Track A, the defaults and tuned arms of Track C, then the sustained block.
- **Evaluation:** every checkpoint, after all training has finished.
- **Native evaluation:** plan amendment 5. Each defaults and tuned run's final checkpoint is played in the Metal port
  on this Mac's GPU, each env paired with the reference env, and the result goes to the run's `native.json`. Run it
  after the evaluation, not alongside it: on the machine that ran the evaluation, its reference side must reproduce
  the evaluator's final score, and it stops if it does not.
- **Sizes:** exploratory (plan amendment 4). Track A at hidden sizes 32, 64, 128 and 256, three seeds each, after
  everything else.

Before it starts, the runner checks the plan's conditions:
- the machine is a Mac;
- Low Power Mode is off;
- no other `metalpuffer` process is running;
- no tracked file has uncommitted changes;
- the binary and the evaluator are built.

It keeps the machine awake with `caffeinate`.

Power needs root, so the runner never captures it. For energy figures, the owner runs this in another terminal for
the whole confirmatory session:

```sh
sudo powermetrics --samplers cpu_power,gpu_power -i 250 -a 0 -o <capture file>
```

### CUDA

On the GPU machine, check out the final benchmark revision and run the script. For an individual recorded run, use the commit listed in its session file.

```sh
git clone --no-checkout https://github.com/New1Direction/metalpuffer.git metalpuffer && cd metalpuffer
git switch --detach 50cf9d99d7d010c50ba4bb1b6f4f1d311a39f5dc
bash bench/cross-platform/run_cuda.sh --install-deps
```

To run unpublished work, check out the desired commit on the Mac and bundle it from the repository root. Replace `gpu-host` with your SSH host and clone the transferred bundle there.

```sh
git bundle create metalpuffer.bundle HEAD
scp metalpuffer.bundle gpu-host:
# then, on the GPU machine
git clone metalpuffer.bundle metalpuffer && cd metalpuffer
```

`run_cuda.sh` runs these stages in order and records each in the session's `session.json`:

| Stage | What it does |
|---|---|
| doctor | checks the machine and installs what is missing |
| fetch | clones PufferLib at the pinned commit and checks every vendored file against it |
| build | builds PufferLib with its own unmodified `build.sh` |
| parity | runs the CUDA parity battery. The session stops if parity fails. Then runs the Admiral battery, which is recorded but stops nothing |
| tuning | runs Track B |
| select | picks the tuned configuration |
| confirmatory | runs the confirmatory runs |
| native | plays each defaults and tuned run's final checkpoint in breakout.cu on the GPU (plan amendment 5) |
| sizes | runs the exploratory model-size block (plan amendment 4) |
| archive | writes SHA256SUMS and MTIMES (every file's checksum and modification time) and a tarball, and prints the commands that copy the session back |

`--resume` continues an interrupted session, and `--dry-run` prints every run without starting any.

Copy the session back with the commands the archive stage prints, run on the Mac in `bench/cross-platform/runs/cuda/`.
Use the printed pax-format tar command to preserve sub-second modification times.

```sh
scp <gpu-host>:<session directory>-records.tar.gz .
ssh <gpu-host> "tar --format=pax -C <the session's parent directory> -cf - <session>" | tar -xpf -
```

Do not copy a session with the Mac's `rsync`: it truncates file times to whole seconds, which cost the session of
2026-12-17 its checkpoint times (plan amendment 11). `verify.py` now checks file times as well as checksums, against
the MTIMES file the archive stage wrote, so a copy that changed them fails.

Then, with the session in `bench/cross-platform/runs/cuda/<session>`:

```sh
PYTHONPATH=bench/cross-platform python3 -m runner.evaluate bench/cross-platform/runs/cuda/<session>/confirmatory/*/
```

### Analysis and verification

```sh
python3 bench/cross-platform/compare.py --metal bench/cross-platform/runs/metal/<session> \
    --cuda bench/cross-platform/runs/cuda/<session>/confirmatory --metal-power <capture file> \
    --charts bench/cross-platform/charts --metal-sizes bench/cross-platform/runs/metal/<sizes session> \
    --cuda-sizes bench/cross-platform/runs/cuda/<session>/sizes
python3 bench/cross-platform/verify.py bench/cross-platform/runs/metal/<session> \
    bench/cross-platform/runs/cuda/<session> --reevaluate 3
```

`compare.py` writes `results/confirmatory/analysis.json` and `summary.md`. With `--charts`, it draws an SVG and
a corresponding CSV for each figure. A side without a session is reported as pending. The
[reproduction commands](RESULTS.md#13-exact-reproduction-commands) also run `analysis/report_details.py` for
energy to each target, process memory and clock diagnostics.

`verify.py` checks each session independently.
- its checksums and its file times;
- that it ran exactly the planned jobs and commands;
- for CUDA, its provenance;
- that each native evaluation (amendment 5) played its run's final checkpoint, and, for a Metal session, that its
  reference side reproduces the final evaluation;
- a sample of evaluations, rerun here.

### Parity

```sh
python3 bench/cross-platform/parity/run_breakout_parity.py --backend metal   # on a Mac
python3 bench/cross-platform/parity/run_breakout_parity.py --backend cuda    # on the GPU machine; run_cuda.sh runs it
python3 bench/cross-platform/parity/run_squared_parity.py                    # on a Mac
python3 bench/cross-platform/parity/run_admiral_parity.py --backend metal   # on a Mac
python3 bench/cross-platform/parity/run_admiral_parity.py --backend cuda    # on the GPU machine; run_cuda.sh runs it
```

The Admiral battery also runs on the CPU (`--backend metal-cpu` runs the port compiled as C++, `--backend cuda-emu`
the CUDA harness on the host emulation): those test the tooling, not a GPU. `--skip-speed REASON` leaves out its
env-only speed runs on a machine busy with other work, and records why.

Each battery writes `parity_report.json`, every run's raw output and SHA256SUMS to
`results/parity/<env>/<backend>/<time>-<commit>/`.

### Tests

```sh
for t in bench/cross-platform/tests/test_*.py; do python3 "$t" || echo "FAILED: $t"; done
```

Most tests need nothing but Python. A few need the Metal GPU or built binaries:
- the parity, `--save-every` and evaluator tests;
- the C reference tests, which run under `make -C bench/cross-platform test`.

`tests/test_admiral_parity.py` runs the Admiral port on the GPU. Set `XP_SKIP_GPU_TESTS=1` to skip it while the GPU is
busy with timed runs.

## Layout

| Path | Contents |
|---|---|
| `configs/` | `tracks.json`: every track's settings, budgets and seeds. `search_space.json`: the Track B space. `tuned_<engine>.json`: written by the selection step |
| `reference/` | PufferLib's files at the pinned commit, copied verbatim, with `MANIFEST.sha256` and PufferLib's license. Also the shims that compile them for the host CPU, and the references built from them |
| `parity/` | the Metal parity harnesses (Breakout, Squared, Admiral, trigonometry) and the battery drivers |
| `cuda/` | the CUDA parity harnesses (Breakout, Admiral), their build scripts, and the host emulation of the CUDA runtime that tests them |
| `eval/` | the independent evaluator: the reference env, plus each engine's own CPU inference code |
| `runner/` | the Metal and CUDA runners and what they share: jobs, process measurement, GPU and power samplers, evaluation, selection, checksums |
| `analysis/` | the dependency-free statistics library, run loading, the plan's comparisons, resources |
| `tests/` | tests for all of the above |
| `results/` | committed results: parity reports, the pilot, Track B summaries, the confirmatory analysis |
| `charts/` | charts made from `results/` |
| `runs/` | raw data, one directory per session. Not committed: each session is sealed with SHA256SUMS and archived |
| `../../examples/puffer_breakout.metal`, `../../examples/puffer_squared.metal` | the Metal ports. They are MetalPuffer env plugins, so they live with the other plugins, and MetalPuffer loads them with `--env-metal` |
| `../../examples/puffer_admiral.metal` | the Metal port of Admiral. It is not a plugin, since the plugin contract cannot express its actions: its parity harness compiles and runs it |

## License

PufferLib is MIT licensed, copyright (c) 2022 PufferAI. The license text is in `reference/pufferlib/LICENSE`.
- The files under `reference/pufferlib/` are unmodified copies.
- Each port names its upstream file and commit and carries PufferLib's copyright notice.
- PufferLib itself is never changed. The CUDA runner builds it from a clean checkout with its own build script.
