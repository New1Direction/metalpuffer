# Reproduce the Breakout study

All paths below are local. Run in Bash. Use a new checkout and a new output
name for each attempt. One trainer runs at a time. Keep other compute off
the device, record any ambient or power changes separately, and leave the
host's normal power settings in place. Use AC and disable sleep. No command
here provisions a machine or submits results.

## 1. Get the exact experiment

The published study is in `bench/head_to_head` on `main`. The
[two engine pins](manifests/sources.json) identify the revisions used for
the measurements. The original MetalPuffer pin predates the study scripts.

For the portable archive, verify the companion checksum on receipt. On macOS
use `shasum -a 256 -c` in place of `sha256sum -c`.

```bash
sha256sum -c review-kit.tar.sha256
mkdir breakout-review
tar -xf review-kit.tar -C breakout-review
cd breakout-review/review
bash restore.sh
cd metalpuffer/bench/head_to_head
git rev-parse HEAD
```

The kit contains this Git branch, a pack of exactly one official PufferLib
revision, the Raylib 5.5 Linux asset selected by the upstream build, validation
inputs and experimental evidence. Restoration validates inventory hashes,
checks out both repositories and generates the instrumented CUDA source
without requiring a GPU. This command performs no training. The kit leaves
the local compiler, system libraries, GPU driver and CUDA toolkit to the
host. It contains no private cloud credentials. For the primary M4 run, use
the same source tree, Python 3.10+ and the macOS command-line tools. The
[recorded build](manifests/build_v2.json) used Python 3.15.3.

To rebuild the review kit, start in a fresh directory. The packager bundles
a local branch named `bench/head-to-head`. These commands create it at the
archived study revision from the history of `main` and fetch the exact
PufferLib commit. Archive bytes can vary with Git version and creation time.

```bash
git clone --single-branch --branch main https://github.com/New1Direction/metalpuffer.git metalpuffer-study
cd metalpuffer-study
git switch -c bench/head-to-head 5deef4c8d9a59b2b1376eeb7f46730a8acc53827
mkdir -p bench/head_to_head/work
cd bench/head_to_head
git init -q work/PufferLib
git -C work/PufferLib remote add origin https://github.com/PufferAI/PufferLib.git
git -C work/PufferLib fetch --depth=1 origin 64e45702080a4fd60873ba0fbd0de6f08a16520b
git -C work/PufferLib checkout -q --detach FETCH_HEAD
python3 portable.py work/PufferLib work/review-kit.tar
```

`portable.py` fetches and checks the [Raylib input](manifests/portable.json)
or uses `PUFFER_RAYLIB` pointing at the matching local tarball. Its SHA-256
was computed from the downloaded release asset. The kit checksum detects
corruption. Verify its origin separately before executing received code.

## 2. Audit the committed observations without a GPU

Run the remaining commands from `bench/head_to_head` unless stated otherwise.
The benchmark and verifier use only the Python standard library.
The optional [typesetting script](output/pdf/render.py) for the static
[review PDF](output/pdf/breakout-m4.pdf) uses ReportLab 5.1.3 in an
isolated Python 3.13 environment. It reads the committed estimates.
It has no role in training, analysis, SVG charts or verification. Separate guides cover the
[historical controls](HISTORY.md), [repeatability](REPLICATION.md) and
[host arithmetic and offline CUDA builds](PORTABILITY.md). The following
commands do not train or tune.

```bash
python3 verify.py
python3 independent_check.py
python3 -m unittest discover -s tests
mkdir -p work
python3 analyze.py --metal raw/metal --metal-rescore raw/rescored \
    --out work/estimates --charts work/figures
diff -ru derived work/estimates
diff -ru charts work/figures
```

The integrity check recomputes scores from the episode files, checks raw
hashes, reconciles job identities and order, verifies selection, reconstructs
clock segments and validates replay and inference records. An integrity
pass permits genuine recorded failures. Look at `withheld` in
[summary.json](derived/summary.json) for comparison eligibility.
For byte-level regeneration use the recorded Python version. On other
versions compare numeric values because standard-library floating-point
reductions and text formatting can differ.

The stable join keys for [runs](derived/runs.csv) and
[checkpoints](derived/checkpoints.csv) are engine, phase, arm and training
seed. An individual run contains `run.json`, the native log, power samples
where available, and `evidence.zip` or a failure record. Each archive stores
exported policies by actual step count, and compressed episode CSV files
with lane, episode, raw score, frames played, decisions and truncation flag.
An MPW uses the native Metal architecture. A `.bin` uses the upstream
recurrent ordering. The matched Metal export is converted to this layout.
Each complete Metal archive also carries the final native checkpoint.
The timing correction and all withdrawn data are in [the audit trail](AMENDMENTS.md).

### Repository regression tests

The [test record](manifests/verification.json) and [complete transcript](raw/verification/repository.log.gz)
come from a clean detached M4 checkout at `3f9dce3`. It built the engine
and examples, ran the gradient, environment and algorithm checks, compiled
the cross-platform harnesses, ran 792 Python tests with no skips, and
checked the new CUDA wrapper on the host over 688,128 transitions.
A separate native Admiral comparison to glibc's `rand_r` does not apply
to the Apple C library. The full reanalysis above reproduced every estimate
and figure byte for byte. The [integration script](tests/check_repository.sh)
exercises legacy code too. Its output includes other game variants whose
measurements are never used in the study. To run the integration checks
on an idle M4, start from the repository root in a **new** checkout.

```bash
caffeinate -ims bash bench/head_to_head/tests/check_repository.sh
```

### Score a saved policy from scratch

This example uses a prespecified smoke seed with a small, low-scoring policy.
It also compares the worker implementation to the unsplit executable.

```bash
bash build_eval.sh
python3 fixtures.py work/fixtures
python3 - <<'PY'
from pathlib import Path
import zipfile
with zipfile.ZipFile("raw/metal/smoke/smoke-A-240101/evidence.zip") as z:
    Path("work/smoke.bin").write_bytes(z.read("2097152.bin"))
PY
python3 evaluate.py --policy puffer:work/smoke.bin --hidden 32 --layers 4 \
    --seed 7240101 --episodes 1024 --out work/episodes.csv.gz --crosscheck
```

The archived M4 mean is 2.6259765625. For `mpw:FILE` and other policies
read the layer count, checkpoint seed and episode count from `run.json`.
The sharded evaluator requires a multiple of four episodes. The full
verification uses the original 128 and 1,024 lane populations.

## 3. Run on a base M4

Use a Mac with an Apple M4, ten GPU cores, 16 GiB unified memory, Apple
Clang with C++20, macOS SDK and Metal. Shaders compile at runtime. No Python
ML library or offline Metal compiler is used. The following first command
checks pins only. The second executes a fresh experiment including builds,
replays and post-run rescoring. Leave the machine free until it exits.

```bash
./run_m4.sh --source-only
./run_m4.sh --out "$PWD/work/m4-run"
python3 package_evidence.py verify work/m4-run
```

For environment verification alone, use a separate directory.

```bash
caffeinate -ims bash verify_parity.sh metal "$PWD/work/m4-parity"
```

The stock audit is expected to record the earlier discrepancy on the
observed build. A full failed report is preserved. A crash is fatal.
Corrected FP16, its JIT inliner and FP32 must pass. The runner regenerates
the action tapes, checks their decompressed bytes, builds the host math
table once and loads it on every training launch. [Build scripts](build_m4.sh)
force a new trainer build. Use a clean checkout for the supporting Make
targets because local objects can otherwise be reused. Source, timing and
training settings are in the archived plans and [design.py](design.py).
`MP_NO_PSO_CACHE=1` excludes the application's persistent pipeline cache.
The OS and driver may still reuse compiled code. The reported build elapsed
times are separate from fresh process clocks.

The archived collection ran the same stages separately so the protocol
and selection could be committed before dependent work. To audit a single
stage, consult [protocol_runner.py](protocol_runner.py). The entry points
share the following sequence.

1. Verify the pinned trees, hardware, 11 replay cases and reference signatures.
2. Build the CPU evaluator. Verify both archived policy readers and the
   uniform control against the unsplit evaluator.
3. Build the instrumented trainers, update diagnostics and profiling tools.
   Check one common two-minibatch update. On CUDA check stock and instrumented
   one-rollout checkpoints.
4. Run every scheduled smoke, tuning, confirmation and thermal job. Save
   the entire launch order before each phase and lock the selected candidate
   after tuning. Keep each partial trial. No replacement seed or early win.
5. Run component timing probes and stochastic action checks separately.
   Reconcile all session records. On M4 also replay the historical evaluator
   checks, re-export complete finals and rescore every archived policy.
6. Write estimates, figures, logs and an inventory. Reopen and verify the
   tar archive before emitting the SHA-256 sidecar.

## 4. Run on one authorized desktop RTX 5090

Use Linux x86-64 with FMA, a single desktop RTX 5090 visible as device 0,
an installed compatible NVIDIA driver and CUDA toolkit supporting native
Blackwell compilation. The previous, **historical** host used Ubuntu 24.04,
GCC 13 and CUDA 12.8. That does not certify a new build. Provide Bash,
Python 3.10+, Git, Make, curl, tar, Clang, GCC/G++, ccache, OpenGL headers,
OpenMP (`libomp5` and GCC support), nvcc, nvidia-smi, NVML development
files, NCCL development files, the CUDA profiler API header
(`cuda_profiler_api.h`), cuBLAS, cuSOLVER and cuRAND. Use the same
CUDA toolkit for `CUDA_HOME` and `nvcc`. Use a working GNU tar with its shared libraries and gzip. Run in an empty results directory
on an idle device. No sudo or remote account action is part of the runner.

From the extracted `review` directory after `bash restore.sh`, the offline
entry point supplies absolute paths to both pinned inputs.

```bash
bash run_5090.sh --out "$PWD/rtx"
python3 metalpuffer/bench/head_to_head/package_evidence.py verify "$PWD/rtx"
sha256sum -c rtx.tar.gz.sha256
```

Alternatively, from `bench/head_to_head` in a clean clone, use the commands
below. Omit `PUFFERLIB` and `PUFFER_RAYLIB` to fetch the two pinned inputs
automatically, or export them as absolute paths first.

```bash
./run_5090.sh --source-only
./run_5090.sh --out "$PWD/work/rtx"
python3 package_evidence.py verify work/rtx
```

The script generates a separate build tree with [prepare.py](prepare.py).
[cuda_build.py](cuda_build.py) invokes the pinned `build.sh` there for
stock, instrumented, inference, diagnostic and profiling binaries. Its
timed builds use the following commands after environment verification.

```bash
cd build/cuda
NVCC_ARCH=native CCACHE_DISABLE=1 bash build.sh breakout puffer_matched --cu --float
NVCC_ARCH=native CCACHE_DISABLE=1 bash build.sh breakout puffer_native --cu
```

Use the top-level runner for data collection. Running a timed binary in
isolation lacks the checkpoint observer, receipt acknowledgements and
sensors. Native CUDA uses bf16 and the matched trainer uses FP32. Both
retain the upstream CUDA environment. The standalone audit uses the
trainer's default contraction behavior. A strict, unfused diagnostic built
by legacy tooling cannot qualify the primary comparison. No switch can
override the gate. A difference in either local behavior or the canonical
CPU signatures terminates the experiment before timing.

If a gate or build fails, retain the new folder and its archive. Inspect
`outcome.json`, `stages.json` and the named stage log. A complete negative
replay also includes `parity.json` and `canonical.json`. After a failed
CUDA replay, a separate [host control](PORTABILITY.md) may also write
`host-control.json` or `control-error.json`. Neither can resume the run.
A failed preflight
may contain only the failure record. External termination such as a host
crash can prevent final packaging. Preserve any partial output as such.

## 5. Join complete sessions on the common M4

The archived M4 tuning block contains a failed run. Using that archive in
the example below will preserve the failure and withhold ratios even if
a future CUDA session qualifies. The procedure also accepts a new,
separately registered M4 collection in place of both references to
`raw/metal`. Do not replace individual failed trials or reclassify this study.

Copy the new archive and checksum back only through an authorized channel.
Use a new directory. The following example assumes the CUDA results are
named `rtx`. A negative or incomplete collection has no paired analysis.

```bash
mkdir -p work/incoming
# Place rtx.tar.gz and rtx.tar.gz.sha256 in work/incoming first.
(cd work/incoming && shasum -a 256 -c rtx.tar.gz.sha256 && tar xzf rtx.tar.gz)
gpu="$PWD/work/incoming/rtx"
python3 package_evidence.py verify "$gpu"
python3 verify.py --metal raw/metal --cuda "$gpu"
bash build_eval.sh
make -C ../.. metalpuffer
python3 rescore.py metal raw/metal "$PWD/work/new-metal-scores"
python3 rescore.py cuda "$gpu" "$PWD/work/new-cuda-scores"
python3 analyze.py --metal raw/metal --cuda "$gpu" \
    --metal-rescore work/new-metal-scores --cuda-rescore work/new-cuda-scores \
    --out work/paired --charts work/paired-figures
```

The analysis requires matching evaluator binaries, unchanged selection
and episode identity for its live timing interpretation. An unqualified
pair has no ratio. Inspect any different replay files and all recorded
failures before interpretation. The paired bootstrap and 2% non-inferiority
rule operate on training seeds, never on the pooled episode count. A
second independent collection should be archived separately from these
results, including when a replication appears faster.
