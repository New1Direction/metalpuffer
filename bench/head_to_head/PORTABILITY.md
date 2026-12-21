# CPU reference portability and offline CUDA checks

**The Linux CPU build did not reproduce the canonical macOS trajectories.**
This is evidence about host arithmetic. No physical RTX GPU was available.
The qualification gate remains closed even if a diagnostic later removes
the discrepancy. The archived [original host tests](raw/host_tests/) and
[GPU comparison plan](BENCHMARK_PLAN.md) distinguish those outcomes.

## Same source, different trajectories

We ran the [same CPU translation unit](../cross-platform/reference/breakout_ref.c)
and the [same 11 tapes](manifests/tapes.json) on the M4 and a disposable
x86-64 Linux guest on that Mac. The guest ran Debian 12 with GCC 12.2.0,
glibc 2.36 and FMA under QEMU 11.1.2 TCG. Both builds used C11, `-O2` and
`-ffp-contract=fast`. Linux also used `-mfma`. See the [build record](raw/host_tests/compiler/environment.json).
There was no guest GPU, network or shared host storage. Guest elapsed times
have no role in a performance comparison.

The [standalone CPU replay](tests/host_oracle.cpp) hashes all discrete
state fields, rewards, terminals and sorted terminal logs, and separately
hashes eight continuous state fields. It also counts episodes and records
first-step ball bits. These are reproducibility fingerprints. The primary
GPU gate independently compares fields and observations at every step.

| Reference cases | M4 episodes | Linux episodes | Discrete signature | Float signature |
|---|---:|---:|---|---|
| Free, 12,288 × 1,024 | 35,377 | 35,395 | Different | Different |
| Lockstep reference, same tape | 35,377 | 35,395 | Different | Different |
| Long, 128 × 36,000 | 808 | 1,935 | Different | Different |
| Walls | 108 | 108 | Same | Different |
| Remaining seven edge cases | 2,749 | 2,749 | Same | Same |

The reference side of the lockstep test runs freely. The **device** is
the side normally resynchronized to it. Replaying that tape twice adds no
independent samples. [arm64 results](raw/host_tests/arm64.json) reproduce
the original CPU signatures in all eleven cases. [Linux results](raw/host_tests/linux_x86_64.json)
differ on four. Neither array is a CUDA result.

### Where the long replay split

The [detailed comparison](tests/host_drift.cpp) records all 4,608,000
canonical lane transitions on the long tape. Each 324-byte row contains
state, reward, terminal, terminal score and length, and all 118 bf16
observations. The first numerical difference occurred on decision **145**
in lane 22. Horizontal velocity differed by one binary32 spacing,
−1.87478542328 vs −1.87478530407. On decision **4,901**, lane 47 recorded
799 vs 792 points. This was the first discrete difference.

| Linux comparison to recorded M4 rows | Free | Restored every decision |
|---|---:|---:|
| Lane transitions with a changed state field | 236,420 | 169 |
| Lane transitions with any discrete difference | 230,248 | 0 |
| Changed rewards | 8,762 | 0 |
| Changed terminal flags | 1,215 | 0 |
| Mean absolute state error | 3.48290 | 2.30 × 10⁻¹² |
| Maximum absolute state error | 580.228 | 3.052 × 10⁻⁵ |
| Mean absolute observation error | 0.027870 | 0 |
| Maximum absolute observation error | 1.007813 | 0 |
| Mean absolute final state drift | 8.45997 | 0 |

Absolute state errors pool different coordinates and velocities only to
summarize the audit. The [underlying report](raw/host_tests/long_drift.json)
also gives per-field counts and worst drift. Replaying the Mac rows on
the Mac produced zero differences. In the restored column Linux starts
each decision in the recorded Mac state. Resetting there suppresses error
accumulation and illustrates why a one-step check is insufficient.

### Two checks on the cause

1. Across 152,505 distinct trig inputs recorded on the canonical long tape,
   Linux differed on 144 sine and 31 cosine results. Replacing just those
   host functions with recorded Mac values removed **all** differences
   on that tape, including the free trajectory. No lookup missed. This
   control uses that trajectory's inputs and cannot qualify an engine.
2. A separate [full-domain test](tests/math_control.c) read no tapes, game
   states, policies, seeds or actions to construct its table. It compared
   the Mac's single-precision trig with binary64 rounded to binary32 on
   every one of 125,829,120 positive binary32 values in [2⁻¹³, 4). It
   stored 1,372,241 [exceptions](raw/host_tests/domain/rounding.bin.xz) and
   checked odd/even symmetry. On Linux the resulting full stream of pairs
   reproduced the [Mac SHA-256](raw/host_tests/domain/exhaustive-arm.txt).
   The [guest log](raw/host_tests/domain/math.txt) and [replay](raw/host_tests/domain/linux_control.json)
   reproduce both Mac signatures on all 11 inputs. This result is bounded
   to the tested domain, compilers and math libraries. The table differs
   from the GPU delta table in function, implementation and representation.

The second control is available in the [5090 runner](cuda_control.py)
**after** a failed native CUDA gate. The failure is written first. Only the
host reference's trig symbols are redirected for the additional comparison.
It reports agreement with the Mac signatures and residual CUDA deviations
in `host-control.json`. The diagnostic never starts a trainer, grants a
pass or changes any measured or archived outcome. An error creating the
diagnostic is recorded separately. A physical GPU must still pass the
unchanged native gate.

## Build evidence without a GPU

We compiled the replay and nine variants of the training source for
`sm_120` with NVIDIA nvcc 12.8.93. The [first guest build](raw/host_tests/compiler/guest-prerequisites.txt)
exposed a missing binutils dependency and missing CUDA profiler header.
After installing the missing files in the guest, the [remaining translation
units](raw/host_tests/compiler/guest-objects.txt) compiled. The [training
input hashes](raw/host_tests/compiler/inputs.json) distinguish unmodified
stock, checkpoint observer, trace, two-minibatch diagnostic and component
profile builds. Both the primary and post-failure replay executables
[linked](raw/host_tests/compiler/linked.txt). The uniform CPU scorer
returned 0.591796875 over 1,024 games, equal to the [Mac fixture](raw/fixtures/check/validation.json).
Agreement on this low-scoring fixture did not imply equal long trajectories.

All nine training and diagnostic executables also [linked successfully](raw/host_tests/compiler/trainer-links.txt)
using the pinned upstream `build.sh`, Raylib 5.5, NCCL 2.26.2, ccache
disabled, GCC OpenMP, LLVM OpenMP and GL. We used NVIDIA development
link stubs for cuBLAS, cuSOLVER, cuRAND and NVML. None of these binaries
was launched. Standard toolkit flags and the upstream Breakout macro came
from the actual upstream script. This is a check of the linker inputs
and exported symbols. The recorded executable digests identify this build
only. They need not match a later build against full runtime libraries.

The offline architecture target follows NVIDIA's [Blackwell compatibility guide](https://docs.nvidia.com/cuda/archive/12.8.0/blackwell-compatibility-guide/index.html).
On an actual 5090 the runner uses upstream's `-arch=native` selection
as documented by [nvcc](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-compiler-driver-nvcc/index.html).
Compilation and linkage cannot verify the driver, kernels, scores or clocks.

## Reproduce the controls

Use the [restored kit](REPRODUCE.md#1-get-the-exact-experiment) or an
equivalent checkout. From `review`, stage an independent directory. Both
host platforms use the same input tree. The environment check does not
require a CUDA device or toolchain.

```bash
bash source_check.sh
export PUFFERLIB="$PWD/PufferLib"
cd metalpuffer/bench/head_to_head
make -C ../cross-platform ref-objs
python3 tests/stage_sources.py "$PUFFERLIB" "$PWD/work/oracle"
bash work/oracle/run_oracle.sh
```

On the M4, produce the optional large intermediate and table from source.
The intermediate is about 1.49 GB before compression. Its content is fully
determined by the CPU implementation and long action tape.

```bash
bash work/oracle/diagnose_host.sh record
bash work/oracle/math_control.sh record
shasum -a 256 work/oracle/angles.bin work/oracle/rounding.bin
```

For the detailed cross-host comparison, place `arm64-rows.gz` and
`angles.bin` from the M4 in the Linux `work/oracle` directory. The second
command below uses the archived table and needs none of the large files.
Use the system C and C++ compilers and GNU linker on x86-64 Linux.

```bash
bash work/oracle/diagnose_host.sh compare
python3 -c 'from pathlib import Path; from cuda_control import load_math; Path("work/oracle/rounding.bin").write_bytes(load_math())'
bash work/oracle/math_control.sh compare
```

On a provisioned Linux development machine with the [listed toolchain](REPRODUCE.md#4-run-on-one-authorized-desktop-rtx-5090)
and `CUDA_HOME` set, these optional offline build checks require no GPU.

```bash
tar xzf ../../../raylib-5.5_linux_amd64.tar.gz -C work
export RAYLIB_INCLUDE="$PWD/work/raylib-5.5_linux_amd64/include"
bash work/oracle/compile_units.sh
bash work/oracle/link_trainers.sh
```

Use [the full runner](REPRODUCE.md#4-run-on-one-authorized-desktop-rtx-5090)
for native device tests. None of the auxiliary checks qualify a GPU.

## Score portability with fixed policies

Two [reader controls and three trained policies](tests/HOST_SCORES.md)
test a different question. What changes when the CPU scoring program is
rebuilt on another host? All original checkpoints stayed fixed. The three
final policies come from the lowest scheduled confirmation seed, 241031.
The five tests used the same observations, carried states, reset schedule
and draws. [Raw output and summaries](raw/host_tests/scores/) retain
all outcomes.

On 20,480 fixed decisions, the two CPU builds chose the same sampled and
greedy actions every time. The largest absolute difference was 0.00005627
in a logit and 0.00001145 in a recurrent state. All five batch-independence
checks passed on both hosts. This test holds the inputs fixed. In free play,
a small change can affect future observations and actions.

In the initial 32 lanes per policy, four of 160 game rows differed, three
in score. The older PufferLib fixture differed on lane 7. Its mean fell
from 760.5625 to 760.34375. The B final differed on lanes 3, 17 and 29,
including two changed scores. Its prefix mean rose from 765.71875 to
780.1875. The remaining three policies matched on these lanes. Redirecting
only the Linux environment’s sine and cosine to the full-domain control
reproduced all 160 Mac rows. This is a diagnostic use of a math library.
No training runs, evaluation rules or primary scores changed.

### Complete final game populations

The [follow-up](tests/HOST_POPULATION.md) extended the same three finals
to all 1,024 original evaluation lanes each. The first 32 lanes agreed with
the earlier unsplit runs in all six conditions. They are included once.
All shifts are Linux minus Mac. A changed row can have an unchanged score
but a different game length.

| Policy | M4 mean | Linux mean | Total points shift | Mean shift | Changed rows | Changed scores | Largest absolute shift in one game |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 853.4102 | 853.4258 | +16 | +0.0156 | 18 | 2 | 30 |
| B | 792.4834 | 793.3711 | +909 | +0.8877 | 24 | 12 | 421 |
| H | 806.2773 | 806.1689 | −111 | −0.1084 | 21 | 13 | 173 |

Across 3,072 games, 63 records differed, 27 in score. **All 3,072**
Linux rows reproduced the Mac rows with just the environment trig control.
That control retained the Linux CPU network. Even the largest observed
shift in the mean was below one point. A small change in a mean can mask
a much larger change in a single trajectory. The three checkpoints come
from one training seed. These data cannot establish quality equivalence
or support a platform correction. [Recorded games](raw/host_tests/scores/population.txt)
and [recomputed comparisons](raw/host_tests/scores/population.json)
include the independent control for every policy.

### Reproduce the score checks

From the unpacked `review` directory after `bash restore.sh`, first run the
following on the M4. As in the main study, use the recorded Apple toolchain.
Use a new staging directory for each attempt.

```bash
bash source_check.sh
export PUFFERLIB="$PWD/PufferLib"
cd metalpuffer/bench/head_to_head
make -C ../cross-platform ref-objs
bash build_eval.sh
python3 tests/stage_sources.py "$PUFFERLIB" "$PWD/work/score-inputs"
python3 host_scores.py stage "$PWD/work/score-inputs"
cp native/shard.c tests/score_population.sh work/score-inputs/
mkdir -p work/score-review
bash work/score-inputs/score_host.sh >work/score-review/arm64.txt
```

Transfer a copy of the staged `work/score-inputs` to a Linux x86-64 host
with GCC, FMA and GNU objcopy. Keep the fixed inputs including the five
`.mac` traces. The scripts recompile all the executables they use. Run
from the directory containing `work` on that host.

```bash
mkdir -p work/score-review
bash work/score-inputs/score_host.sh >work/score-review/linux.txt
bash work/score-inputs/score_population.sh >work/score-review/population.txt
```

Return the two Linux text outputs to the same `work/score-review` as
`arm64.txt` on the M4. Guest console records in the archive also include
the boot and exit lines. Only records between the begin and end markers
enter the comparison.

```bash
python3 host_scores.py summarize work/score-review
python3 host_scores.py verify work/score-review
python3 host_population.py --write work/score-review
```

For direct verification of the archived outputs on either platform,
run `python3 host_scores.py verify` and `python3 host_population.py` with
no folder. The diagnostic summaries compute the sample SD from integer
sums using an 80-digit square root. This avoids a one-bit difference in
the formatted SD between Python 3.10 and 3.15. All episode comparisons,
point sums and checksums remain exact.

## Portable archive rehearsal on Linux

We restored a [specific earlier kit](raw/host_tests/compiler/environment.json)
made at `769caba` on an offline Debian x86-64 guest. This revision includes
the M4 data and the replication tests. Later review materials include these
logs, so a newly assembled kit has a different outer checksum. The guest
used Git 2.39.5, Python 3.11.2 and the same toolkit described above. It
had two virtual CPUs, 5,632 MiB of memory and no GPU.

1. [Restore and audit](raw/host_tests/compiler/kit-restore.txt) checked
   the kit inventory and both pins. Five generated source hashes matched
   the earlier staged build. The archived verifier and the independent
   reconstruction of the 45 survival curves both passed. The production
   replay build ran the C tests and linked the CUDA audit. The final
   Raylib extraction failed because the guest's GNU tar lacked
   `libacl.so.1`. The two unused-variable warnings in the x86 CPU reader
   and the missing optional Git templates are retained in the log.
2. [Extraction after installing Debian libacl1](raw/host_tests/compiler/kit-extract.txt)
   verified the archive and the expanded static library. The kit was
   unchanged. The full inputs and their hashes are in the build record.
3. [Packaged build and scorer](raw/host_tests/compiler/kit-build.txt)
   used the actual `cuda_build.py` and pinned `build.sh` in a fresh
   restoration. All nine executable hashes agreed with the manifest
   written in that build. The local sharded and unsplit CPU scorers
   agreed game by game on both policy formats (32 games each) and a
   uniform policy (1,024). Both source checkouts remained clean.

The [restore](raw/host_tests/compiler/kit-restore.sh),
[extraction](raw/host_tests/compiler/kit-extract.sh) and
[build](raw/host_tests/compiler/kit-build.sh) command records are specific
to a disposable guest with the kit mounted at `/review`. The archive
contains real CUDA sources. The guest used the listed NVIDIA link stubs
and never launched a GPU program. For device execution use the
[5090 instructions](REPRODUCE.md#4-run-on-one-authorized-desktop-rtx-5090)
on a properly provisioned host with the full runtime libraries.
