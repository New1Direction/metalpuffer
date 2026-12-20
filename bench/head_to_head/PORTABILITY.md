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
