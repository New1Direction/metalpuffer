# Can an independent run reproduce the M4 results?

There are three distinct checks. Recomputing a statistic from existing
logs requires no GPU. Repeating a replay or rescoring a saved policy starts
with fixed inputs. Learning a new policy exercises the trainer and its
runtime choices, which can differ even for identical seeds.

## Independent calculation

```bash
cd bench/head_to_head
python3 independent_check.py
```

The [standalone calculation](independent_check.py) imports only the Python
standard library. It processes all 90 confirmation runs and 30 sustained
runs, directly reading the episode ZIPs, event clocks and verification
receipts. It works with integer nanoseconds and exact rational means,
rates and survival probabilities. It reconstructs the 45 Kaplan–Meier
curves, risk sets, medians and confidence limits from the five thresholds,
three clocks and three configurations. It also checks the independently
bootstrapped final-score mean intervals, final scores, learning curves and
steady rates against the archived estimates. Both Python 3.10 and 3.15
reproduced them. This checks arithmetic and aggregation. It uses the same
recorded events and cannot detect unrecorded work.

## Rebuilding from a portable archive

A first clean extraction exposed a missing parent directory in the
source generator. Commit `945458a` creates it before preparing sources.
[The regression test](tests/test_review.py) starts with an absent build
directory. A clean copy of the resulting kit on the study M4 was able
to restore the sources, verify both Git histories, and build and execute
the environment gate, matched update diagnostic and 15-job smoke block.

- [The restored plan](raw/replication/smoke/plan.json) had the same jobs
  and all 31 recorded training artifacts had identical SHA-256 digests
  to [the original](raw/metal/smoke/plan.json). Those inputs include
  the generated kernels, binaries, math library, protocol and observers.
- The [four 11-case replays](raw/replication/) reproduced all per-case
  fields, including the stock failure. The two earliest reports predated
  the JIT metadata field. The original corrected FP16 audit also used
  the earlier pre-JIT harness, with a different executable hash. The
  independent update report reproduced exactly.
- Every repeated smoke job completed and passed inference checks. These
  17,280 games are replication data only. All three matched FP32 policies
  and their final episode archives were byte-identical. All twelve hybrid
  policies and their final episode archives differed. Their logged losses
  first differed at iterations 2–5. Both processes selected the same
  single-encoder rollout path in each pair. See the [pairwise comparison](raw/replication/comparison.json).

The [separate development diagnostic](tests/REPEATABILITY.md) specified
72 from-scratch launches before measuring repeatability with a fixed
rollout path. It uses the three development seeds, all four hybrid
candidates and two repetitions per setting. The trainer's [CPU control](../../src/ppo.mm#L844)
selects a [work split](../../src/cpu_mingru.mm#L1377) based on observed
worker rates when set to automatic. The fixed fraction is subject to
rounding. Disabling CPU sharing also disables its deferred work.

| CPU share setting | Work assignment | Identical at 7 | Identical at 16 | Unequal values at 16, range | Max absolute difference at 16 |
|---|---|---:|---:|---:|---:|
| Automatic | Next free worker | 0/12 | 0/12 | 7,683–14,084 | 0.09418 |
| Fixed 25% | Next free worker | 0/12 | 0/12 | 7,715–14,084 | 0.09006 |
| Disabled | No CPU work | 12/12 | 12/12 | 0 | 0 |
| Automatic | Cyclic | 0/12 | 0/12 | 7,684–14,148 | 0.10574 |
| Fixed 25% | Cyclic | 12/12 | 12/12 | 0 | 0 |
| Disabled | No CPU work | 12/12 | 12/12 | 0 | 0 |

Each cell compares the **two launches within a condition**, never weights
between different architectures. All 144 jobs completed. Ranges cover
networks with different parameter counts. Under [the original assignment](raw/repeatability/summary.json),
the displayed average adaptive CPU share was 28.3–33.7% for synchronous
work and 50.3–64.3% for lagged work. Both shares displayed 25.0% for
every fixed-fraction job. Rounding to 0.1 percentage point conceals
small differences. No CPU shares were reported in the disabled condition.

### Why did fixed 25% still vary?

The original [worker loop](../../src/cpu_mingru.mm#L1277) assigns each
chunk to the next available thread. Workers accumulate partial gradients
locally. [The final summation](../../src/cpu_mingru.mm#L1353) visits those
partials in worker order. Different chunk assignments therefore change
the grouping of floating-point additions even at a fixed total CPU share.

After the first block we [specified one more control](tests/STATIC_ASSIGNMENT.md)
and repeated its entire schedule. A separate executable makes the
[one loop change](static_chunks.py) that assigns each worker the same
chunks in cyclic order. At 25%, **all 12 pairs then matched at both
checkpoints**. The automatic split still varied, with 27.1–30.0%
synchronous and 45.4–61.8% lagged shares. All 24 CPU-disabled launches
also matched their counterpart from the first build at both checkpoints.
[Raw control records](raw/static_assignment/) include the two exports
per job and native logs.

This isolates an effect of work assignment in these short tests. It does
not establish universal determinism. Automatic scheduling remains part
of the measured B and H recipes. A repeated hybrid training seed alone
cannot be expected to reproduce a particular set of weights. Rerunning
the archived weights on the common CPU did reproduce every measured
score. Neither diagnostic altered a primary binary, seed, statistic
or confidence interval.

## Repeat on an M4

Start inside `bench/head_to_head` in a new [restored kit](REPRODUCE.md).
Run this block instead of the large confirmation study to replicate the
checks above. The development control uses the identical trainer binaries
with CPU split logging enabled. It cannot supply any performance result.

```bash
./run_m4.sh --source-only
out="$PWD/work/replicate"
caffeinate -ims bash verify_parity.sh metal "$out"
bash build_eval.sh
python3 fixtures.py "$out/fixtures"
bash build_m4.sh
bash build_diagnostic.sh
bash build_profile.sh
bash build_sampler.sh
caffeinate -ims python3 diagnostic.py metal "$out/diagnostic"
caffeinate -ims python3 session.py metal smoke --out "$out"
python3 - <<'PY'
from pathlib import Path
from common import dump
from repeatability import restored
base = Path("work/replicate").resolve()
data = restored(base)
dump(base / "comparison.json", data)
print(data["identical_artifacts"], "of", data["artifacts"], "identical")
PY
caffeinate -ims python3 repeatability.py record --gate "$out" --out "$PWD/work/repeated"
python3 repeatability.py verify --gate "$out" --out "$PWD/work/repeated"
bash build_static.sh
caffeinate -ims python3 repeatability.py record --cyclic --gate "$out" \
    --out "$PWD/work/fixed"
python3 repeatability.py verify --gate "$out" --out "$PWD/work/fixed"
python3 - <<'PY'
from pathlib import Path
from static_chunks import cross
print(cross(Path("work/repeated"), Path("work/fixed")))
PY
```

Without an M4, `python3 repeatability.py restored` and
`python3 repeatability.py verify` check the committed data.
The default `python3 verify.py` includes the cyclic control. See also the
[host score portability tests](PORTABILITY.md#score-portability-with-fixed-policies).
