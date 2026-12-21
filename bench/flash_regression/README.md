# Squared and Duel Arena release checks

**Both checks passed.** A fresh 48-seed comparison met the original
throughput and return rules on both games. A separate Duel experiment
reproduced the same policy and the same completed games in every
matched schedule. Which games entered the last 512 spots still varied.
This explains why identical policies can give different final returns.
It cannot identify the cause of every difference in the original runs.

[Plan frozen before collection](PLAN.md) · [Unmodified runs](shipping.csv) ·
[Schedule replay](diagnostic.csv) · [Download raw evidence](#verify-the-archived-results)

We compared `77bf9b61142ba41c947d04859e01f04006e5091d` with
`2f416582bbbc2fb97e7577a619ef599a8506b1ba`. Both were built in isolated
directories. The production sources in the second commit match the
[research archive](../learning/README.md#audit-the-study) byte for byte.

## Unmodified shipping runs

On an Apple M4 with 16 GB of memory, macOS 26.5.1 (25F80), Apple Clang
21.0.0 and AC power, all 192 measured training processes completed
without a timeout, process error or nonfinite log. The OS reported no
thermal warning at the start or end. These measurements do not include
physical temperature or energy readings.

| Workload | Total M steps/s, old → new | Ratio of medians [95% CI] | Learner M samples/s, old → new | Median final return, old → new |
|---|---:|---:|---:|---:|
| A · Squared | 58.496 → 58.605 | 1.0019 [0.9683, 1.0315] | 58.496 → 58.605 | 0.925 → 0.925 |
| B · Duel Arena | 60.151 → 63.404 | 1.0541 [0.9866, 1.0977] | 30.076 → 31.702 | 0.0770 → 0.0775 |

The [192 rows](shipping.csv) and [summary](shipping.json) use 48 adjacent
pairs per game. Each Squared process completed 400,031,744 steps. Duel
completed 300,023,808, counting both agents. In Duel only the learner
trains. The original criteria compare medians and require a throughput
ratio of at least 0.98 and no decline in final return. **Both games met
both criteria.** The 95% percentile intervals use 20,000 paired resamples.

The absolute rates varied substantially during this session. Duel's
median of within-pair ratios was 1.0029, compared with 1.0541 for the
prespecified ratio of medians. Both intervals for the prespecified ratio
include one, and Squared's includes 0.98. These data do not establish
a speedup or statistically rule out every slowdown above 2%.

The mean paired change in logged return was −0.000042
[−0.000333, +0.000250] on Squared and −0.02344 [−0.10083, +0.05181]
on Duel. Median Elo was 1870.5 before and 1844.5 after. These self-play
leagues evolve separately. The control does not establish equivalent
playing strength against a fixed population.

## Same-work Duel replay

The two source snapshots each supplied the adaptive schedule once on
every seed. This produced 48 comparisons across 24 seeds. The two
directions for a seed are related, so the experiment has 24 independent
training seeds. See the [per-schedule records](diagnostic.csv) and
[totals](diagnostic.json).

| Check | Observation |
|---|---:|
| Matched CPU/GPU partitions | 219,744 |
| Matched CPU worker assignments | 5,055,819 |
| Iterations with matching learning fields, Elo and event sets | 109,872 / 109,872 |
| Completed games covered by the event digests, per build | 447,769,225 |
| Identical native checkpoints and MPW exports | 48 / 48 |
| Identical reported score against the common random opponent | 48 / 48 |
| Iterations with a different arrival order | 109,872 / 109,872 |
| Iterations with a different printed return | 108,056 / 109,872 |
| Pairs with a different final printed return in native order | 47 / 48 |
| Maximum difference after applying either order to both builds | **0** |

For example, on 267015 with the old build's schedule, the two original
returns were 0.51356 and 0.56662. Both came from the same 4,815 completed
games that iteration. Using the old order gave 0.51356 on both sides.
Using the new order gave 0.56662 on both. Those numbers come from a
diagnostic. The shipping results above use the unmodified program's
own order throughout.

## Why the two tests differ

The historical study found a **failed return check** on Duel Arena.
Across 24 paired seeds, median `final_ep_return` fell from 0.056 to
0.030. The two median throughputs rose by 0.59% on Squared and 0.09%
on Duel. The study also recorded 48 fixed-schedule pairs with identical
policies. In 35 pairs, the last reported return still differed. The
[study archive](../learning/README.md#audit-the-study) keeps those rows
under `bench/learning/derived`. They remain separate from the release test.

The [trainer](../../src/ppo.mm) averages the last 512 completed games.
Duel's [GPU writes](../../shaders/envs.metal) acquire slots using an
atomic increment. Identical actions and outcomes can reach those slots
in different orders. A second source of variation is real training
nondeterminism. [Automatic CPU sharing](../../src/cpu_share.mm) responds
to timings, and [CPU workers](../../src/cpu_ppo.mm) dynamically claim
chunks. Both affect floating-point reductions.

The two tests answer different questions.

1. **Shipping.** The original A and B commands use the normal adaptive
   split and native return window. Each version runs once per seed
   and game. A and B use 48 paired seeds, 266001–266048, with exactly
   24 first positions per version per game. The public summaries use
   [the original parser](../summarize.py). Timing, return and Elo come
   directly from the trainer. Setup uses 266000 only.
2. **Duel diagnostic.** On 267001–267024, record the work assignments
   from one version and replay them on the other, then reverse direction
   in balanced order. Setup uses 267000. The [temporary instrumentation](instrument.py)
   records partition and worker IDs and tags the telemetry with a lane ID.
   No trained data goes into the schedule. Every policy trains from scratch.
   The comparison covers every logged learning update and Elo, native and
   MPW checkpoint bytes, and the digest of each iteration's complete game
   records sorted by lane occurrence and lane ID. It saves all final
   events in arrival order. The audit reconstructs both native windows
   before applying each observed order to both sets of games. A separate
   unmodified evaluator plays 1,024 stochastic games against a seeded
   random policy. This tests repeatability against that opponent only.

The [frozen plan](PLAN.md) requires both checks. Diagnostic timings and
reordered scores cannot substitute for any shipping result.

## Reproduce

Use a full Git checkout. Both engine pins must be available locally.
The shipping tests need the same Apple M4 with nine CPU training threads,
on AC power, with other workloads idle. Run from the repository root.
All output directories must be new. The scripts retain setup runs and
process failures. They refuse to replace existing evidence.

```bash
cd bench/flash_regression
python3 test_audit.py
work=$(mktemp -d "${TMPDIR:-/tmp}/flash-regression.XXXXXXXX")
for kind in shipping diagnostic; do
  python3 run.py build "$kind" "$work"
  caffeinate -ims python3 -u run.py setup "$kind" "$work"
  caffeinate -ims python3 -u run.py run "$kind" "$work"
done
python3 audit.py "$work/evidence" --write
python3 audit.py "$work/evidence"
```

The final command recomputes every summary from raw ZIP members. An audit
can check a single section with `--section shipping` or
`--section diagnostic`. A failed original threshold exits nonzero, even
if the diagnostic passes. The diagnostic works only on the temporary
source snapshots and never patches a normal checkout.

## Verify the archived results

The [release assets](https://github.com/New1Direction/metalpuffer/releases/tag/breakout-m4-study-1152c7c)
include the raw controls separately from the learning archive.
From the repository root in a full Git checkout, use the following
commands to download the controls, check every file and compare the
published summaries with the recomputed results.

```bash
set -euo pipefail
dir=$(mktemp -d "${TMPDIR:-/tmp}/flash-data.XXXXXXXX")
release=https://github.com/New1Direction/metalpuffer/releases/download/breakout-m4-study-1152c7c
file=metalpuffer-flash-controls-2f41658.tar.gz
curl -fLsS --proto '=https' -o "$dir/$file" "$release/$file"
(
  cd "$dir"
  echo "1475ec062926ca63cf71ac6cfba438375343a03f46361131cecb6fbdffa65871  $file" | shasum -a 256 -c -
  tar -xzf "$file"
  shasum -a 256 -c SHA256SUMS
)
python3 bench/flash_regression/audit.py "$dir/evidence"
for table in shipping.csv shipping.json diagnostic.csv diagnostic.json; do
  cmp "bench/flash_regression/$table" "$dir/evidence/$table"
done
```

The archive includes a small Git bundle at `56d308e`, the exact scripts
used for the final offline review and clean checkout tests. Its README
explains how to reproduce that checkout from the public base.

### Clean checkout checks

The `verification/` directory in the download contains the integration
logs and release checks. The repository suite ran 82 commands including
793 Python tests, the gradient, environment and algorithm suites, and a
host-only CUDA wrapper test. The macOS host skipped the glibc-specific
`rand_r` comparison. Separate release and archived study suites ran 13
and 11 tests, respectively. The three Metal parity runs each covered
30,035,968 transitions. All three passed.

The release example used a separate clean checkout and seed 42. Its MPW
bytes and all 1,024 episode records matched the archived example. The
queued, four-worker and unsplit scores agreed at 863.4921875. This first
trainer invocation took 0.3812 s on the training log, 2.269 s through
process exit and **3.011 s** through CPU verification. It is a reproduction
check outside the held-out and rebuild blocks. See the [M4 check
commands](../learning/README.md#audit-the-study).
