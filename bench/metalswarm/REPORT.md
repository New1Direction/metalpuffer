# MetalSwarm execution report

**The campaign has not started.** This execution authenticated archived measurements and ran new CPU correctness checks. Both fresh GPU commands stopped before learning. The measured M4 time limit remains unknown. No candidate has been promoted.

The work is local on `metalswarm/engine-20261221`. The original working copy and its branch are separate. The [launch and reproduction guide](README.md) contains the exact commands. Use the private lab at `~/MetalSwarm-lab` for the raw logs, read-only files, build artifacts and journal.

## Acceptance

| Requirement | Result | Evidence or missing check |
|---|---|---|
| Four-agent pilot | Blocked | No fresh GPU control, closed research cycle or integrated remeasurement |
| 32 persistent agents | Unverified | 32 roles defined. Zero campaign agents credited |
| Full 24 hours | Not started | No start time, no deadline and zero campaign coverage |
| Environment parity | Partial | Ordered CPU records and all-step probes agree. The three-path Metal release gate stopped |
| Numerical correctness | Partial | CPU checks and fitted coefficients succeeded. Integrated Metal tests remain outstanding |
| Preserved playing strength | Unverified | Zero of 100 fresh paired seeds completed |
| Verified median under 500 ms | Unverified | No eligible new timing. The 400 and 300 ms thresholds are also unverified |
| Reproducibility | Partial | Duplicate builds and historical records matched. No fresh training replay on this host |

Only a campaign that passes the full contract can print the positive completion check. No development result, archival experiment, fault-injection job, decoder invocation or CPU-only measurement fills a holdout slot. No first checkpoint crossing is inferred from a final export.

## What blocked fresh training

The host reports a base Apple M4 Mac mini, ten CPU cores, ten GPU cores, 16 GB memory, macOS 26.5.1 build 25F80, clang 21.0.0 and Python 3.15.3. The session could observe GPU utilization but did not obtain a Metal device. The loopback bind probe returned EPERM. A full-access confirmation did not change the effective process permissions. The private diagnostic dashboard is a saved HTML file. There is no active HTTP listener.

The published commit was initially missing from the local object database. Its commit and tree were reconstructed from the repository's read-only patch and metadata, then verified by object ID. The detached checkout at `76994db9dfac494f68de962498444a833a1a05c3` matched the published tree `0582f584342bf54aaf8e202389a5173210f25e51`. It used the original 118-input task and PufferLib reference. The six learning release tests and seven Flash regression audit tests passed before the hardware gate.

| Attempt | Observed result | Private lab record |
|---|---|---|
| `bash bench/learning/check_m4.sh "$scratch/baseline"` | `breakout_parity: no Metal device` | `records/baseline-01/command-1.log` |
| `python3 bench/learning/run_one.py 42 "$scratch/replay" --preset gpu-short` | `[metalpuffer] FATAL: No Metal device found.` | `records/baseline-01/command-2.log` and `replay/process.log` |

A separate native reference test exercised strict and FMA CPU paths, the emulated dispatch checks and CPU Admiral cases. The broader test run failed in ten Metal Admiral subtests. Its complete output is in `records/native-validation/cpu-reference.log`. The coefficient generator reproduced all seven pairs independently. The host pressure counter was unavailable. The lab retained available-memory, compressor, swap, CPU, GPU, free-space and thermal readings where available. There is no defensible per-trial energy measurement.

## Published baseline reconstructed from original records

The [30 training rows](published.csv) were reconciled against archived raw logs, job settings, checkpoint and policy hashes, final games and monotonic timestamps. The historical study object was `1152c7c2b2dc8c345a9c324f2cfcad61ee863277`. These values describe prior training on the fixed GPU-short recipe. The separate medians do not have to add up.

| Historical interval | Median | Descriptive 95% interval for the median |
|---|---:|---:|
| Logged training | 356.050 ms | 355.100–357.650 ms |
| Launch to trainer exit | 398.485 ms | 397.484–399.552 ms |
| Exit to verified output | 489.609 ms | 474.050–517.545 ms |
| Launch to verified output | **893.631 ms** | **871.466–916.414 ms** |

The mean was **853.39453125 points** with 30/30 at or above 700. Each policy used 512 environments, horizon 32, one width-32 MinGRU layer, FP16, 172 rollouts and 688 updates over 2,818,048 decisions. Median logged training throughput was 7.915 million steps/s. The [descriptive intervals](historical-metrics.json) resample the 30 training seeds 1,000 times. Internal rollout and training counters are sums of smoothed log values, so they are useful for diagnosis only. The final decision still requires 20,000 paired resamples of 100 new seeds.

A separate [historical first-launch audit](archived-first-second.csv) reconciled 20 more records from ten earlier builds of `a89fdcdd2b6f0b521319e1c46631c458a6e9bf55`. Policies and ordered games matched in all ten pairs. First launches had a 1,309.588 ms median and second launches 898.370 ms. The median paired difference was 400.705 ms. This older source used a different timing wrapper. The ten new first and second launches on a frozen finalist remain required.

## New independent CPU work

All [30 archival exports](replays.csv) were replayed through the original queue, the local packed scorer and a clean `evaluate.py --crosscheck` running both the sharded and unsplit CPU reference. All **30,720 ordered game records** agreed after decompression. All 39 truncated games were retained at their raw scores. A separate native diagnostic compared the recurrent state, encoder, projection, logits, sampled actions, environment state, observations, reward and terminal behavior across **180,433,480 live decisions**. The seed-42 example was separate, with 863.4921875 points and 5,887,083 decisions.

The median cost of the extra independent reference and lockstep audits was **13.751 seconds per archived policy** under other system activity. That is an operational cost outside the primary clock. Its distribution is retained for planning. The timed campaign uses pilot measurements to reserve its actual validation window.

The original queue waited for each four-lane group's longest game. Ordered game lengths imply 217,915,328 lane slots, including 37,481,848 idle slots, or 17.20%. This is a count of unused lanes. It cannot predict an equal percentage latency improvement.

Two independently built checkouts of the existing packed recipe produced identical SHA-256 digests for the trainer, packed release binary and checker. The archived diagnostic source commit is `15167b4e661aefdad27bf4b17a962aeefe5f66ee`. Build manifests are under `records/native-validation/build-1` and `build-2`. Separate profiling builds do not contribute timing results.

### New paired scoring comparison

The [six matched policies](archived-scorers.csv) are the first six in the published order. The plan fixed three original-first pairs and three packed-first pairs before timing. Both arms used new scorer processes with the same archived weights and 1,024 game streams. The clock includes parsing, compression, output and hashing. It excludes training, so a result under 500 ms here cannot satisfy the end-to-end target.

| CPU scoring measure | Median | Descriptive 95% interval |
|---|---:|---:|
| Original queue | 446.279 ms | 417.528–486.956 ms |
| Packed implementation | 246.798 ms | 233.587–267.154 ms |
| Within-policy saving | **202.473 ms** | **180.738–220.011 ms** |
| Independent audit outside the clock | 8,911.582 ms | 5,991.269–14,530.566 ms |

The packed path was faster in 6/6 comparisons, with a median relative saving of **45.08%**. Every ordered row in 6,144 games agreed with the independent judge. The recurrent and action probes covered 35,194,861 live decisions. These are a subset of the 30 policies above. The [analysis](archived-scorers.json) enumerates all 46,656 bootstrap resamples of six policy pairs. It is exploratory and cannot establish the gain on fresh training.

All 12 launches had two quiet pre-run readings. The CPU occupancy sensor did not return a value immediately after the packed run for seed 263222. We retained the run and flagged the missing reading. All 184 thermal readings were nominal. A separate initial profiling attempt timed out after 120 seconds with no measurements. The six-pair job then exhausted its 900-second window waiting for quiet conditions **after all six pairs and their audits**. Its failure is retained in `records/archived-timing/result.json`.

Only the three unstarted diagnostic profiles resumed. The [per-policy traces](archived-profiles.json) passed the original ordered game checks. Their median stage estimates are 114.34 ms for input encoding, 113.42 ms for the simulation, 76.96 ms for projection, 55.97 ms for recurrence and 32.14 ms for observations. Loading the policy contributed about 0.54 ms. Instrumentation changes execution, so the estimates use instrumented proportions and each corresponding clean queue runtime. The longest and shortest worker completion times differed by 10.48–16.77 ms in the instrumented runs. All 177 thermal readings in the continuation were nominal.

The matched comparison tests the existing packed implementation as a whole. It cannot attribute a gain to any one mechanism. Once fresh controls pass, the highest-value checks are isolated ablations of the encoder and lane refill code, paired with the frozen judge. Any change touching observation transforms or floating-point reductions must still pass every per-step and ordered-output comparison. The game dynamics remain frozen.

## Earlier local CPU research

The existing local revision `4ab252af0f919161a65938949ba0d90431fb90c9` recorded **664.171 ms** median launch to verified output and **279.528 ms** for verification. It used different confirmation seeds from the published study. Only 29 of 30 reached 700. Seed 266002 scored 670.9638671875 with the same output across its three scorers. The historical result is 164.171 ms over the first target and does not establish zero learning loss.

The earlier evidence audit passed 41 reference cases, 130 contemporaneous development pairs and 30 dual cross-checks. The [recomputed historical comparisons](prior-trials.csv) retain all 14 proposals. Thirteen reached paired testing. Ten paired seeds per tested change supply exploratory estimates. Each trial used the previous accepted implementation, so individual gains must not be added to predict a total.

| Earlier change | Paired evaluation saving | Interpretation |
|---|---:|---|
| Refill completed lanes | 56.999 ms | Faster on all ten pairs |
| Update binary inputs on mask changes | 48.309 ms | Faster on all ten pairs |
| Limit projection unrolling | 24.349 ms | Prior study's last retained change |
| Sixteen-lane SME projection | −115.407 ms | Slower on all ten pairs |
| Fully unroll sparse chains | −11.937 ms | Reverted |
| Scheduling request | No eligible launch | All 41 identity outputs missing after a denied request |

Two historically retained changes, per-process setup reuse and the sparse encoder, had nonpositive descriptive lower bounds on paired end-to-end savings in the reanalysis. The new scheduler receives prior summaries only as context, after a fresh baseline. Earlier choices cannot authorize promotion.

## Failure handling and remaining work

The evidence drills rejected missing episodes, duplicated lanes, wrong seeds, stale output and a nonfinite metric. A killed worker lost its lease. A separate killed supervisor was replaced with a new PID while the interrupted launch remained one recorded failure and the deadline did not move. Additional tests detected a changed lockstep row, a false reference result and a missing frozen runtime header. The real campaign still requires interruption and recovery during a four-agent pilot.

The raw clock validation caught a four-decimal logging tie in the earlier second launch for seed 264010. The step count and throughput put the updates about 57.8 microseconds apart. The revised validator checks that the rounding intervals imply strictly increasing times. It reconciled 8,600 historical updates and rejected three deliberately inconsistent rates. The parent nanosecond clock remains strict.

The largest published time cost was CPU verification. On the prior faster path, trainer exit alone had a median of 387.953 ms. The earlier ten-policy profile attributed about 95 ms to the encoder, 81 ms to projection and 59 ms to recurrence. These are historical component estimates. Reproduce controls first, then test the same-policy queue comparison and the crossed trainer/scorer design. Investigate recurrent math, dispatch and synchronization using separate profiling builds. Preserve the exact CPU judge and keep launch costs visible. There is insufficient evidence to set a practical lower bound for the base M4.

The [private lab manifest](manifest.json) identifies the recorded inputs and outputs. No original project file, benchmark rule, user workload or system protection was changed. Nothing was published.
