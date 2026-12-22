# MetalSwarm execution report

**The campaign has not started.** This execution authenticated archived measurements and compared two CPU scorers on 30 saved policies. The existing packed scorer saved a median **243.520 ms per policy** and preserved every ordered game record. These measurements cover scoring only. Both fresh GPU commands stopped before learning. The measured M4 time limit remains unknown. No candidate has been promoted.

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

### Historical environment and numerical checks

The original repository validator and an independent reader both accepted the [archived gate records](historical-gates.json). The reader verified the pinned plugin, protocol, decompressed action tapes, episode counts, log comparisons and event coverage. Each of the three paths covered 11 cases and 30,035,968 transitions. The two archived directories contained byte-identical copies. The table counts them once.

| Archived path | Discrete mismatches | State differences | Observation differences out of 3,549,092,608 | Largest absolute observation error | Violations |
|---|---:|---:|---:|---:|---:|
| FP16 plugin | 0 | 0 | 322,919 | 2.98023224 × 10⁻⁸ | 0 |
| FP16 inlined | 0 | 0 | 322,919 | 2.98023224 × 10⁻⁸ | 0 |
| FP32 plugin | 0 | 0 | 0 | 0 | 0 |

The FP16 maximum equals the allowed absolute observation error. Neither FP16 path had bitwise equality on every observation. In the archived MinGRU activation test the maximum absolute error was 1.50636 × 10⁻⁷. There were no new nonfinite values, masked NaNs or inner-range changes. The archived sine and cosine histograms showed no corrections over 234,881,024 signed inputs for each function. These are checks of stored measurements. Every live release must still run its own Metal gates, bind the resulting records to its own binaries and reproduce the seed-42 export.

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

### Full 30-policy comparison

The [second CPU build](replication.json) used a separate frozen checkout of the same reference. All 1,709 common files and the packed release and diagnostic binaries matched byte for byte. Three additional artifacts from the original Metal gate are itemized separately. The second replay reproduced the game records and live decision checks on all 30 policies. The first comparison of entire receipts found different hashes because each job has its own paths and clocks. The corrected comparison checks each receipt against its own hash before comparing the fields that describe the policy and its execution. No measurement was repeated to make two hashes agree.

I then timed **60 new scorer processes** on that second build. Each pair used identical weights, seeds, lane IDs and 1,024 games. The [fixed schedule](full-archive-plan.json) balanced which process went first. The [full table](full-archive-scorers.csv) retains every launch. Each timer covered evaluation through compression and hashing. Training, independent audits and waiting for quiet conditions were outside this CPU-only clock.

| CPU scoring | Median | Descriptive 95% interval | p90 | p95 | Slowest |
|---|---:|---:|---:|---:|---:|
| Original queue | 519.270 ms | 502.278–535.856 ms | 573.414 ms | 591.280 ms | 603.059 ms |
| Existing packed scorer | 271.420 ms | 263.130–284.571 ms | 303.273 ms | 314.271 ms | 338.868 ms |

The packed scorer finished faster on **30/30** policies. Its paired median saving was **243.520 ms** with a descriptive 95% interval of **230.925–265.858 ms**. The median percentage saving was **47.71%**. The median saving was 241.067 ms on the 15 queue-first pairs and 251.716 ms on the 15 packed-first pairs. These are within-policy comparisons. The [analysis](full-archive-scorers.json) resamples 30 policy pairs 20,000 times. The two columns of separate medians need not differ by the median saving.

The independent diagnostic cost a median 13.898 seconds per policy and 351.884 seconds in total. The 30,720 ordered game records and 180,433,480 live decisions all agreed. Reusing the same policies across studies does not increase the training sample size or establish fresh learning quality.

Each launch passed two quiet checks first. Of 4,549 resource samples, 4,352 indicated activity that delayed a launch. All thermal samples were nominal. Thirteen post-run samples raised CPU or GPU warnings, including three missing CPU readings. I kept every pair. The full job occupied about 6 h 56 min including idle waits. Before a 24-hour run, make sustained idle time a priority. Audit cost alone understates the wall time needed for the final window when other workloads are active.

The [operating conditions](operating-conditions.json) help explain this gap. GPU occupancy alone accounted for 3,845 failed preflight readings, high CPU and GPU activity together accounted for 429 and CPU alone accounted for 78. The median gap between the 60 postflight samples was 10.924 seconds. The six longest gaps accounted for 94.95% of the total interval, including one gap of 7,168 seconds. These gaps include waiting, audits and the next launch. They cannot be credited as scoring time.

A typical policy required 5,978,183 live decisions by the median. Dividing each launch's full scoring clock by its own decision count gave a median of 86.376 ns for the queue and 45.451 ns for the packed scorer. The median paired saving was 40.430 ns per decision. These averages include all scoring overhead. **None of the 30 packed launches finished below the planning budget of 230 ms.**

### Initial six-policy comparison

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

### Separating two existing CPU changes

I tested four builds from the same source revision on the first eight policies in the published order. The [fixed schedule and binary identities](archived-attribution-plan.json) balance the order within each group of four policies. Each build appears in each position once per group. Each ordered pair of builds occurs as consecutive launches once per group. The trainer, game, saved policies, lane refill code and worker count stayed fixed.

All 32 launches passed fresh independent checks. Each implementation scored **8,192 games** and **47,653,148 live decisions** across eight archived policies. The [complete table](archived-attribution.csv) contains the individual measurements and their order. The [analysis](archived-attribution.json) includes all outcomes and 20,000 descriptive bootstrap resamples of policy pairs. None of these policies belongs to the final 100-seed study.

| Encoder | Projection | Median CPU time | Descriptive 95% interval |
|---|---|---:|---:|
| Sparse | Specialized ordered | 279.970 ms | 245.881–292.471 ms |
| Dense | Specialized ordered | 295.656 ms | 270.970–315.540 ms |
| Sparse | Generic runtime | 288.739 ms | 268.042–335.936 ms |
| Dense | Generic runtime | 312.033 ms | 270.292–348.280 ms |

Within each policy I averaged the effect of the sparse encoder over both projection choices and the projection effect over both encoders. The table reports the medians of these within-policy differences. Positive values favor the specialization.

| Contrast | Median saving | Descriptive 95% interval | Positive pairs |
|---|---:|---:|---:|
| Sparse encoder | 16.871 ms | 7.402–25.729 ms | 8/8 |
| Specialized projection | 16.193 ms | 10.742–23.999 ms | 7/8 |
| Both compared with neither | **31.323 ms** | **24.411–51.644 ms** | 7/8 |
| Change in encoder saving across projections | 3.677 ms | −26.491–22.839 ms | 4/8 |

The estimated interaction is inconclusive. The differences also cannot explain the entire original-to-packed improvement because the lane scheduler, observation handling and output path were common to all four builds. Do not subtract medians from the earlier six-policy study to estimate those contributions.

The first two-hour window expired after 16 launches. The continuation verified each completed arm and used the same committed binaries, weights and remaining schedule. All 32 launches passed two quiet readings before timing. Of 3,652 resource readings, 3,542 were busy enough to defer a launch. All thermal readings were nominal. Eleven post-run samples had warnings, including five missing CPU readings. The slow first policy, with CPU times from 516 to 698 ms, remains in the analysis. Background activity and the small historical cohort limit the causal interpretation. Repeat the contrasts with fresh controls on an idle system before making a promotion decision.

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

## Local model evidence

Direct adapters were compiled for Apple Foundation Models, llama.cpp and the local met4L checkout. The system model reported availability, then generation returned `ModelManagerServices.ModelManagerError` code 1008. The first Swift probe terminated on an unhandled generation error. The updated adapter handles the error and compiled. No suitable local coding GGUF was found. No model server or external inference API was used.

The installed DeepSeek-V2-Lite Q4 weights were available through a 751,108,096-byte resident model and an 8,097,120,256-byte expert file. The initial CPU decoder used the same 352-token prompt as the local reference, matched all four greedy outputs and matched all 32 tokens in the first-step shortlist. It took 178.50 seconds from the external drive and 26.88 seconds with the temporary internal copy. These observations describe two individual diagnostics.

The bounded CPU cache kept up to eight experts per layer in 1,012,137,984 bytes. It matched the first **12** greedy tokens and all 32 initial shortlist tokens. It read 6,831,931,392 of 8,350,138,368 logical expert bytes over the 11 decode steps after prefill. This is an 18.18% reduction in requested file bytes. The monitored run took 140.97 seconds to produce the first token and averaged 0.091 tokens/s thereafter. All 54 thermal samples were nominal, available memory stayed above 5,200 MiB, and no swapouts were observed during the samples. The measured peak child RSS was 1,448 MiB. No benchmark workload uses this cache.

The initial model rehearsal produced six invalid decisions and one resource interruption. The release checks now reject copied explanations, repeated fields, placeholder text, ungrounded observations and forecasts exceeding the cited interval. A 1,207-second external-drive response repeated the assignment and cited no measured median. Two temporary SSD responses took 77.63 and 41.80 seconds. One predicted 637.56 ms of savings from a 356.05 ms cost. Another copied an unrelated pixel test. A free-space guard interrupted the next call at 4.09 GiB. Temporary staging was released and the original weights were preserved. A separate staging attempt stopped before generation because partially reloaded Python modules disagreed. The dependency is now loaded up front and the diagnostic pins its entire engine.

A further four independent diagnostic prompts tested whether the decoder could apply measured evidence to the pilot roles. **Zero of four qualified.** The profiler used the wrong game count and predicted no saving. The implementer supplied no executable edit. The integrator copied an unrelated test and approved a proposal with no eligible output. The reviewer correctly questioned a negative lower bound but asserted an unsupported learning loss and repeated the assignment. The responses took 573, 499, 522 and 545 seconds respectively. The recorded decisions and second review are in `records/role-assessment/`. They carry no campaign credit. A capable local instruction model still needs to demonstrate all four roles.

### A second test under shorter questions

The [field-by-field interview](interview.json) separated each task into questions so the decoder could answer one field at a time. All 328 generated tokens across 16 fields matched the independent tokenizer check. Two answers initially passed the structural checks. **None of the four demonstrated the required work.**

| Role | Decoder time | Substantive finding |
|---|---:|---|
| Profiling | 138.63 s | The answer repeated itself and stopped before producing a usable forecast. |
| Implementation | 75.51 s | It chose a valid packed-scorer edit and supplied no falsifying experiment. |
| Integration | 41.41 s | It correctly rejected the change and gave no independent test. |
| Review | 33.54 s | It recommended acceptance using +100 ms in place of a measured lower bound of −23.947 ms. |

Decoder calls took 289.08 seconds in total. The job took 966.00 seconds including setup, staging, monitoring and waits. Staging the 8,097,120,256-byte shard into a temporary anonymous file took 80.03 seconds. All 19 in-run thermal samples were nominal. Sampled available memory reached a minimum of 4,764 MiB. The launcher recorded 766.7 MiB peak child RSS after exit. The smaller in-run child counter excluded the still-running decoder. The temporary file was released. The launch, token audit and raw responses are preserved under `role-interview/`.

The production checks now require a falsifying test and a review tied to the actual signed evidence. The prompt builder keeps the contract, the latest three relevant experiment IDs and the review measurements, shortening older notes to fit. If that still fails, no decision is credited. The engine independently reconciles contributions with the model transcripts, per-agent notes and append-only event hashes. These changes have yet to demonstrate a successful pilot.

## Failure handling and remaining work

The evidence drills rejected missing episodes, duplicated lanes, wrong seeds, stale output and a nonfinite metric. A killed worker lost its lease. A separate killed supervisor was replaced with a new PID while the interrupted launch remained one recorded failure and the deadline did not move. Additional tests detected a changed lockstep row, a false reference result and a missing frozen runtime header. The real campaign still requires interruption and recovery during a four-agent pilot.

The raw clock validation caught a four-decimal logging tie in the earlier second launch for seed 264010. The step count and throughput put the updates about 57.8 microseconds apart. The revised validator checks that the rounding intervals imply strictly increasing times. It reconciled 8,600 historical rollout entries and rejected three deliberately inconsistent rates. The parent nanosecond clock remains strict.

The largest published time cost was CPU verification. On the prior faster path, trainer exit alone had a median of 387.953 ms. The earlier ten-policy profile attributed about 95 ms to the encoder, 81 ms to projection and 59 ms to recurrence. These are historical component estimates. Reproduce controls first, then test the same-policy queue comparison and the crossed trainer/scorer design. Investigate recurrent math, dispatch and synchronization using separate profiling builds. Preserve the exact CPU judge and keep launch costs visible. There is insufficient evidence to set a practical lower bound for the base M4.

### What the time budget allows

For a **single launch** whose measured CPU phase happens to take 271.420 ms, the remaining time before each threshold follows directly from subtraction. These budgets do not predict the median of an unmeasured combined system.

| End-to-end threshold | Trainer exit must be earlier than | Allowance with 20 ms reserved |
|---|---:|---:|
| 500 ms | 228.580 ms | 208.580 ms |
| 400 ms | 128.580 ms | 108.580 ms |
| 300 ms | 28.580 ms | 8.580 ms |

Use paired, interleaved controls to learn which stage limits future progress. For example, an original trainer taking 398.485 ms leaves less than 101.515 ms for CPU scoring on the same launch to meet 500 ms. A scientific win needs the complete joint result with a one-sided confidence bound. Combining separately observed medians would not establish it.

The [private lab manifest](manifest.json) identifies the recorded inputs and outputs. No original project file, benchmark rule, user workload or system protection was changed. Nothing was published.
