# MetalSwarm execution report

**No fresh GPU baseline, campaign or verified speed win.** The frozen CPU evaluator exposed six incorrect archived game records from a previously promising optimization. We withdrew every timing from that scorer and replaced its physics code with the upstream evaluator’s compiled object. The replacement matched all 400 archived exports. It cut the median paired CPU evaluation time by 162.100 ms across 30 policies. The release archive still supports a historical 893.631 ms median. A new launch-to-verified result requires the full GPU and policy checks below.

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

### Paired and consecutive historical training

The [complete release study](published-all.csv) covers all 70 archived exports in their original order, 71,680 games and 417,328,952 live decisions. It reconciles 13,270 logged rollouts with 53,080 optimizer updates. The 30 short launches above are already included. Ten consecutive short launches had an 878.147 ms median and remain separate from the paired block.

Across the same 30 training seeds, shortening 213 rollouts to 172 saved a median 83.834 ms per pair. The paired one-sided lower 95% bound was 68.704 ms. Mean raw score rose 2.893 points, but its lower bound was **−7.905 points**. Thirteen policies scored lower, 16 higher and one tied. Both arms cleared 700 on all 30 seeds. The [20,000-resample analysis](published-all.json) leaves zero loss unproven. These historical comparisons cannot certify another reduction in training.

## Why the earlier CPU result was withdrawn

The [earlier local branch](prior-study.json) used a separately translated copy of the game code. A 30-policy replay missed a rare error. Extending the check to a separate, authenticated archive of 330 exports exposed it. The first study stopped at the prespecified third failed comparison, after 180 passes and three failures. Every failure remains in the journal. Only the remaining 147 untouched original-queue comparisons ran in the follow-up.

The archive contained two records of each affected policy. The [six discrepancies](disqualification.json) below represent three unique episodes. Frame and decision counts matter for parity even when the final game score matches.

| Training seed | Lane | First differing step, zero-based | Archived points / frames / decisions | Frozen points / frames / decisions |
|---:|---:|---:|---:|---:|
| 8100131 | 365 | 4,427 | 864 / 14,505 / 4,835 | 864 / 15,093 / 5,031 |
| 8100017 | 182 | 7,194 | 864 / 24,088 / 8,030 | 864 / 23,977 / 7,993 |
| 8100066 | 514 | 2,530 | 787 / 14,543 / 4,848 | 864 / 16,485 / 5,495 |

The last error changed the 1,024-game mean from 802.270508 to 802.345703. All affected policies shared a paddle bounce followed by a left-wall correction. Four-way traces exchanged the physics and policy implementations independently. Changing the policy alone preserved the reference trajectory. Changing the physics reproduced the discrepancy.

The [instruction and rounding audit](wall-rounding.json) showed that the frozen build rounds a product before adding velocity. The other build fused the multiply and add. The resulting ball positions were 3.115725279 and 3.115724802, two single-precision steps apart. On seed 8100066, observations and logits diverged at decision 2,665, sampled action at 2,687 and reward at 2,728. The correct fix was to link the original physics object. No tolerance or environment setting changed.

**Withdrawn evidence** includes the [six-policy timing](archived-scorers.csv), [30-policy timing](full-archive-scorers.csv), [original ablation](archived-attribution.csv) and earlier branch claims dependent on that physics build. In particular, the previously reported 243.520 ms median saving has no standing. Hashes for the disqualified scorer and its ablations block further use. Raw files remain available for audit.

## Frozen CPU evaluations

The replacement uses the immutable `breakout_ref_fma.o` for every reset and step. It initializes all 1,024 games in each new invocation, refills slots by global lane ID and keeps each recurrent state private to that game. It retains the original sampler, zero initial state, 36,000-decision limit, actual scores at truncation, and ordered output. Independent `--crosscheck` evaluations and step-by-step policy, action and environment probes are separate from any scorer clock.

The build regression covers all three collision states. It checks the upstream cooperative observation layout at reset and after a step. The [instrumentation check](dispatch-sanity.json) reproduced all 16 release and check binaries for four batch widths and two optimization levels. On the score-changing witness, all four probes matched 6,057,726 decisions. Four lanes required 1,532,331 calls with 1.17% unused slots. Sixteen lanes required 419,990 calls with 9.85% unused slots. Fewer calls can increase the work left idle at the end. These counts alone cannot establish speed.

The [generated policy checks](fusion.csv) exercised three programs generated from typed MinGRU and actor schedules. Twelve untimed comparisons on four stored policies matched all 12,288 games and 52,659,186 live decisions, including repeats. The distinct workload was 4,096 games and 17,553,062 decisions. These engineering checks earn no agent, training or holdout credit.

The operator requested exclusive use of the Mac after the replay had started. The initial runner had no pause command. After export 122 finished, the local diagnostic probe was temporarily moved out of the runner’s preflight path. The runner stopped on a missing-file error before opening another export. The probe was restored and its digest, both binaries, all 122 receipts, the schedule and the runner revision were checked before resuming at export 123. The original exit and continuation records remain in the lab. The new diagnostic control requests a pause at a comparable boundary without moving any file used for scoring.

### Completed replay and recovery

**400 of 400 exports matched** the immutable reference, including the six records that the old scorer got wrong. The [ledger](repair.csv) and [verification summary](repair.json) cover 330 [earlier local exports](additional-exports.csv) and 70 published exports. All 409,600 ordered games and 2,302,906,406 live decisions passed the replacement audit. Counting the 130 repeated pairs once leaves 270 distinct policies, 276,480 games and 1,522,724,077 decisions. The two initial witnesses in the repair plan came from the stopped prefix. The full audit found the third affected policy in the remaining records.

A separate CPU build reproduced the release and probe hashes. All 30 published short policies matched again over 30,720 games with 39 truncations and 180,433,480 decisions. For a controlled interruption test we requested a pause during the first export, seed 263227. The worker acknowledged it at the boundary and exited. The resumed run kept the original plan and all 11 files of that export unchanged. See `jobs/repaired_study/pause.json` and `continuation.json` in the private lab.

### Scoring latency on the same policies

For each of the [30 paired comparisons](repaired-scorers.csv), both scorers received the same MPW, seed and lane order. A [sealed schedule](repaired-plan.json) put each scorer first 15 times. Each arm used a new process. The timer enclosed `evaluate.score`, including writing and hashing the game file. It excluded training, Python launch, compilation and the separate reference audit. Every pair was kept.

| CPU evaluation | Median | Descriptive 95% interval | p90 | p95 | Worst |
|---|---:|---:|---:|---:|---:|
| Original queue | 509.221 ms | 486.915 to 529.157 | 569.180 | 587.822 | 642.598 |
| Frozen physics with worker refill | **341.639 ms** | 332.630 to 353.113 | 375.363 | 389.278 | 435.373 |

The [paired saving](repaired-scorers.json) was **162.100 ms** at the median, with a 95% interval of 149.817 to 183.241 ms. The median relative reduction was 33.30%. The replacement was faster on 30/30 policies. Its median paired advantage was 163.699 ms when it ran first and 160.500 ms when the queue ran first. Median cost was 56.07 ns per live decision. **Zero of 30** evaluations met the 230 ms planning budget. The additional independent audit took a median 14.430 seconds per policy, outside the scorer clock.

[Machine observations](repaired-conditions.json) show why these numbers need a live replication. All 60 launches had two qualifying quiet samples. There were also 60 blocked preflight samples, and 14 post-run warnings including five missing CPU readings. The 252 recorded thermal samples were nominal. The waits, warnings and measurements remain in the lab. Background activity can still affect a measurement between checks.

Across all four studies, [772 sensor samples](availability.json) surrounded [156 scoring calls](availability.csv). For 99 calls the first two samples cleared the gate. The other 57 needed more samples. Of 616 pre-launch readings, 270 blocked progress. CPU alone accounted for 174, GPU alone for 33 and both for 63. Six of the blocked readings included missing utilization data. The longest preflight spanned 467.22 seconds between the first and last sample. Post-run checks flagged 36 launches, including 15 with missing CPU readings. Thermal readings were nominal throughout, available memory stayed at or above 4,393 MiB and sampled swapout deltas were zero. These observations cover only this lab's measurement windows. They cannot tell which app was busy, whether another timing session was quiet, or what happened between samples.

### Which changes helped

Three counterbalanced experiments used disjoint groups of eight policies drawn from the same 30. Each compared four implementations using a fixed order within each policy. The [encoder](repaired-attribution-plan.json), [width](repaired-width-plan.json) and [fusion](repaired-joint-plan.json) plans record the forecasts and falsifying conditions. The intervals in this section and above resample **policies** 20,000 times with replacement. They are descriptive, without adjustment for multiple comparisons. A positive difference means less time. None of these exploratory comparisons promotes a candidate.

| Change | Median saving in ms | 95% interval in ms | Faster | Interpretation |
|---|---:|---:|---:|---|
| [Sparse inputs and ordered projection](repaired-attribution.csv) vs dense inputs and runtime projection | +26.712 | +18.768 to +32.999 | 8/8 | Keep together for a live test |
| Sparse inputs alone with ordered projection | +25.227 | +16.759 to +34.130 | 7/8 | Promising |
| Sparse inputs alone with runtime projection | −12.976 | −18.248 to −5.645 | 1/8 | Slower |
| [8 slots vs 4](repaired-width.csv) | −0.430 | −17.201 to +17.776 | 4/8 | Inconclusive |
| 12 slots vs 4 | −22.650 | −35.587 to +9.934 | 2/8 | Inconclusive |
| 16 slots vs 4 | −41.255 | −58.443 to +8.504 | 3/8 | Inconclusive |
| [Two-lane fusion at 4 slots](repaired-joint.csv) | −34.208 | −67.150 to −9.998 | 0/8 | Slower |
| Fusion averaged across 4 and 8 slots | −27.977 | −36.017 to +23.048 | 2/8 | Inconclusive |
| 8 slots with fusion vs 4 without | −44.556 | −57.539 to −11.075 | 1/8 | Reject this combination |

The [input and projection interaction](repaired-attribution.json) had a median of +40.869 ms. Adding the input savings to projection savings from different configurations would double count their joint effect. The [width study](repaired-width.json) did not establish any advantage over four slots. In the [joint experiment](repaired-joint.json) the slower combination took a median 367.571 ms, compared with 334.483 ms for the four-slot control. The other eight-slot arm took 1,469.967 ms on seed 263217. That observation and the 4, 6 and 12 post-run warnings in the three experiments remain included.

**Reporting correction.** The first joint experiment exporter used `combined_ms` twice. Its derived table lost the raw time for that arm. All 32 integer clocks survived in the launch records. The corrected `analysis-v2.json` and `effects-v2.csv` in `records/repaired-joint` keep `combined_ms` for the time and `combined_saving_ms` for the difference. The earlier files remain intact. No arm was repeated or replaced. A [separate calculation](cpu-clocks.json) using [the integer clocks](cpu-clocks.csv) reproduced all 34 central estimates and interval endpoints across the four studies. It compared 159,744 ordered games from 156 launches against the archived outputs, reference crosschecks and binary probes, with zero differences. This is a second analysis of the same runs.

The [untimed assignment traces](assignment.csv) cover 49,876,708 live decisions at each width. A second implementation reconstructed the worker queues from the assignments and original game lengths.

| Slots per worker | Batched calls | Unused slots |
|---:|---:|---:|
| 4 | 12,740,681 | 2.13% |
| 8 | 6,599,576 | 5.53% |
| 12 | 4,596,460 | 9.57% |
| 16 | 3,589,071 | 13.14% |

The wider batches reduced the call count while increasing unused capacity. That tradeoff is consistent with diminishing returns. The traces alone cannot identify a cause of elapsed time.

### Why playing strength remains an open question

The [separate local archive](additional-exports.json) contained 170 distinct full-budget policies. Their mean was 845.54 and p10 was 806.61. Only 166 reached 700. The four misses were seed 266002 at 670.96, 8100101 at 622.10, 8100028 at 687.43 and 8100074 at 630.31. The shortest of these took 4,527,943 decisions, well below the group median of 5,974,953. Losing earlier can reduce the verification cost. Pairing the very same policy for CPU timing eliminates that source of apparent savings.

The [budget breakdown](archive-workload.json) also shows 5/6 successes at 100 rollouts and 6/6 at 140. Budgets of 1, 8 and 40 had no successes in six trials each. These are different small historical samples. They cannot establish an equivalent shorter training schedule. The [per-policy counts](archive-workload.csv) at 172 rollouts imply 17.76% unused slots in the original queue, with a single live game on 16.33% of calls.

### Where to measure next

The published 30 policies occupied 217,915,328 four-lane slots, of which 37,481,848 were inactive. The [original queue profiles](archived-profiles.json) estimated median costs of 114.34 ms for encoding, 113.42 ms for simulation, 76.96 ms for projection, 55.97 ms for recurrence and 32.14 ms for observation handling. These estimates apply the stage proportions of instrumented runs to three clean queue clocks. Loading the policy contributed about 0.54 ms. The initial profiling timeout and the later wait for an idle machine remain in the raw logs.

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

A final [evidence worksheet](worksheet.json) gave the model the real score disagreement and two confidence bounds with different units. An independent tokenizer recovered all 132 tokens across 16 responses. No role passed screening. For example, the proposed code was an empty bracket pair, and the review confused a timing bound with a score bound. All three sets of four challenges are disjoint from the pilot. This decoder has not demonstrated the judgment the campaign requires.

## Failure handling and remaining work

The evidence drills rejected missing episodes, duplicated lanes, wrong seeds, stale output and a nonfinite metric. A killed worker lost its lease. A separate killed supervisor was replaced with a new PID while the interrupted launch remained one recorded failure and the deadline did not move. Additional tests detected a changed lockstep row, a false reference result and a missing frozen runtime header. The verifier reconstructed the five negative cases, checked the crash and replacement event chains, and matched the deadlines with both checkpoints. The same checks now run before the pilot can pass and when the frozen result is audited. A failed release command disqualifies the proposed revision before the holdout opens. A busy machine leaves the selection pending. If even the control fails qualification, the holdout stays sealed. The real campaign still requires interruption and recovery during a four-agent pilot.

The raw clock validation caught a four-decimal logging tie in the earlier second launch for seed 264010. The step count and throughput put the updates about 57.8 microseconds apart. The revised validator checks that the rounding intervals imply strictly increasing times. It reconciled 8,600 historical rollout entries and rejected three deliberately inconsistent rates. The parent nanosecond clock remains strict.

### Engineering test record

The one full MetalSwarm suite at `9f08e95` completed 115 tests in 3.344 seconds. It recorded 114 passes and one error in `test_deadline_never_moves_freeze_only_advances`. That test tried to change a launch directly from planned to verified. SQLite correctly rejected the invalid transition. The test now explicitly checks this rejection and uses the real reservation and completion operations with controlled timestamps. The corrected case passed in 0.044 seconds. Both invocations had a 300-second limit. Neither timed out. Only the corrected case ran again. The full-suite failure and focused result are retained in `jobs/suite_01` and `jobs/capacity_fixture_fixed`. The production rule stayed intact.

The 32-agent launcher passed `--validate-only`. That check only verifies arguments, the role allocation and source pins. An offline dashboard smoke test exercised saved measurements, comparison menus, selected budgets, the preserved outlier, inactive controls and zero agent credit. HTTP handler tests used in-memory requests. Neither test established that this session can bind a port.

### What is still unknown

The replacement scorer is 111.639 ms above the 230 ms planning budget at its median. Reaching that budget would require about a further 33% reduction. The historical 893.631 ms median exceeds the first target by 393.631 ms. The historical trainer alone at 398.485 ms would leave less than 101.515 ms for all subsequent work in a single 500 ms launch. A measured median cannot be constructed by adding stage medians from different runs. No experiment here establishes the practical performance limit of the base M4.

The engine can supply a short historical note after fresh controls finish. These notes cover the collision fix, projection interaction, width uncertainty, fusion losses, unused slots and missed scores. The journal records the source hashes. They contain no seeds, policy weights or timing forecasts, and they confer no agent or benchmark credit.

A live run must first reproduce the release and a fresh multi-seed baseline. Then measure the same-policy CPU comparison, cross trainers and scorers, and profile dispatch, synchronization and recurrent math with separate builds. Reserve the final window using measured service time, including waits for the machine to be idle. If the GPU, memory or local inference checks fail, the campaign must stay unarmed.

The [lab manifest](manifest.json) identifies the recorded inputs and outputs. The saved dashboard at `~/MetalSwarm-lab/inspection/dashboard.html` is a local snapshot with disabled campaign controls. The private index is `~/MetalSwarm-lab/manifest.json`. The [guide](README.md) explains the patch, saved dashboard and verification commands. No original project file, benchmark rule, user workload or system protection was changed. Nothing was published.
