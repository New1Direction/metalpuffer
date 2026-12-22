# MetalSwarm execution report

**No fresh GPU baseline, campaign or verified speed win.** The frozen CPU evaluator exposed six incorrect archived game records from a previously promising optimization. We withdrew every timing from that scorer and replaced its physics code with the upstream evaluator’s compiled object. The release archive still supports a historical 893.631 ms median. A new launch-to-verified result requires the full GPU and policy checks below.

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

The evidence drills rejected missing episodes, duplicated lanes, wrong seeds, stale output and a nonfinite metric. A killed worker lost its lease. A separate killed supervisor was replaced with a new PID while the interrupted launch remained one recorded failure and the deadline did not move. Additional tests detected a changed lockstep row, a false reference result and a missing frozen runtime header. The real campaign still requires interruption and recovery during a four-agent pilot.

The raw clock validation caught a four-decimal logging tie in the earlier second launch for seed 264010. The step count and throughput put the updates about 57.8 microseconds apart. The revised validator checks that the rounding intervals imply strictly increasing times. It reconciled 8,600 historical rollout entries and rejected three deliberately inconsistent rates. The parent nanosecond clock remains strict.

### What is still unknown

The historical 893.631 ms median exceeds the first target by 393.631 ms. The historical trainer alone at 398.485 ms would leave less than 101.515 ms for all subsequent work in a single 500 ms launch. A measured median cannot be constructed by adding stage medians from different runs. No experiment here establishes the practical performance limit of the base M4.

A live run must first reproduce the release and a fresh multi-seed baseline. Then measure the same-policy CPU comparison, cross trainers and scorers, and profile dispatch, synchronization and recurrent math with separate builds. Reserve the final window using measured service time, including waits for the machine to be idle. If the GPU, memory or local inference checks fail, the campaign must stay unarmed.

The [private lab manifest](manifest.json) identifies the recorded inputs and outputs. No original project file, benchmark rule, user workload or system protection was changed. Nothing was published.
