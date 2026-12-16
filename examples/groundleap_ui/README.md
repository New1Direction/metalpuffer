# Groundleap simulated desktop

This example trains small masked policies using MetalPuffer's C11 plugin ABI v3, Metal PPO and supervised behavior cloning (BC). The simulator never connects to macOS Accessibility, audio, live windows, accounts or a filesystem. Its renderer draws a synthetic thumbnail from numeric observations. Only the command-line harness reads or writes files.

## Reproduce

See [the measured results](RESULTS.md) for the Apple M3 run, failure analysis and limitations.

Run from the MetalPuffer root. Training needs the normal macOS MetalPuffer build prerequisites and an available Metal device. Checks, replay and native CPU evaluation need Python 3.9+ and Clang. The Python code uses only the standard library.

~~~sh
python3 examples/groundleap_ui/run.py check
python3 examples/groundleap_ui/run.py train --out sweeps/groundleap_ui/new-run
python3 examples/groundleap_ui/run.py heldout --out sweeps/groundleap_ui/new-run
python3 examples/groundleap_ui/run.py replay --out sweeps/groundleap_ui/new-run
~~~

The training command builds both plugins and the native evaluator, checks the C interfaces, generates demonstrations, runs 14 bounded experiments sequentially, exports inference weights, records MetalPuffer evaluation episodes and scores development fixtures. It rejects existing run directories. The separate heldout command requires frozen, matching sources and checkpoint hashes, and refuses to overwrite a held-out report. Replay re-executes both exported models and archived proposal sequences. It requires exact serializations, including simulator states and rewards. Neither evaluation step writes to the models.

Use the CPU executable to inspect one archived scenario under new proposals. These commands print the two GitHub Issues traces and replay their action tapes from scratch.

~~~sh
run=sweeps/groundleap_ui/new-run
"$run/rollout" evaluate "$run/ppo-joint-13.mpw" 2 2
gzip -dc "$run/held-out/ppo-joint-13.jsonl.gz" | python3 -c '
import sys, json
for row in map(json.loads, sys.stdin):
    if row["id"] < 2:
        print(row["split"], row["id"], row["tape"])
' | "$run/rollout" replay
~~~

Use MetalPuffer's built-in replay inspector for the in-distribution training-world diagnostic. The low-wait variant is a development-only negative control.

~~~sh
run=sweeps/groundleap_ui/new-run
./metalpuffer --env-lib "$run/joint.dylib" --backend cpu \
  --eval "$run/ppo-joint-13.ckpt" --difficulty 1 --seed 240 \
  --episodes 200 --deterministic --record-eval "$run/inspect.html"
~~~

## Task

Each agent has an 80-byte state, including its PCG stream. Reset samples the entire synthetic scenario. Calls to the policy consume no environment randomness. A four-row view is drawn from a fictional app and window. A command develops in 100 ms virtual ticks. First the verb is present, then an argument, sometimes a correction or interruption, then finalization. The actor receives 20 timing, status and history features and four sets of five features describing fuzzy text similarity, role fit, window/group fit, enabled state and prepared selection.

The actor sees the present partial argument through these derived comparisons only. It never receives a scenario ID, future word, final reference, reward, target index or time until correction. Speech and AX are simulated numeric features. An icon-only view can be inspected by paying for a synthetic crop. There is no actual speech or vision model here.

A request has two stages. Select a target in the intended application and window, then change a tab, document, text field, button, menu or dialog. The surface stores explicit state for each. Candidate positions can change. A prepared proposal can be invalidated by changed words, a layout change or a modal. An interrupt always halts the runtime. The scorer separately checks whether the policy explicitly cancelled. A disabled target requires abstention through ASK, and duplicates must be clarified. A delayed no-op can require retrying after a row change. A prepared valid action saves one response tick. The simulator never submits a partial, stale, disabled, ambiguous or blocked proposal.

The runtime allows a wrong row from an otherwise resolvable list to change the **synthetic** surface so that wrong-target errors are measurable. There is no authorization or execution path into a real desktop.

## Policies and training

| Policy | Outputs | Ranking and perception |
| --- | --- | --- |
| idle | WAIT | No work |
| random | Uniform legal action per branch | Random |
| final | Rules after finalization | Local exact match with context |
| rules | Speculative preparation and explicit invalidation | Same exact match |
| bc-timing / ppo-timing | WAIT, PREPARE, CANCEL, ASK | Fixed ranker and crop rule |
| bc-joint / ppo-joint | Four timing decisions, four row choices, two perception choices | Learned, factorized MultiDiscrete |
| fp32 | Joint PPO with FP32 training | Learned |
| low-wait | Joint PPO with reduced delay costs | Learned |

Masking is structural. WAIT remains legal. Masks inhibit disabled rows, preparation during a pending action or modal, and redundant crop requests. The runtime independently checks proposals. A stale cache is discarded even if a policy forgets to cancel it. ASK and waiting can be wasteful. These mistakes remain measurable.

The small MLP uses a 40-to-64 encoder, one 64-to-64 block, a 4- or 10-logit action head and a one-unit value head. The actor has 7,044 or 7,434 parameters respectively. Each export also contains 65 critic parameters. BC optimizes the actor only. Observation normalization, when enabled, adds 80 FP32 values. Inference uses the repository's header-only runtime on CPU and greedy legal actions.

- Seeds 13, 37 and 71 each produce a supervised and a PPO checkpoint in both configurations. BC uses 65,536 training-only transitions from the deterministic teacher per checkpoint, 12 epochs, a learning rate of 0.003 and observation normalization. Teacher actions depend only on the current view.
- PPO starts from scratch with 512 environments, 16-step rollouts, 3 epochs and 4 minibatches. Timing uses 1,048,576 steps, learning rate 0.003, entropy coefficient 0.01 and target KL 0.015. Joint uses 4,194,304 steps, learning rate 0.0015, entropy coefficient 0.03 and observation normalization. The CPU backend runs the C11 environments while Metal runs the policy and learner.
- Default training uses the engine's mixed precision. A seed-13 joint FP32 control and a seed-13 reward ablation use the same joint schedule. Checkpoints are final-step exports. No early stopping, selection on held-out results or automatic model promotion occurs.
- Per-step cost is 0.055. A requested first transition earns 1 and the final matching transition earns 4. Correct interruption and missing-control handling earn 2. A wrong target or illegal proposal costs 5. The first correct speculative preparation can earn 0.16 once. Crop, unnecessary questions, obsolete work and retries carry costs. Waiting with an unresolved, unblocked final instruction costs an extra 0.25. Timeout costs 6 at 28 ticks. The low-wait control removes the extra waiting cost and reduces timeout cost to 4. This tests an observed failure mode where a policy preferred timing out to risking a wrong guess.

## Evaluation

Application IDs and compound event combinations are assigned before drawing specific scenarios. Training uses Finder, Notes, Safari, Calendar, Music and a code editor. Development uses Settings and file dialogs. The held-out set uses a repository browser and a review dialog. Delay ranges are 1–2, 1–3 and 1–4 ticks, respectively. All splits share the same abstract observation features, simple event types and transition mechanics. Application identity changes the intended terminal effect, with no screenshots or real applications involved. These tests measure recombination and delay robustness within a shared simulator. They do not establish real-world transfer.

The first two held-out IDs use the same GitHub Issues request. At the event, one replaces MetalPuffer with Recodeing while the other keeps the original. C tests compare full observations, masks and rewards before divergence. Evaluation compares complete prefix traces for every policy. Synthetic numeric keys 0 and 1 represent MetalPuffer and Recodeing. Tab 0 represents Issues.

The independent Python evaluator ignores the engine's return and terminal outcome code. It checks the requested app, window, target, destination and untouched fields, legal issue timing, exact issue and application sequences, retry behavior, explicit interruption handling and clarification. An always-wait control must fail. The tests include corrupted screen state and a fake early issue.

- Resolved includes correct stops and abstentions. Completed is restricted to executable requests. Clean also excludes redundant asks and crops, unnecessary cancellations, wrong or premature preparations, missed invalidations and unresolved preparations.
- Failure categories overlap. Per-condition rates include compound episodes. Each policy uses the same 512 development and 2,048 held-out IDs. Wilson 95% intervals describe per-policy proportions on those simulated requests. Seeds reuse requests and are never pooled as independent observations.
- Simulated issue, first effect and completion delays start at the final speech tick and include successful executable requests only. A missed or failed task does not contribute to these delay percentiles. CPU timing separately measures the native policy call after 400 warm-ups, using 20,000 decisions from development worlds. Loading is a single process-local file read and initialization, with no OS cache flush. RSS is the process high-water mark. GPU memory and energy are unmeasured.
- MetalPuffer's own best/worst recordings are sampled from training families, sorted by reward. Treat those as diagnostics only. The independent evaluator controls the task-level reports.

## Run artifacts

The ignored run directory holds model and replay artifacts. Keep this directory for rollback and regression checks. To compare a new experiment, use a fresh directory and choose a previous model by its explicit path and recorded SHA-256.

| Artifact | Contents |
| --- | --- |
| frozen.json | Source revision, exact source hashes, hardware, seed schedules, command lines, parameter counts, demo hashes, peak training RSS, elapsed time, checkpoint and export digests |
| NAME.ckpt, NAME.mpw | MetalPuffer checkpoint and native inference export |
| NAME.txt, NAME.jsonl | Engine output and PPO step history |
| NAME-episodes.json, NAME-policy.bin | Engine best/worst frames with actions and masks, and recorded policy demonstrations |
| development/report.json, held-out/report.json | Independent rates, Wilson intervals, timing, failure examples, per-condition counts and replay hashes |
| SPLIT/NAME.jsonl.gz | Frozen scenario recipe, event and proposal history, observed surface, outcome and reward for every request |

Each tape encodes one decision per tick using the alphabet 0–9 then A–V. Decode the character's index as 8 × timing + 2 × slot + perception. The timing order is WAIT, PREPARE, CANCEL, ASK. Perception 0 uses the existing view and 1 requests a crop. The frame field order is declared in score.py. Negative keys denote no pending action and 255 marks untouched surface fields. Trace references are scorer metadata. Policy evaluation receives only the current view.

The example code, synthetic fixture generator and locally trained outputs use the repository's MIT license. No external weights, human data, Python packages or adapters are required. System tools and frameworks remain under their respective licenses. The checkpoints are research artifacts. No learned policy can grant permission or actuate the host.
