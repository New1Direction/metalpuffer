# Release check for FlashPPO

The first Breakout study compared 77bf9b6 with the new engine on 24
paired seeds. Median Duel self-play return fell from 0.056 to 0.030.
That result fails the original no-drop check and stays in the study.
An additional 48 pairs with fixed splits had identical policies but 35
different final returns. The final return averages the latest 512 games.
GPU atomic writes determine which completed games enter that window.

This check separates two questions. Do the shipping builds pass the
original performance and return controls on fresh runs? Can the new
code change learning or game outcomes given the same work schedule?

## Shipping programs

Compare 77bf9b61142ba41c947d04859e01f04006e5091d to
2f416582bbbc2fb97e7577a619ef599a8506b1ba on Apple M4. Use isolated
source snapshots, `make -j4 metalpuffer`, runtime Metal shaders and
`MP_NO_PSO_CACHE=1` as in the original comparison. Use the A and B
commands in `bench/bench.sh` unchanged apart from the training seed and
a JSONL log. Do not instrument either program, round the step counts,
change CPU sharing, change the evaluation or discard any launch.

Use seeds 266001 through 266048 inclusive, each paired between builds
for both games. Randomize the game and pair order once, with exactly 24
first positions per version in each game. One setup pair per game on
266000 stays separate. Record wall time and both reported throughput
values. Compare medians of Total SPS and final_ep_return exactly as in
`bench/summarize.py`. For each game require at least 98% of baseline
median Total SPS and no decline in median final_ep_return. Count every
failure, timeout (600 seconds per process) and nonfinite output. Require
none. Record paired differences and uncertainty separately. No retry or
replacement block is allowed. The earlier observations remain separate.

## Reproducible Duel diagnostic

Use the full B workload at 267001 through 267024. Record one adaptive
nine-thread schedule on each version and replay on the other version.
Randomize the order of the two directions, with 12 first positions each.
Use 267000 for setup only. Keep every schedule. Instrument only disposable
source snapshots. Never use these launches to measure performance.

The CPU assignment depends on measured GPU and CPU time and the dynamic
work queue. Transfer only the number of samples in each device partition
and the worker ID responsible for each CPU chunk. Do not transfer any
policy, action, reward, gradient, episode outcome or initial state. Train
both sides from scratch. Check every split and every worker assignment.

Tag each terminal event in an unused telemetry channel with its lane.
Preserve the game's dynamics and the original ring and final return
calculation. Compare every iteration's complete event set in a common
order, identified by lane and per-lane completion ordinal within the
iteration. Record a digest of unrounded event records (identity, return,
length, win and knockout) for every iteration. Keep each original final
batch in arrival order. Independently reconstruct the last 512 returns
with each build's own order and require agreement with its printed value.
Apply each observed order to both builds' own corresponding outcomes
offline. No score from this diagnostic replaces a shipping result.

Require full coverage and equal event digests, native and exported policy
bytes, all printed learning and Elo fields at all iterations, and exact
final returns in both matched orders. Exclude timing fields and the four
order-sensitive window summaries only from the update comparison. Retain
and report these summaries too. A separate common-opponent check uses the
unmodified native evaluator at 128 agents, 1,024 stochastic episodes and
seed 7,000,000 plus the training seed. This is a reproducibility check,
not a league-strength estimate. No diagnostic discrepancy can be fixed
by dropping a seed. The release decision requires both the shipping and
diagnostic checks.
