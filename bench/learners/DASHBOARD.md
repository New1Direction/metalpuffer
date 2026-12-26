# Native population dashboard

Additional raw data is omitted. See the [evidence guide](EVIDENCE.md).

![MiniGrid population dashboard](../../assets/minigrid-demo.png)

The AppKit window is optional and local. No server or browser runs.
A normal invocation closes at completion. Use `--dashboard-hold` to
keep inspecting the last results until the window closes. Holding the
window extends process time. For an offscreen PNG use
`--dashboard-snapshot new.png`. A snapshot still captures replay data
and requires a macOS GUI session.

```bash
./metalpuffer --env minigrid-doorkey-8x8 --learners 512 \
  --envs-per-learner 16 --steps-per-learner 1000000 \
  --arch mlp --hidden 64 --fp16 --dashboard --dashboard-hold
```

Click a cell or use the arrows to select a policy. IDs are zero-based.
For more than 512 policies, the grid pages when the selected ID moves
beyond a page. Set an initial ID with `--dashboard-learner`.
B and W select the highest and lowest returns. H cycles through the
learning rate, entropy coefficient, discount, GAE lambda and clipping
coefficient. A `--hyper-file` can specify different settings per policy.

The board shows **lane zero's world** for inspection, including regions
that the agent may be unable to see. Training receives only its selected
camera. Space replays a captured rollout. Click or drag along the gold
timeline to scrub, or use comma and period to move one decision. The
window freezes a copy of the replay while training continues. L returns
to live view. Escape closes the panel and the trainer finishes normally.

The dashboard records an initial world, its episode counter and the
sampled actions for one whole rollout per refresh, including a final
partial rollout. Replaying on the CPU consumes no action draws. The
last replay endpoints are checked against Metal, including PCG state
and all objects. Only the latest sampled rollout and one frozen copy
are retained. The learning plot thins older samples at 256 points.
Training values are cumulative mean episode results. On completion the
grid, distribution and scatter plot show held-out evaluation results
when requested. The live rate measures the latest interval and the final
rate uses all timed training, including capture and live drawing.

## Measured cost

The [full-budget study](LIVE.md) compares a live window to rendering
disabled on eight registered workloads. See also the [untuned CLI
example](M4_RESULTS.md#what-the-example-commands-actually-did) for a larger
DoorKey network with the default settings.

Across the eight paired launches, the median change was +5.15% in
training time and +5.31% from launch through exit. The live KeyCorridor
run overlapped a local Git statistics command for roughly ten seconds.
It remains in the table and in both medians. Its +7.99% timing change
can include background activity. Each task has only one pair in
this study. All 28,672 checkpoints and all 4,096 replay endpoints
matched on the non-clock checks.

```bash
python3 bench/learners/tests/dashboard.py
python3 bench/learners/tests/dashboard.py --live /tmp/mp-panel.jsonl.gz
```

Six alternating pairs used DoorKey, 512
learners, 16 environments each, one 32-unit hidden layer and 250,000
decisions per policy. Each population mixed twelve learning recipes.
Training medians were 2.935 s without rendering and 3.125 s with a live
window. Median within-pair increases were 6.35% for training and 6.83%
for the process including evaluation. All 3,072 policy pairs matched
on weights, episode digests and training metrics. All 3,072 final
lane-zero replays matched. No held-open interval was included. The
illustration uses a separate offscreen run of the first seed group.
This is a mixed development workload, separate from quality confirmation.
