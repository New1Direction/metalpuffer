# Does one training recipe work across five games?

[Plan B](../NEXT.md) tests Pong, Space Invaders, Drone, Enduro and Asteroids.
The [registered plan](PLAN.md) and [recipe](recipe.json) fix the settings,
scorer, seeds and decision rule. The main recipe needs nine successful seeds
out of ten in at least four games. The Breakout recipe gets a separate result.

[CPU results and raw episode data](RESULTS.md) are available. Training is pending.

## Start with the CPU checks

From the repository root on Linux or macOS, with Git, Make, Python 3.10+
and a C11 compiler, run

```sh
make five-games
```

The first run fetches the [pinned PufferLib source](https://github.com/PufferAI/PufferLib/tree/64e45702080a4fd60873ba0fbd0de6f08a16520b)
into `bench/five_games/work/PufferLib`. Set `PUFFERLIB` to a clean checkout
at that commit to reuse it. The CUDA stage builds inside that checkout.

Each plugin runs beside a direct build of the same C game for a million
agent decisions. The checker compares observations, rewards, terminal flags
and episode boundaries, including resets. Then each game gets 1,024 episodes
of random play. The command prints the output directory under
`bench/five_games/runs/`. See `run.json` for versions and parity counts and
`<game>/random/episodes.csv` for the individual scores.

**A passing check establishes plugin parity.** Random play is a diagnostic.
Only scores from stock and untrained policies can set a learning target.

## Run the learning experiment

Use the same source revision on both hosts. Each phase repeats the parity
checks before touching policy seeds. Keep the complete output directories.

1. **Linux with NVIDIA CUDA**. Use a BF16-capable GPU, the CUDA development
   toolkit, NCCL, NVML, OpenMP, OpenGL, clang, ccache, curl and tar. PufferLib's
   build downloads raylib 5.5. This stage trains ten stock and ten game-tuned
   policies per game, saving the final checkpoint of each run.

   ```sh
   python3 bench/five_games/run.py stock --out runs/five-stock
   ```

2. **Apple silicon with Metal and Xcode command line tools**. Copy the entire
   `runs/five-stock` directory here. The CPU scorer evaluates both stock arms,
   random play and ten untrained initializations per game. Exporting initial
   weights performs zero updates. The asynchronous trainer still collects an
   unused rollout.

   ```sh
   python3 bench/five_games/run.py calibrate --stock runs/five-stock --out runs/five-calibration
   git add -- bench/five_games/targets.json
   git diff --cached -- bench/five_games/targets.json
   git commit --only -m "Freeze five-game thresholds before Metal training" -- bench/five_games/targets.json
   ```

   Review every target before committing. A game needs ten complete scores in
   each calibration block and at least nine stock scores above the best
   untrained score. Otherwise its target stays null and it counts as unlearned.

3. **The same Mac**. Run both MetalPuffer recipes and rebuild the decision.

   ```sh
   python3 bench/five_games/run.py train --calibration runs/five-calibration --out runs/five-metal
   python3 bench/five_games/run.py report --calibration runs/five-calibration --results runs/five-metal
   ```

   The report checks the committed thresholds against the calibration rows and
   reads the evaluation files again. `runs/five-metal/report.json` includes
   scores, medians, worst finished runs, failures and pass counts. A completed
   study below the four-game threshold writes the report and exits nonzero.

### Interruptions and failures

Use a fresh output directory for each phase. If a phase stops after saving
`run.json`, repeat that command with `--resume`. Preserve the checkout,
binaries, inputs and host. The runner checks the prior metadata and files,
keeps finished and failed seeds, marks interrupted policy attempts as failed
and continues with the remaining seeds. Each training process has a four-hour
timeout and each scorer has 24 hours. Stock training exits nonzero on failed
seeds. Transfer those records too. Never retry a failed policy or remove a slot.

### Scoring details

* Each policy plays the same 1,024 environment seeds on the CPU with fresh
  recurrent state, using the largest logit or the continuous action mean.
* Drone trains with 64 agents per world. Evaluation uses one drone per world
  and weights hover and race equally, even when their episode counts differ.
* Enduro clears its terminal flag during a failed-day reset. The plugin keeps
  that training behavior. The scorer reads the day counters and stops after
  the first failure or ten completed days.
* Stock Asteroids uses its point encoder. MetalPuffer uses the shared flat
  encoder. This study tests learning across tasks and makes no speed comparison.

## Test without a GPU

The following also exercises the pinned INI parser, both checkpoint readers
with synthetic weights, interruption handling and the four-game rule.

```sh
python3 -B bench/five_games/run.py check --out runs/five-ci
PUFFERLIB="$PWD/bench/five_games/work/PufferLib" FIVE_GAME_BUILD="$PWD/runs/five-ci/build" \
  python3 -B -m unittest discover -s bench/five_games
```
