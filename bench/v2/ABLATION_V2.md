# MetalPuffer v2 on the M4: ablation and speed log

The plan is `bench/v2/PLAN.md`, written before any run here. This file records every run of that plan.

- **Workload.** The matched Breakout workload of the cross-platform benchmark's Track A: a MinGRU of hidden size 32
  and 4 layers, 4,096 envs × 32 steps, 2 minibatches, 1 epoch, 54,919,168 agent steps, PufferLib's Breakout
  discount, clip and loss weights. Each row adds the flags it names.
- **Scores are raw Breakout scores** (maximum 864). The training return is the mean score of the last 512 episodes
  that finished in training. The evaluator score is the benchmark's independent evaluator on the final checkpoint:
  1,024 episodes in the reference env on the CPU.
- **Seeds.** Development rows use 301–305; a 12-seed check uses 301–312; gates use 401–430.
- **Speed.** Steps/s is the whole run's agent steps over its wall time, as the engine logs it. The swap column says
  how much swap the Mac had in use: with swap in use a speed figure is exploratory.
- **Records.** One file per row in `bench/v2/results/`, with each run's seed, commit, binary and shader hashes and
  figures. The table below is generated from them by `python3 bench/v2/ablate.py table`. A row's flags never change
  and no run is replaced.

## Every row

<!-- table:begin -->
<!-- table:end -->

## Phase 1: the learning ablation

(Filled in as the rows run.)
