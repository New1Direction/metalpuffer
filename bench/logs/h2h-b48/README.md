# Duel Arena self-play study

We trained five configurations on 48 matching seeds, with 300,023,808 environment steps per run. Each pair of agents played from both seats. The score gives one point for a win and half for a draw. Statistical tests use training seeds as the independent observations.

| Label in the reports | How to run it | Total steps/s | Score against baseline |
|---|---|---:|---:|
| A0 | Previous version at [cb1ab54](https://github.com/New1Direction/metalpuffer/commit/cb1ab54ebbcdaca7097742d92f1cc468cf8b2299) | 38.02M | 50% by definition |
| FL | **Current self-play default** with CPU gradients applied in the same iteration | 66.80M | 49.67% |
| F | `MP_CPU_LAG=1` for deferred CPU training | 76.39M | 46.93% |
| FS | `MP_CPU_SHARE=0` for GPU training | 62.55M | 50.94% |
| FC | `MP_CPU_SHARE=0.62 MP_CPU_LAG=0` for the fixed-share control | 34.60M | 48.76% |

Rates are medians over the 48 runs. The learner trains on half the reported steps. Scores are means of the same-seed games with stochastic actions. The [primary comparison](report.md) between F and A0 had a two-sided paired permutation p-value of 0.079. The uncertainty leaves room for a loss of strength. The release therefore uses FL for self-play and keeps F available for throughput comparisons. The label **final** in the archived reports names the experimental F build.

## Evidence

- [Study plan](PLAN.md), [matched games and round robin](report.md), [fixed-share control](stage2.md) and [exploratory analysis](explore.md)
- [Paired reanalysis of the pilot](repaired.md) and [input values](pilot.csv)
- [Training runs](train/), [control runs](train_fc/), [training trajectories](elo_traj.csv.gz) and [control trajectories](elo_traj_fc.csv.gz)
- [Matched evaluations](matched.csv), [round robin](rr.csv) and [follow-up evaluations](fc.csv)
- [Training log](train.log), [control training log](train_fc.log), [evaluation log](evals.log) and [control evaluation log](evals_fc.log)

## Reproduce the analysis

Run these commands from the repository root with Python 3.10 or later. The reports use the checked-in data and the Python standard library. No GPU or model weights are needed.

```bash
cd bench/logs/h2h-b48/tools
python3 -m unittest discover -p 'test_*.py'
python3 h2h_stats.py
python3 h2h_analyze.py
python3 h2h_explore.py
python3 h2h_stage2.py
python3 repaired.py
```

## Play new matches

Build the current checkout and a separate checkout of the [baseline](https://github.com/New1Direction/metalpuffer/commit/cb1ab54ebbcdaca7097742d92f1cc468cf8b2299). Set `H2H_REFEREE` to the absolute path of the baseline directory. The following commands train 240 agents in the [original randomized order](training_order.txt) followed by the fixed-share control using [configuration B](../../RESULTS.md), then evaluate them with one worker. Use a fresh output directory without spaces. The CPU split adapts to timing, so repeating a seed can produce different weights.

```bash
# From bench/logs/h2h-b48/tools
export H2H_REFEREE=/path/to/built-baseline
out=$(mktemp -d)
python3 run_training.py "$H2H_REFEREE" "$out"
export H2H_CHECKPOINTS="$out/ckpt"
python3 gen_jobs.py
python3 h2h_eval.py ../matched.tsv new-matches.csv
python3 h2h_eval.py ../rr.tsv new-round-robin.csv
python3 h2h_eval.py ../fc_jobs.tsv new-control.csv
```

The evaluator resumes completed rows in an existing output file. Use a fresh output path for new checkpoints. Each evaluation counts the first 81,920 games the GPU reports. Their order can vary, so repeating the same evaluation can change the last decimal place of a score.
