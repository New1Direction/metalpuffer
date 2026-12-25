# Independent Protein sweep on RedBlueDoors

[Frozen design](PLAN.md) · [Commands](README.md) · [Pilot](../raw/reliability/pilot.jsonl.gz) · [Sweep](../raw/reliability/screen.jsonl.gz)

Each launch trained two groups of 256 independent models concurrently on the M4. Each of the 32 settings used all 512 development seeds exactly once, giving 16,384 trained policies and 16.384 billion training decisions. There was no transfer. Each model saw 100 held-out games at each of seven marks. These evaluations were used for selection, so their outcomes are development estimates.

Setting **1** qualified and ranked first for confirmation. Only the [new training pairs](RESULTS.md) test generalization.

## Reliability by setting

Miss counts policies winning fewer than 70 of 100 final games. Zero counts policies with no final wins. The lower decile is the mean of the 52 lowest final returns. Eligibility uses both marks, the absolute gate and the number of misses relative to the original. The procedure does not select an individual policy or use speed as a tiebreaker. See [selection](PLAN.md#development-and-selection).

| ID | Width | LR | Entropy | 100K wins | 100K return | 1M wins | 1M return | Low decile | Miss | Zero | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 16 | 0.004 | 0.02 | 60.22% | 0.5832 | 97.55% | 0.9632 | 0.7461 | 13 | 7 | excluded |
| 1 | 32 | 0.004 | 0.02 | 84.64% | 0.8256 | 98.83% | 0.9762 | 0.8731 | 6 | 5 | **selected** |
| 2 | 16 | 0.004 | 0.04 | 43.12% | 0.4079 | 92.37% | 0.9113 | 0.2357 | 40 | 30 | excluded |
| 3 | 32 | 0.004 | 0.04 | 73.42% | 0.7075 | 98.08% | 0.9686 | 0.7990 | 10 | 6 | excluded |
| 4 | 16 | 0.004 | 0.08 | 18.22% | 0.1497 | 82.83% | 0.8146 | 0.0000 | 92 | 60 | excluded |
| 5 | 32 | 0.004 | 0.08 | 43.90% | 0.4075 | 96.31% | 0.9509 | 0.6252 | 19 | 13 | excluded |
| 6 | 16 | 0.004 | 0.12 | 15.43% | 0.1153 | 82.01% | 0.8011 | 0.0018 | 99 | 37 | excluded |
| 7 | 32 | 0.004 | 0.12 | 29.58% | 0.2592 | 96.79% | 0.9536 | 0.6659 | 18 | 9 | excluded |
| 8 | 16 | 0.006 | 0.02 | 71.85% | 0.6971 | 95.08% | 0.9384 | 0.5014 | 26 | 18 | excluded |
| 9 | 32 | 0.006 | 0.02 | 83.86% | 0.8204 | 98.50% | 0.9729 | 0.8404 | 8 | 5 | eligible |
| 10 | 16 | 0.006 | 0.04 | 60.55% | 0.5777 | 93.23% | 0.9206 | 0.3267 | 35 | 25 | excluded |
| 11 | 32 | 0.006 | 0.04 | 82.38% | 0.8026 | 97.34% | 0.9612 | 0.7258 | 14 | 12 | excluded |
| 12 | 16 | 0.006 | 0.08 | 28.62% | 0.2498 | 82.86% | 0.8159 | 0.0000 | 91 | 55 | excluded |
| 13 | 32 | 0.006 | 0.08 | 62.85% | 0.5962 | 97.85% | 0.9665 | 0.7773 | 11 | 11 | excluded |
| 14 | 16 | 0.006 | 0.12 | 19.12% | 0.1435 | 84.70% | 0.8292 | 0.0038 | 85 | 36 | excluded |
| 15 | 32 | 0.006 | 0.12 | 50.12% | 0.4590 | 98.73% | 0.9744 | 0.8599 | 7 | 1 | excluded |
| 16 | 16 | 0.008 | 0.02 | 71.70% | 0.6985 | 94.67% | 0.9342 | 0.4604 | 28 | 20 | excluded |
| 17 | 32 | 0.008 | 0.02 | 81.39% | 0.7981 | 96.19% | 0.9501 | 0.6165 | 21 | 17 | excluded |
| 18 | 16 | 0.008 | 0.04 | 63.36% | 0.6094 | 89.67% | 0.8838 | 0.0169 | 56 | 35 | excluded |
| 19 | 32 | 0.008 | 0.04 | 84.67% | 0.8282 | 97.10% | 0.9591 | 0.7044 | 15 | 14 | original |
| 20 | 16 | 0.008 | 0.08 | 37.19% | 0.3333 | 86.02% | 0.8473 | 0.0001 | 74 | 51 | excluded |
| 21 | 32 | 0.008 | 0.08 | 74.43% | 0.7138 | 98.31% | 0.9708 | 0.8194 | 10 | 6 | excluded |
| 22 | 16 | 0.008 | 0.12 | 22.15% | 0.1717 | 86.86% | 0.8503 | 0.0101 | 72 | 26 | excluded |
| 23 | 32 | 0.008 | 0.12 | 57.39% | 0.5337 | 98.30% | 0.9703 | 0.8182 | 9 | 3 | excluded |
| 24 | 16 | 0.010 | 0.02 | 71.51% | 0.6957 | 92.96% | 0.9177 | 0.2972 | 37 | 26 | excluded |
| 25 | 32 | 0.010 | 0.02 | 78.40% | 0.7677 | 95.25% | 0.9406 | 0.5235 | 25 | 22 | excluded |
| 26 | 16 | 0.010 | 0.04 | 69.77% | 0.6747 | 92.15% | 0.9090 | 0.2118 | 42 | 28 | excluded |
| 27 | 32 | 0.010 | 0.04 | 82.24% | 0.8047 | 97.33% | 0.9614 | 0.7274 | 14 | 13 | excluded |
| 28 | 16 | 0.010 | 0.08 | 42.70% | 0.3903 | 86.22% | 0.8488 | 0.0047 | 74 | 41 | excluded |
| 29 | 32 | 0.010 | 0.08 | 78.14% | 0.7558 | 97.95% | 0.9673 | 0.7853 | 11 | 7 | excluded |
| 30 | 16 | 0.010 | 0.12 | 26.83% | 0.2180 | 88.41% | 0.8633 | 0.0312 | 67 | 18 | excluded |
| 31 | 32 | 0.010 | 0.12 | 63.21% | 0.5917 | 99.28% | 0.9801 | 0.9148 | 4 | 3 | excluded |

## Validation and timing

In a separate full-budget pilot, 32 one-learner processes tested one policy from each setting. All 224 matched the mixed sweep on the recorded weight and evaluation digests, gradient norm, entropy, episode count, updates and scores. The first analysis failed because it assumed one-based rounds. The native JSON uses rounds 0 through 6. We fixed the index check in [the audit](screen.py) and validated the same pilot archive. No policy was retrained.

Training the mixed population of 512 took a median of 17.584 s (range 17.385–17.945 s) across 32 processes. All 32 settings share that clock. It does not identify a per-configuration training rate. Each trial still received one million decisions.

## Pilot scores

The pilot used 16 new seeds per setting. Individual rows use different seeds. These results have no bearing on the choice of setting.

| Setting | 100K wins | 1M wins | 1M return | Miss | Zero |
|---|---:|---:|---:|---:|---:|
| 0 | 51.12% | 100.00% | 0.9877 | 0 | 0 |
| 1 | 81.50% | 100.00% | 0.9877 | 0 | 0 |
| 2 | 42.19% | 93.75% | 0.9259 | 1 | 1 |
| 3 | 68.25% | 100.00% | 0.9878 | 0 | 0 |
| 4 | 11.56% | 89.62% | 0.8750 | 2 | 0 |
| 5 | 34.94% | 93.75% | 0.9258 | 1 | 1 |
| 6 | 15.94% | 81.56% | 0.7998 | 3 | 1 |
| 7 | 19.88% | 99.94% | 0.9853 | 0 | 0 |
| 8 | 63.94% | 93.75% | 0.9260 | 1 | 1 |
| 9 | 84.19% | 100.00% | 0.9878 | 0 | 0 |
| 10 | 48.25% | 93.75% | 0.9260 | 1 | 1 |
| 11 | 86.25% | 100.00% | 0.9879 | 0 | 0 |
| 12 | 31.56% | 77.12% | 0.7558 | 4 | 3 |
| 13 | 65.06% | 100.00% | 0.9878 | 0 | 0 |
| 14 | 16.88% | 90.44% | 0.8757 | 2 | 1 |
| 15 | 56.19% | 99.94% | 0.9864 | 0 | 0 |
| 16 | 81.81% | 93.81% | 0.9265 | 1 | 0 |
| 17 | 84.00% | 100.00% | 0.9878 | 0 | 0 |
| 18 | 47.31% | 87.50% | 0.8639 | 2 | 2 |
| 19 | 81.62% | 93.75% | 0.9261 | 1 | 1 |
| 20 | 41.12% | 93.75% | 0.9259 | 1 | 1 |
| 21 | 81.06% | 100.00% | 0.9878 | 0 | 0 |
| 22 | 22.69% | 87.62% | 0.8615 | 2 | 0 |
| 23 | 47.19% | 100.00% | 0.9873 | 0 | 0 |
| 24 | 70.75% | 93.88% | 0.9261 | 1 | 0 |
| 25 | 88.44% | 100.00% | 0.9878 | 0 | 0 |
| 26 | 79.69% | 88.50% | 0.8702 | 2 | 1 |
| 27 | 78.19% | 100.00% | 0.9877 | 0 | 0 |
| 28 | 41.62% | 100.00% | 0.9874 | 0 | 0 |
| 29 | 72.44% | 100.00% | 0.9879 | 0 | 0 |
| 30 | 19.69% | 84.25% | 0.8170 | 3 | 0 |
| 31 | 63.94% | 100.00% | 0.9874 | 0 | 0 |
