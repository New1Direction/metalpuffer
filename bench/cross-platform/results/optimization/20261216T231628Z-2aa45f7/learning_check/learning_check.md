# Learning-quality check of MP_MPS_GEMM=1 (optimization/PLAN.md)

**Kept** by the plan's three conditions:
- (a) no run diverged or logged a non-finite value (measured);
- (b) runs that never reached 50: none (measured);
- (c) final score, option minus baseline, per seed: mean -7.16, 95% t interval -23.56 to +9.23, against the margin -30 (calculated).

BCa interval -22.16 to +9.02; sign-flip p = 0.3773; t = -0.89 (calculated).

| | Baseline (frozen, default path) | MP_MPS_GEMM=1 |
|---|---|---|
| Runs | 30 | 30 |
| Final score, mean (SD) | 140.68 (30.20) | 133.52 (39.78) |
| Steady-state agent steps/s, median | 0.3264M | 0.3948M |
| Reached 20; KM median time | 30/30; 90.1 s | 30/30; 75.8 s |
| Reached 50; KM median time | 30/30; 126.9 s | 30/30; 104.7 s |
| Reached 100; KM median time | 28/30; 153.0 s | 26/30; 128.5 s |

Final scores and threshold times are measured; differences, intervals and tests are calculated. The table's rows other than the final score are descriptive (the plan).
