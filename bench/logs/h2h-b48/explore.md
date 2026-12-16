A0: low mode at 13/48 seeds
F: low mode at 16/48 seeds
FL: low mode at 12/48 seeds
FS: low mode at 11/48 seeds
mean round-robin score: low-mode agents 0.257-0.270, high-mode agents 0.437-0.700
seeds in the low mode under every condition: [1001, 1014, 1016, 1021, 1022, 1024, 1036, 1043, 1044, 1047]
seeds in the low mode under no condition: 31

F vs A0 (stochastic), by mode (F/A0):
  high/high: 31 seeds, mean score 0.478 (range 0.335-0.581)
  low/low: 12 seeds, mean score 0.498 (range 0.496-0.501)
  high/low: 1 seeds, mean score 0.893 (range 0.893-0.893)
  low/high: 4 seeds, mean score 0.206 (range 0.115-0.444)
  mode mismatches: F low and A0 high at 4 seeds, the reverse at 1; McNemar p = 0.375
  both high: mean 0.4783 (95% CI 0.4552 to 0.4979; Elo -15.1), sign-flip p 0.0586, F above 0.5 at 11/31 (sign p 0.1496)
  same mode (both low or both high): mean 0.4839 over 43 seeds

F vs FL (stochastic), by mode (F/FL):
  high/high: 32 seeds, mean score 0.497 (range 0.371-0.607)
  low/low: 12 seeds, mean score 0.499 (range 0.497-0.501)
  low/high: 4 seeds, mean score 0.207 (range 0.138-0.344)
  mode mismatches: F low and FL high at 4 seeds, the reverse at 0; McNemar p = 0.125
  both high: mean 0.4973 (95% CI 0.4773 to 0.5156; Elo -1.9), sign-flip p 0.7860, F above 0.5 at 16/32 (sign p 1.0000)
  same mode (both low or both high): mean 0.4978 over 44 seeds

F vs FS (stochastic), by mode (F/FS):
  high/high: 32 seeds, mean score 0.481 (range 0.303-0.737)
  low/low: 11 seeds, mean score 0.499 (range 0.497-0.501)
  low/high: 5 seeds, mean score 0.300 (range 0.136-0.474)
  mode mismatches: F low and FS high at 5 seeds, the reverse at 0; McNemar p = 0.062
  both high: mean 0.4809 (95% CI 0.4558 to 0.5115; Elo -13.3), sign-flip p 0.1957, F above 0.5 at 10/32 (sign p 0.0501)
  same mode (both low or both high): mean 0.4854 over 43 seeds

FL vs A0 (stochastic), by mode (FL/A0):
  high/high: 33 seeds, mean score 0.490 (range 0.351-0.587)
  low/low: 10 seeds, mean score 0.499 (range 0.496-0.502)
  high/low: 3 seeds, mean score 0.801 (range 0.652-0.883)
  low/high: 2 seeds, mean score 0.131 (range 0.131-0.132)
  mode mismatches: FL low and A0 high at 2 seeds, the reverse at 3; McNemar p = 1.000
  both high: mean 0.4905 (95% CI 0.4705 to 0.5088; Elo -6.6), sign-flip p 0.3434, FL above 0.5 at 13/33 (sign p 0.2962)
  same mode (both low or both high): mean 0.4925 over 43 seeds

FS vs A0 (stochastic), by mode (FS/A0):
  high/high: 34 seeds, mean score 0.502 (range 0.275-0.727)
  low/low: 10 seeds, mean score 0.500 (range 0.498-0.501)
  high/low: 3 seeds, mean score 0.747 (range 0.523-0.870)
  low/high: 1 seeds, mean score 0.139 (range 0.139-0.139)
  mode mismatches: FS low and A0 high at 1 seeds, the reverse at 3; McNemar p = 0.625
  both high: mean 0.5021 (95% CI 0.4734 to 0.5285; Elo +1.5), sign-flip p 0.8852, FS above 0.5 at 17/34 (sign p 1.0000)
  same mode (both low or both high): mean 0.5016 over 44 seeds

FL vs FS (stochastic), by mode (FL/FS):
  high/high: 36 seeds, mean score 0.493 (range 0.379-0.624)
  low/low: 11 seeds, mean score 0.500 (range 0.498-0.501)
  low/high: 1 seeds, mean score 0.426 (range 0.426-0.426)
  mode mismatches: FL low and FS high at 1 seeds, the reverse at 0; McNemar p = 1.000
  both high: mean 0.4928 (95% CI 0.4777 to 0.5088; Elo -5.0), sign-flip p 0.3776, FL above 0.5 at 15/36 (sign p 0.4050)
  same mode (both low or both high): mean 0.4945 over 47 seeds

Training Elo differences along the run (mean, 95% BCa CI, sign-flip p):
| iteration (steps) | F - FL | F - A0 | FL - A0 | FS - A0 |
|---|---|---|---|---|
| 32 (4M) | +0 (-0 to +1), p 0.2979 | +7 (+6 to +9), p 0.0000 | +7 (+6 to +8), p 0.0000 | +7 (+6 to +8), p 0.0000 |
| 80 (10M) | -2 (-3 to -1), p 0.0036 | +1 (-4 to +5), p 0.7113 | +2 (-2 to +6), p 0.2695 | +3 (-2 to +6), p 0.2201 |
| 160 (21M) | -5 (-6 to -4), p 0.0000 | -2 (-6 to +2), p 0.3351 | +3 (-1 to +7), p 0.1345 | +3 (-1 to +7), p 0.1429 |
| 288 (38M) | -6 (-8 to -5), p 0.0000 | -3 (-7 to +1), p 0.1751 | +3 (-1 to +7), p 0.1364 | +3 (-1 to +7), p 0.1268 |
| 384 (50M) | -9 (-11 to -7), p 0.0000 | -5 (-9 to -1), p 0.0155 | +4 (-0 to +7), p 0.0672 | +3 (-1 to +7), p 0.1061 |
| 576 (75M) | -19 (-26 to -13), p 0.0000 | -16 (-22 to -9), p 0.0001 | +3 (-3 to +9), p 0.3185 | +5 (-1 to +11), p 0.1360 |
| 768 (101M) | -27 (-43 to -14), p 0.0003 | -19 (-34 to -6), p 0.0096 | +8 (-6 to +23), p 0.2964 | +6 (-9 to +20), p 0.4321 |
| 1152 (151M) | -18 (-45 to +11), p 0.2118 | -13 (-50 to +18), p 0.4559 | +5 (-32 to +36), p 0.7755 | +10 (-20 to +36), p 0.5064 |
| 1728 (226M) | -37 (-74 to +7), p 0.0743 | -60 (-127 to -4), p 0.0595 | -23 (-89 to +33), p 0.4762 | -14 (-54 to +32), p 0.5400 |
| 2289 (300M) | -68 (-123 to -10), p 0.0201 | -88 (-179 to -11), p 0.0442 | -19 (-110 to +64), p 0.6732 | -6 (-65 to +61), p 0.8585 |
