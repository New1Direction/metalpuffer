## Training runs

| condition | runs | steps | median SPS (trained) | median wall s | training Elo | Elo >= 1800 | ko_rate |
|---|---|---|---|---|---|---|---|
| baseline cb1ab54 | 48 | 300023808 | 38.02M (not printed) | 7.89 | mean 1785, median 1772, quartiles 1494-1974, range 1445-2641 | 21/48 | 1.000-1.000 |
| final 1132756 | 48 | 300023808 | 76.39M (38.20M) | 3.93 | mean 1697, median 1673, quartiles 1468-1854, range 1421-2397 | 15/48 | 1.000-1.000 |
| final, MP_CPU_LAG=0 | 48 | 300023808 | 66.80M (33.40M) | 4.49 | mean 1766, median 1782, quartiles 1501-1865, range 1447-2790 | 23/48 | 1.000-1.000 |
| final, MP_CPU_SHARE=0 (= 9478414) | 48 | 300023808 | 62.55M (31.28M) | 4.80 | mean 1779, median 1786, quartiles 1536-1968, range 1445-2290 | 21/48 | 1.000-1.000 |

Training Elo, paired by seed (each condition minus the baseline; seeds are the units):

| contrast | mean diff | 95% CI (BCa) | 95% CI (t) | p sign-flip | p t-test | p Wilcoxon | seeds above (sign test p) |
|---|---|---|---|---|---|---|---|
| F - A0 | -88 | -178 to -11 | -174 to -2 | 0.0441 | 0.0458 | 0.0167 | 16/48 (0.0293) |
| FL - A0 | -19 | -112 to 63 | -110 to 71 | 0.6733 | 0.6681 | 0.9694 | 27/48 (0.4709) |
| FS - A0 | -6 | -64 to 61 | -70 to 58 | 0.8590 | 0.8546 | 0.9282 | 25/48 (0.8854) |
| F - FS | -82 | -160 to -16 | -156 to -8 | 0.0302 | 0.0313 | 0.0260 | 14/47 (0.0079) |
| F - FL | -69 | -123 to -11 | -127 to -11 | 0.0201 | 0.0216 | 0.0073 | 13/48 (0.0021) |
| FL - FS | -14 | -78 to 48 | -79 to 52 | 0.6807 | 0.6787 | 0.9695 | 26/47 (0.5601) |

Training Elo distribution (runs per 100-Elo bin):

| bin | baseline cb1ab54 | final 1132756 | final, MP_CPU_LAG=0 | final, MP_CPU_SHARE=0 (= 9478414) |
|---|---|---|---|---|
| 1400 to 1500 | 13 ############# | 16 ################ | 12 ############ | 11 ########### |
| 1500 to 1600 | 4 #### | 3 ### | 4 #### | 3 ### |
| 1600 to 1700 | 3 ### | 7 ####### | 5 ##### | 5 ##### |
| 1700 to 1800 | 7 ####### | 7 ####### | 4 #### | 8 ######## |
| 1800 to 1900 | 4 #### | 7 ####### | 12 ############ | 4 #### |
| 1900 to 2000 | 7 ####### | 2 ## | 3 ### | 9 ######### |
| 2000 to 2100 | 3 ### | 2 ## | 3 ### | 3 ### |
| 2100 to 2200 | 2 ## | 2 ## | 3 ### | 3 ### |
| 2200 to 2300 | 3 ### | 1 # | 0  | 2 ## |
| 2300 to 2400 | 1 # | 1 # | 1 # | 0  |
| 2400 to 2500 | 0  | 0  | 0  | 0  |
| 2500 to 2600 | 0  | 0  | 0  | 0  |
| 2600 to 2700 | 1 # | 0  | 0  | 0  |
| 2700 to 2800 | 0  | 0  | 1 # | 0  |

Runs ending in the upper group (Elo >= 1800), paired by seed (exact McNemar test):

- F vs A0: A0 upper and F lower at 11 seeds, the reverse at 5; p = 0.2101
- FL vs A0: A0 upper and FL lower at 8 seeds, the reverse at 10; p = 0.8145
- FS vs A0: A0 upper and FS lower at 5 seeds, the reverse at 5; p = 1.0000

Training Elo along the run, each condition minus A0 at the same step, paired by seed (mean, 95% BCa CI, sign-flip p):

| steps | F - A0 | FL - A0 | FS - A0 |
|---|---|---|---|
| 37M | -3 (-7 to +1), p 0.180 | +3 (-1 to +7), p 0.144 | +3 (-1 to +7), p 0.129 |
| 75M | -15 (-22 to -8), p 0.000 | +4 (-2 to +10), p 0.215 | +5 (-1 to +11), p 0.124 |
| 150M | -13 (-49 to +17), p 0.447 | +6 (-30 to +36), p 0.749 | +10 (-20 to +36), p 0.482 |
| 225M | -60 (-125 to -4), p 0.059 | -23 (-88 to +32), p 0.466 | -14 (-54 to +31), p 0.527 |
| 300M | -88 (-178 to -11), p 0.044 | -19 (-112 to +63), p 0.673 | -6 (-64 to +61), p 0.859 |

## Same-seed head-to-head

Score = wins + half the draws, both seat orders pooled. Mean over 48 seeds; H0: 0.500.


### Stochastic (primary)

| first vs second | mean score | 95% CI (BCa) | 95% CI (t) | p sign-flip | p t-test | p Wilcoxon | seeds above 0.5 (sign test p) | Holm p (isolation) |
|---|---|---|---|---|---|---|---|---|
| F vs A0 | 0.469 | 0.434 to 0.500 | 0.435 to 0.504 | 0.0787 | 0.0781 | 0.0196 | 14/47 (0.0079) | primary |
| FS vs A0 | 0.509 | 0.479 to 0.543 | 0.476 to 0.543 | 0.5804 | 0.5707 | 0.5033 | 23/44 (0.8804) | 1.0000 |
| FL vs A0 | 0.497 | 0.463 to 0.531 | 0.462 to 0.532 | 0.8524 | 0.8517 | 0.4998 | 21/48 (0.4709) | 1.0000 |
| F vs FS | 0.466 | 0.435 to 0.491 | 0.438 to 0.494 | 0.0168 | 0.0199 | 0.0009 | 11/47 (0.0003) | 0.0842 |
| F vs FL | 0.474 | 0.439 to 0.495 | 0.446 to 0.502 | 0.0628 | 0.0634 | 0.1307 | 19/48 (0.1934) | 0.2511 |
| FL vs FS | 0.493 | 0.481 to 0.505 | 0.481 to 0.506 | 0.2707 | 0.2668 | 0.2204 | 21/46 (0.6587) | 0.8120 |

| first vs second | Elo equivalent of the mean score (95% CI, BCa) | wins | draws (of which timeouts) | losses | seat 0's mean score |
|---|---|---|---|---|---|
| F vs A0 | -21.4 (-46.4 to +0.1) | 0.162 | 0.614 (0.000) | 0.224 | 0.494 |
| FS vs A0 | +6.5 (-14.9 to +29.7) | 0.195 | 0.629 (0.000) | 0.176 | 0.494 |
| FL vs A0 | -2.3 (-25.5 to +21.5) | 0.181 | 0.631 (0.000) | 0.188 | 0.495 |
| F vs FS | -23.6 (-45.3 to -6.5) | 0.149 | 0.634 (0.000) | 0.217 | 0.495 |
| F vs FL | -18.4 (-42.8 to -3.3) | 0.148 | 0.651 (0.000) | 0.201 | 0.495 |
| FL vs FS | -4.8 (-13.0 to +3.7) | 0.146 | 0.695 (0.000) | 0.160 | 0.495 |

### Deterministic (argmax)

| first vs second | mean score | 95% CI (BCa) | 95% CI (t) | p sign-flip | p t-test | p Wilcoxon | seeds above 0.5 (sign test p) | Holm p (isolation) |
|---|---|---|---|---|---|---|---|---|
| F vs A0 | 0.466 | 0.427 to 0.500 | 0.428 to 0.504 | 0.0760 | 0.0759 | 0.0388 | 17/47 (0.0789) | primary |
| FS vs A0 | 0.508 | 0.473 to 0.544 | 0.471 to 0.545 | 0.6731 | 0.6662 | 0.7709 | 22/48 (0.6655) | 1.0000 |
| FL vs A0 | 0.497 | 0.460 to 0.534 | 0.458 to 0.535 | 0.8646 | 0.8624 | 0.5758 | 21/47 (0.5601) | 1.0000 |
| F vs FS | 0.464 | 0.431 to 0.492 | 0.433 to 0.496 | 0.0261 | 0.0276 | 0.0034 | 13/47 (0.0031) | 0.1304 |
| F vs FL | 0.471 | 0.434 to 0.496 | 0.440 to 0.502 | 0.0645 | 0.0653 | 0.1218 | 18/46 (0.1839) | 0.2579 |
| FL vs FS | 0.494 | 0.480 to 0.510 | 0.479 to 0.509 | 0.4522 | 0.4479 | 0.2797 | 22/47 (0.7709) | 1.0000 |

| first vs second | Elo equivalent of the mean score (95% CI, BCa) | wins | draws (of which timeouts) | losses | seat 0's mean score |
|---|---|---|---|---|---|
| F vs A0 | -23.7 (-51.1 to -0.0) | 0.145 | 0.642 (0.000) | 0.213 | 0.494 |
| FS vs A0 | +5.5 (-18.5 to +31.0) | 0.178 | 0.659 (0.000) | 0.162 | 0.494 |
| FL vs A0 | -2.3 (-27.9 to +23.5) | 0.166 | 0.662 (0.000) | 0.172 | 0.495 |
| F vs FS | -24.9 (-48.5 to -5.2) | 0.132 | 0.664 (0.000) | 0.204 | 0.495 |
| F vs FL | -20.2 (-46.4 to -3.1) | 0.130 | 0.682 (0.000) | 0.188 | 0.495 |
| FL vs FS | -4.0 (-13.8 to +6.8) | 0.129 | 0.730 (0.000) | 0.141 | 0.495 |

Per-seed F vs A0 scores (stochastic), seeds 1000-1047 in order:

0.496 0.497 0.462 0.487 0.409 0.522 0.410 0.486 0.581 0.468 0.512 0.357 0.552 0.444 0.496 0.524 0.500 0.115 0.511 0.134 0.497 0.498 0.498 0.548 0.501 0.445 0.388 0.557 0.132 0.515 0.477 0.491 0.893 0.533 0.373 0.548 0.500 0.452 0.497 0.496 0.492 0.335 0.485 0.497 0.497 0.429 0.487 0.499

Spearman correlation across seeds between F - A0 training Elo and F's head-to-head score: +0.435

## Round robin: all 96 A0 and F agents (stochastic, both seat orders)

Bradley-Terry ratings on one Elo scale, shifted so the mean baseline agent is 0:

- baseline cb1ab54: mean 0, median 71, quartiles -204-93, range -217-157
- final 1132756: mean -22, median 57, quartiles -208-86, range -214-148

| bin | baseline cb1ab54 | final 1132756 |
|---|---|---|
| -225 to -200 | 13 ############# | 16 ################ |
| -200 to -175 | 0  | 0  |
| -175 to -150 | 0  | 0  |
| -150 to -125 | 0  | 0  |
| -125 to -100 | 0  | 0  |
| -100 to -75 | 0  | 0  |
| -75 to -50 | 0  | 1 # |
| -50 to -25 | 2 ## | 0  |
| -25 to 0 | 1 # | 1 # |
| 0 to 25 | 1 # | 3 ### |
| 25 to 50 | 1 # | 1 # |
| 50 to 75 | 10 ########## | 10 ########## |
| 75 to 100 | 11 ########### | 8 ######## |
| 100 to 125 | 4 #### | 7 ####### |
| 125 to 150 | 3 ### | 1 # |
| 150 to 175 | 2 ## | 0  |

| contrast | mean diff | 95% CI (BCa) | 95% CI (t) | p sign-flip | p t-test | p Wilcoxon | seeds above (sign test p) |
|---|---|---|---|---|---|---|---|
| F - A0 rating | -22.1 | -52.1 to 3.0 | -50.4 to 6.2 | 0.1249 | 0.1234 | 0.1856 | 21/48 (0.4709) |

Every F agent against every A0 agent (2304 pairings): mean score 0.4740 (Elo -18.1); 95% CI over seeds (two-way bootstrap) 0.4404 to 0.5058; permutation p (labels swapped within seeds, 20000 draws) 0.1268

Repeat check: the 48 same-seed F vs A0 matchups were played twice with different eval seeds; mean absolute difference 0.0007, largest 0.0035.

Spearman correlation between an agent's training Elo and its round-robin rating: all 96 +0.650; A0 only +0.588; F only +0.705

Seat 0's mean score over all round-robin games: 0.4930
