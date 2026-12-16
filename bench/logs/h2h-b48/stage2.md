## Follow-up: CPU's part without staleness (FC)

- 48 runs, steps [300023808], median SPS 34.60M (17.30M trained), ko_rate 1.000-1.000
- training Elo: mean 1802, median 1796, quartiles 1487-1961, range 1439-2627; Elo >= 1800: 24/48; low mode (< 1500): 13/48

Training Elo differences along the run, paired by seed (mean, 95% BCa CI, sign-flip p):

| iteration (steps) | F - FC | FC - FS | FC - FL | FC - A0 |
|---|---|---|---|---|
| 160 (21M) | -6 (-7 to -4), p 0.0000 | +1 (-0 to +1), p 0.2535 | +0 (-0 to +1), p 0.2500 | +4 (-0 to +7), p 0.0812 |
| 288 (38M) | -7 (-8 to -5), p 0.0000 | +1 (-0 to +2), p 0.2517 | +1 (-0 to +1), p 0.1915 | +4 (-1 to +7), p 0.0651 |
| 384 (50M) | -9 (-11 to -8), p 0.0000 | +1 (-0 to +2), p 0.1239 | +0 (-1 to +1), p 0.3471 | +4 (+0 to +8), p 0.0369 |
| 576 (75M) | -16 (-22 to -11), p 0.0000 | -4 (-11 to +1), p 0.1907 | -3 (-8 to +3), p 0.3767 | +1 (-5 to +6), p 0.8390 |
| 768 (101M) | -20 (-35 to -10), p 0.0012 | -5 (-14 to +1), p 0.2077 | -7 (-17 to +1), p 0.1175 | +1 (-14 to +16), p 0.8866 |
| 1152 (151M) | -27 (-59 to +7), p 0.1250 | +3 (-26 to +29), p 0.8134 | +8 (-16 to +40), p 0.5733 | +13 (-17 to +44), p 0.3956 |
| 1728 (226M) | -63 (-117 to -14), p 0.0191 | +17 (-27 to +57), p 0.4474 | +26 (-9 to +80), p 0.2619 | +3 (-52 to +49), p 0.9194 |
| 2289 (300M) | -105 (-186 to -39), p 0.0057 | +23 (-31 to +79), p 0.4342 | +36 (-20 to +117), p 0.3127 | +17 (-56 to +87), p 0.6543 |

### Head to head, stochastic (primary)

| first vs second | mean score | 95% CI (BCa) | 95% CI (t) | p sign-flip | p t-test | p Wilcoxon | seeds above 0.5 (sign test p) | Holm p (F vs FC, FC vs FS) | Elo equivalent |
|---|---|---|---|---|---|---|---|---|---|
| F vs FC | 0.473 | 0.437 to 0.506 | 0.437 to 0.509 | 0.1372 | 0.1353 | 0.0538 | 14/47 (0.0079) | 0.2743 | -18.8 |
| FC vs FS | 0.487 | 0.460 to 0.503 | 0.466 to 0.508 | 0.2401 | 0.2217 | 0.4951 | 22/45 (1.0000) | 0.2743 | -8.9 |
| FC vs FL | 0.495 | 0.468 to 0.513 | 0.473 to 0.518 | 0.7199 | 0.6905 | 0.9643 | 23/47 (1.0000) | descriptive | -3.1 |
| FC vs A0 | 0.488 | 0.450 to 0.522 | 0.451 to 0.524 | 0.5110 | 0.5024 | 0.3558 | 20/46 (0.4614) | descriptive | -8.6 |

### Head to head, deterministic

| first vs second | mean score | 95% CI (BCa) | 95% CI (t) | p sign-flip | p t-test | p Wilcoxon | seeds above 0.5 (sign test p) | Holm p (F vs FC, FC vs FS) | Elo equivalent |
|---|---|---|---|---|---|---|---|---|---|
| F vs FC | 0.470 | 0.432 to 0.507 | 0.432 to 0.509 | 0.1314 | 0.1299 | 0.1727 | 18/45 (0.2327) | 0.2629 | -20.6 |
| FC vs FS | 0.488 | 0.459 to 0.505 | 0.465 to 0.510 | 0.3074 | 0.2816 | 0.5550 | 24/47 (1.0000) | 0.3074 | -8.6 |
| FC vs FL | 0.495 | 0.465 to 0.516 | 0.470 to 0.520 | 0.7278 | 0.7063 | 0.8437 | 23/46 (1.0000) | descriptive | -3.3 |
| FC vs A0 | 0.487 | 0.446 to 0.524 | 0.446 to 0.527 | 0.5125 | 0.5068 | 0.3616 | 21/48 (0.4709) | descriptive | -9.3 |

### Exploratory: F against several conditions at once (stochastic)

| comparison | mean score | 95% CI (t) | Elo (95% CI) | p sign-flip | p Wilcoxon | seeds above 0.5 (sign test p) |
|---|---|---|---|---|---|---|
| F vs the mean of A0, FS, FL, FC | 0.4705 | 0.4461 to 0.4949 | -20.5 (-37.6 to -3.6) | 0.0156 | 0.0326 | 16/46 (0.0541) |
| F vs the mean of FL, FC (nothing stale) | 0.4733 | 0.4441 to 0.5025 | -18.6 (-39.0 to +1.7) | 0.0712 | 0.0903 | 17/47 (0.0789) |
| A0 vs the mean of FS, FL, FC | 0.5021 | 0.4698 to 0.5344 | +1.4 (-21.0 to +23.9) | 0.8990 | 0.7242 | 25/48 (0.8854) |

### Clip fraction and approximate KL, means per run (iterations 1-768 = the first 101M steps)

| condition | clipfrac, first 101M | clipfrac, whole run | KL, first 101M | KL, whole run |
|---|---|---|---|---|
| A0 | 0.00206 | 0.00156 | 0.000270 | 0.000196 |
| F | 0.00517 | 0.00376 | 0.000583 | 0.000412 |
| FL | 0.00208 | 0.00155 | 0.000273 | 0.000196 |
| FS | 0.00207 | 0.00154 | 0.000272 | 0.000195 |
| FC | 0.00210 | 0.00156 | 0.000273 | 0.000197 |

- clipfrac_early F - FL: +0.003093, F higher at 48/48, sign-flip p 0.0000
- kl_early F - FL: +0.000310, F higher at 48/48, sign-flip p 0.0000
- clipfrac_early F - FC: +0.003077, F higher at 48/48, sign-flip p 0.0000
- kl_early F - FC: +0.000310, F higher at 48/48, sign-flip p 0.0000
- clipfrac_early FL - FS: +0.000011, FL higher at 21/48, sign-flip p 0.6278
- kl_early FL - FS: +0.000001, FL higher at 22/48, sign-flip p 0.4830
- clipfrac_early FC - FS: +0.000027, FC higher at 24/48, sign-flip p 0.2789
- kl_early FC - FS: +0.000002, FC higher at 24/48, sign-flip p 0.3034
- clipfrac_early FS - A0: +0.000015, FS higher at 29/48, sign-flip p 0.5747
- kl_early FS - A0: +0.000001, FS higher at 28/48, sign-flip p 0.4330

Seat 0's mean score over all 11040 evals: 0.4933 (Elo -4.6)
