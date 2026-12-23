# Direct Duel Arena comparison

[Frozen follow-up](PLAN.md) · [Reproduction](README.md) · [Shipping regression](../REGRESSIONS.md)

The feature build **passed the direct-play non-inferiority check** against the original. Its mean score was **50.067%** of points. The paired difference was +0.134 percentage points, with a two-sided 95% interval of [-0.742, +1.011]. Allowing for printed precision gives [-0.842, +1.111]. A difference of zero means 50% for each build.

The training run is the sampling unit. We paired 2,048 fresh seeds, with 4,096 independently trained models in total, and no timeout, numerical failure or omitted pair. Each final model played one match in each seat against its opposite build trained on the same seed. Each match used 81,920 games and stochastic actions in the original referee. Across both seat orders this gives 335,544,320 games. The setup seed is separate.

A win earns one point and a draw earns half. The difference is feature score minus original score, averaged within training pair first. An advantage of one percentage point over 50% therefore corresponds to a two-point difference. The interval resamples the 2,048 complete pairs 20,000 times. The decision requires a lower bound of −2 points after a further 0.10 points of protection against rounding. Small changes to the last reported games are possible under a new GPU replay. The rounding allowance is for printing only.

These results apply to the **earlier** feature binary only. Raw models,
logs and match archives are omitted. No matches were played for the
[corrected build](../POST_PROFILE.md#cancelled-direct-play-follow-up).

## Paired results

All score columns below are from the feature policy's perspective. The four order subsets are descriptive and overlap.

| Subset | Pairs | Seat 0 | Seat 1 | Mean score | Difference (pp) |
|---|---:|---:|---:|---:|---:|
| All | 2,048 | 49.535% | 50.599% | 50.067% | +0.134 |
| Original trained first | 1,024 | 49.886% | 50.966% | 50.426% | +0.852 |
| Feature trained first | 1,024 | 49.185% | 50.232% | 49.708% | -0.583 |
| Original first in seat 0 | 1,024 | 49.641% | 50.701% | 50.171% | +0.342 |
| Feature first in seat 0 | 1,024 | 49.430% | 50.497% | 49.963% | -0.073 |

At printed precision, the feature policy scored above half in 976 pairs, exactly half in 76 and below half in 996. The standard deviation of the seat-averaged score was 10.116%.

## Adaptive training on these seeds

| Metric | Original median | Feature median | Mean difference |
|---|---:|---:|---:|
| Training Elo | 1856.0000 | 1849.5000 | -4.6021 |
| Printed final return | 0.0610 | 0.0540 | -0.0081 |

Each training process sampled its own self-play pool and adjusted the CPU workload to local timing. It only shared the seed with the other trainer. Direct matches above use the same referee, no training updates, and the full saved final policies. This follow-up investigates the difference in the initial 48 Elo pairs. It cannot recover those particular policies or establish strength against other opponent distributions. The original timing and return decisions remain separate.
