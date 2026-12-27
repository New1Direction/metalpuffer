# Can a FourRooms policy learn as well from 500,000 decisions?

These rules were written and committed before any run below.

## Why

The goal is 10,000 separate FourRooms policies, trained and scored in under 60 seconds on a base M4. The faster kernels
take about 11.4 ns per decision. At that speed 750,000 decisions per policy need about 86 seconds and 500,000 need
about 57. The published recipe was tuned for 1,000,000 decisions. With it, 750,000 passed the quality rules, 600,000
failed them narrowly and 500,000 failed clearly ([results](../substrate/RESULTS.md)). Nobody has tuned a recipe for a
shorter run.

## Stage 1: search

- **Length:** 500,000 decisions. The learning rate falls to zero over that length.
- **Shapes:** 16 games x 64 moves (published), 16 x 32, 16 x 16, 8 x 64, 8 x 32 and 32 x 32, all with two learning passes.
  A smaller product means more updates from the same decisions.
- **Settings:** 64 per shape, the same 64 in every shape. The first is the published recipe. The others are drawn at random
  with a fixed seed: learning rate, entropy bonus, clip range, discount, lambda, value weight, gradient limit, both
  Adam betas. The network stays the same.
- **Policies:** 64 per setting, on the search seeds.
- **Ranking:** mean return over each policy's last 100 games, then the share of policies with 95 or more wins.

## Stage 2: finalists

The best four combinations train again with 1,024 policies each on new search seeds, beside the published recipe at
1,000,000 decisions on the same seeds. A finalist **qualifies** if:

1. at least 99.3% of its policies win 95 or more of 100 games. This is stricter than the final rule, because 600,000
   decisions had exactly that share at this size and then failed with 10,000 policies.
2. the lower end of the 95% range for its return against the control is at least 0.98.

The qualifier with the highest mean return goes on. If none qualifies, the answer is no at this length and the report says
so. A second search is allowed on other search seeds, and the report must count it.

## Stage 3: one locked test

10,000 new policies on seeds 3,760,050,001 to 3,760,060,000, against the published recipe at 1,000,000 decisions on the same
seeds, with the four rules of [SHORTER.md](../substrate/SHORTER.md) unchanged. It runs once.

## Limits

- Everything here is one game, tuned on that game. The control was not tuned again, so this can show that the shorter recipe is
  as good as the published one. It cannot show that it is better than other trainers.
- Times are noted but decide nothing. The Mac was in normal use during the search.

## Amendments

**1. December 26, 2026, after stage 2 and before the locked test.** Three finalists qualified. The best was setting 52 in the
16 x 64 shape: 1,021 of 1,024 policies at 95 or more, and a return between 0.997 and 1.002 of the control's. The locked test is on
hold for two reasons, and both make the rules stricter:

- **A few policies never learned.** One policy of that finalist won none of its 100 games. None of the control's 1,024 policies
  won fewer than 95. The stuck policies almost never reached a goal during training, so they had no reward to learn from.
  In the first search, 16 of 8,192 policies in the two 1,024-decision shapes got stuck. With a second Adam beta of 0.997 or
  more it was 1 of 4,864. With an entropy bonus of 0.012 or more it was 0 of 2,176.
- **500,000 decisions leave no margin for time.** At the speed seen here, training alone would take about 58 seconds.

The second search:

- 16 x 64 only, at 400,000 and at 450,000 decisions, 64 settings with 96 policies each, the same settings at both lengths.
- Drawn from a narrower range around the finalists, with the second beta between 0.995 and 0.999 and the entropy bonus between
  0.008 and 0.03. Setting 0 is setting 52 with a second beta of 0.997 and an entropy bonus of 0.015.
- Seeds 3,760,024,577 to 3,760,030,000 are too few, so it uses 3,760,040,001 to 3,760,046,144 for both lengths.

The second set of finalists is the best four settings of each length with 2,048 policies each, on seeds 3,760,031,025 to
3,760,033,072. A finalist qualifies if at least 99.5% of its policies win 95 or more, the lower end of its return ratio is at
least 0.98, and **no policy wins fewer than 50 games**. The shortest length with a qualifier goes to the locked test,
with its qualifier of the highest mean return. The rules of the locked test stay as they are. The report also gives the number
of policies under 50 wins there, whatever it is.

**2. December 26, 2026, after the second finalists and before the locked test.** Six of eight finalists qualified, so the shortest
length with a qualifier is 400,000. The rule above picks the highest mean return there, which is setting 32 (0.8213). The locked
test uses **setting 34** (0.8205) instead. Setting 32 had five policies of 2,048 under 95 wins and a weakest of 54. Setting 34 had one and a weakest
of 93. This choice used search seeds only, and no rule of the locked test changes.

- **Arms:** `control` is the published recipe with 1,000,000 decisions. `shorter` is setting 34 in the 16 x 64 shape with 400,000.
- **Seeds:** 3,760,050,001 to 3,760,060,000 in both arms, 10,000 policies per arm in one process.
- **Rules:** the four of [SHORTER.md](../substrate/SHORTER.md), as coded in `judge` of `confirm.py`.
- **Also reported, whatever they are:** policies under 50 wins in each arm, whether the return is higher or lower than the
  control's, and the time from launch to the last score. The 60-second target is not a rule here. The Mac is in normal
  use, so no time from this run is a publishable speed.
- `locked.py` refuses to start twice.
