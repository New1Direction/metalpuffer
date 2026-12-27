# Do 600,000 decisions train a FourRooms policy as well as 1,000,000?

These rules were written and committed before any run below.

## Why

Training 10,000 policies takes about 316 seconds. Shorter training is the cheapest way to cut that. An exploratory run
on 25 December 2026 (1,024 policies, seeds 3,710,000,001 to 3,710,001,024, run once) gave:

| Decisions | Games won | Policies with 95+ of 100 | Return against 1,000,000 (95% range) | Same rules as below |
|---:|---:|---:|---:|---|
| 1,000,000 | 99.94% | 1,024 | 1 | control |
| 750,000 | 99.86% | 1,017 | 0.991 (0.989 to 0.992) | pass |
| 600,000 | 99.77% | 1,017 | 0.983 (0.982 to 0.985) | pass, narrowly |
| 500,000 | 99.57% | 1,001 | 0.976 (0.974 to 0.978) | **fail** |

## The test

- **Arms:** `control` is the published FourRooms recipe with 1,000,000 decisions. `shorter` is the same recipe with
  600,000. Nothing else differs. The learning rate falls to zero over each arm's own length.
- **Policies:** 10,000 per arm in one process, seeds 3,720,000,001 to 3,720,010,000 in both arms.
- **Score:** the last 100 games of each policy. Both arms play the same games for the same seed.
- **Independent check:** the official Farama MiniGrid replays every final game of the shorter arm.

600,000 **passes** only if all of these hold:

1. At least 9,900 of its 10,000 policies win 95 or more of their 100 games.
2. Its mean return is at least 98% of the control's. The lower end of the paired 95% bootstrap range decides.
3. Its win rate is at most 2 points below the control's. The lower end of the paired 95% range decides.
4. Farama confirms all 10,000 policies.

The study is invalid, and counts as a fail, if the control has fewer than 9,900 such policies.

## What happens next

- **Pass:** 600,000 becomes the length used for the 60-second work.
- **Fail:** 600,000 is dropped. 750,000 gets its own test on new seeds with these same rules.
- A crash is a fail. The study is never repeated on these seeds.
- Rules 2 and 3 allow a small loss. If the shorter policies are measurably worse, the report says so even on a pass.
- Times are reported beside the result but never decide it.

`confirm.py` holds these rules as code. The ledger holds its hash, this file's and the trainer's from before the run.
