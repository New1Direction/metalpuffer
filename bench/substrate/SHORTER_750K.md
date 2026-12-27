# Do 750,000 decisions train a FourRooms policy as well as 1,000,000?

These rules were written and committed before any run below. They are the ones in [SHORTER.md](SHORTER.md), which
promised this test if 600,000 failed. It did: 9,871 of its 10,000 policies won 95 or more games, and the rule needs
9,900.

- **Arms:** `control` with 1,000,000 decisions and `shorter` with 750,000. Same recipe, same scoring, same games.
- **Policies:** 10,000 per arm, new seeds 3,740,000,001 to 3,740,010,000 in both arms.
- **Rules:** all four rules of SHORTER.md, unchanged, including the 9,900 for the control.

## What happens next

- **Pass:** 750,000 becomes the length used for the speed work.
- **Fail:** 1,000,000 stays. No length between 750,000 and 1,000,000 is tried with this recipe.
- A crash is a fail. The study is never repeated on these seeds.

750,000 decisions need each decision to be about 4.3 times cheaper to reach 60 seconds, so a pass saves time but does
not make 60 seconds likely.
