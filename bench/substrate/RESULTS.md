# Earlier FourRooms controls

These are archived comparisons on a previous build. The 600,000-decision arm missed the policy count despite passing on a smaller exploratory sample. The 750,000-decision arm met the thresholds with a lower win rate than its matched control.

## How short can training be? (25 December 2026)

10,000 FourRooms policies per column, trained in one process. Each shorter arm is compared with a control on the same
seeds. Rules: [SHORTER.md](SHORTER.md) and [SHORTER_750K.md](SHORTER_750K.md), committed before the runs.

| | 600,000 | its control | 750,000 | its control | Rule |
|---|---:|---:|---:|---:|---|
| Policies with 95+ wins of 100 | **9,871** | 9,993 | 9,960 | 9,997 | at least 9,900 |
| Return against the control, 95% range | 0.983 to 0.984 | | 0.991 to 0.992 | | lower end at least 0.98 |
| Win rate against the control, points | -0.22 to -0.17 | | -0.08 to -0.05 | | lower end at least -2 |
| Confirmed by Farama | 10,000 | not run | 10,000 | not run | all of the shorter arm |
| Games won | 99.74% | 99.93% | 99.87% | 99.93% | |
| Weakest policy, wins | 74 | 74 | 86 | 92 | |
| Launch to last score, seconds | 187 | 315 | 232 | 312 | not a rule |
| **Verdict** | **fail** | | **pass** | | |

Per-policy scores: [600,000](results/600k-against-1m.csv.gz), [750,000](results/750k-against-1m.csv.gz).
