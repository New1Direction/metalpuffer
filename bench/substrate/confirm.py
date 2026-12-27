"""The prespecified paired FourRooms decision rule from SHORTER.md."""
import csv
import gzip
import io

GAMES = 100
STRICT_WINS, STRICT_SHARE, RETURN_RATIO, WIN_LOSS = 95, 0.99, 0.98, -2.0
RESAMPLES, CHUNK, BOOTSTRAP_SEED = 20_000, 200, 20_261_225


def intervals(control, shorter):
    """Paired 95% bootstrap ranges over seeds, for the ratio of mean returns and the win difference in points."""
    import numpy as np
    draw = np.random.default_rng(BOOTSTRAP_SEED)
    a, b = (np.array([(p["mean_return"], p["wins"]) for p in arm], float) for arm in (control, shorter))
    ratio, loss = [], []
    for _ in range(RESAMPLES//CHUNK):
        pick = draw.integers(0, len(a), (CHUNK, len(a)))
        x, y = a[pick].mean(1), b[pick].mean(1)
        ratio.append(y[:, 0]/x[:, 0])
        loss.append((y[:, 1]-x[:, 1])*100/GAMES)
    return [[float(v) for v in np.percentile(np.concatenate(s), (2.5, 97.5))] for s in (ratio, loss)]


def strict(arm):
    return sum(p["wins"] >= STRICT_WINS for p in arm)


def judge(control, shorter, confirmed):
    """Reasons the shorter run fails, and the measured ranges. Both arms are sorted by seed."""
    if [p["seed"] for p in control] != [p["seed"] for p in shorter]:
        return ["the two arms used different seeds"], None
    ratio, loss = intervals(control, shorter)
    need = STRICT_SHARE*len(control)
    checks = (
        (strict(control) >= need, "the control itself missed the 99% rule, so the study is invalid"),
        (strict(shorter) >= need, f"only {strict(shorter):,} policies won {STRICT_WINS} games"),
        (ratio[0] >= RETURN_RATIO, f"the return ratio could be as low as {ratio[0]:.4f}"),
        (loss[0] >= WIN_LOSS, f"the win rate could be {-loss[0]:.2f} points lower"),
        (confirmed == len(shorter), f"Farama confirmed {confirmed:,} of {len(shorter):,} policies"))
    return [why for good, why in checks if not good], dict(return_ratio=ratio, win_points=loss)


def write_policies(path, arms):
    """One row per policy. The same data always gives the same bytes."""
    text = io.StringIO()
    writer = csv.DictWriter(text, list(arms[0][0]), lineterminator="\n")
    writer.writeheader()
    for arm in arms:
        writer.writerows(arm)
    path.parent.mkdir(exist_ok=True)
    with path.open("xb") as f:
        f.write(gzip.compress(text.getvalue().encode(), mtime=0))
