"""Turn launch records into the numbers we publish. A failed launch stays in the count."""
from __future__ import annotations

from statistics import mean, median


def spread(values, higher_is_better):
    """Median and worst value, or None when nothing finished."""
    if not values:
        return None
    return dict(median=median(values), worst=min(values) if higher_is_better else max(values))


def finished(rows):
    if not rows:
        raise ValueError("no launches to summarize")
    seeds = [r["seed"] for r in rows]
    if len(set(seeds)) != len(seeds):
        raise ValueError("a seed appears twice")
    return [r for r in rows if r["ok"]]


def breakout(rows, target):
    done = finished(rows)
    scores = [r["score"] for r in done]
    reached = sum(s >= target for s in scores)
    return dict(
        runs=len(rows),
        finished=len(done),
        target=target,
        reached_target=reached,
        passed=reached * 10 >= len(rows) * 9,
        score=dict(mean=mean(scores), lowest=min(scores)) if scores else None,
        launch_to_exit_s=spread([r["launch_to_exit_s"] for r in done], False),
        launch_to_score_s=spread([r["launch_to_score_s"] for r in done], False),
        truncated_games=sum(r["truncated"] for r in done),
    )


def fourrooms(rows, target, policy_target):
    done = finished(rows)
    wins = [w for r in done for w in r["wins"]]
    return dict(
        runs=len(rows),
        finished=len(done),
        target=target,
        passed=len(done) == len(rows) and all(r["success"] >= target for r in done),
        policies=len(wins),
        policy_target=policy_target,
        policies_at_target=sum(w >= policy_target for w in wins),
        lowest_policy=min(wins) if wins else None,
        success=dict(mean=mean(r["success"] for r in done), lowest=min(r["success"] for r in done))
        if done else None,
        untrained=mean(r["untrained"] for r in done) if done else None,
        decisions_per_s=spread([r["sps"] for r in done], True),
        train_s=spread([r["train_s"] for r in done], False),
        launch_to_exit_s=spread([r["launch_to_exit_s"] for r in done], False),
    )


def problems(result):
    """Reasons a block does not count as reproduced. Times are reported, never judged."""
    found = []
    if not result["passed"]:
        found.append("too many launches failed or missed the target")
    if "first_launch" in result and not result["first_launch"]["ok"]:
        found.append("the first launch failed")
    if "original_scorer" in result:
        checked = result["original_scorer"]
        if not checked["policies"] or checked["identical"] != checked["policies"]:
            found.append("the original scorer did not confirm the games")
    return found


def slower(old, new, higher_is_better):
    """The worse of two measurements, which is the one we publish."""
    return min(old, new) if higher_is_better else max(old, new)
