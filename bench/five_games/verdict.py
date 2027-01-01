"""Plan B in bench/NEXT.md. Each score is one policy's independent evaluation.

Use None for a failed seed. Keep its slot in the block of ten. Never replace a
failed calibration score or estimate a baseline median from fewer than ten runs.
"""
import math
from fractions import Fraction
from statistics import median

GAMES = ("pong", "space_invaders", "drone", "enduro", "asteroids")
SEEDS = 10


def _check_score(value):
    if value is None:
        return
    try:
        if type(value) in (int, float) and math.isfinite(value):
            return
    except OverflowError:
        pass
    raise ValueError("expected a finite score or None for a failed seed")


def _check_block(scores):
    if not isinstance(scores, list) or len(scores) != SEEDS:
        raise ValueError(f"expected exactly {SEEDS} seed scores, including failures")
    for score in scores:
        _check_score(score)


def calibrate(untrained, stock):
    """Freeze a raw score at 90% of the distance between the two medians."""
    _check_block(untrained)
    _check_block(stock)
    # Round only once. For example, -8 + 0.9 * (4 - -8) rounds above 2.8
    # and would reject a policy that reached the target exactly.
    low = median(map(Fraction, untrained)) if None not in untrained else None
    high = median(map(Fraction, stock)) if None not in stock else None
    target = reason = above = None
    if low is None or high is None:
        reason = "a calibration seed failed"
    else:
        ceiling = max(untrained)
        above = sum(score > ceiling for score in stock)
        if above < 9:
            reason = "fewer than 9 stock runs scored above every untrained policy"
        else:
            target = float((low + 9 * high) / 10)
    return dict(target=target, reason=reason,
                untrained_median=float(low) if low is not None else None,
                stock_median=float(high) if high is not None else None,
                stock_above_untrained=above, untrained_failures=untrained.count(None),
                stock_failures=stock.count(None))


def judge(target, scores):
    """Count successes out of ten. Median and worst describe finished runs only.

    Without a valid target there is no verdict. The game counts as not learned.
    """
    _check_score(target)
    _check_block(scores)
    finished = [score for score in scores if score is not None]
    passed = sum(score >= target for score in finished) if target is not None else 0
    return dict(target=target, learned=passed >= 9, passed=passed, runs=len(scores),
                failures=scores.count(None),
                median=float(median(map(Fraction, finished))) if finished else None,
                worst=min(finished, default=None))


def general(results):
    """Count only the main recipe's five game verdicts."""
    if not isinstance(results, dict) or set(results) != set(GAMES):
        raise ValueError("expected exactly the five planned games")
    for result in results.values():
        if not isinstance(result, dict) or type(result.get("learned")) is not bool:
            raise ValueError("expected a boolean learned verdict for each game")
    return sum(result["learned"] for result in results.values()) >= 4
