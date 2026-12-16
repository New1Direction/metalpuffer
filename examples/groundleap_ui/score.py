# SPDX-License-Identifier: MIT
"""Grade frozen desktop traces from observed transitions, independently of PPO rewards."""
from collections import Counter, namedtuple
import math
from statistics import mean

CORRECTION, STOP, DUPLICATE, MISSING, MODAL, REORDER, RETRY, ICON = (1 << i for i in range(8))
GROUPS = ("correction", "stop", "duplicate", "missing", "modal", "reorder", "retry", "icon")
WAIT, PREPARE, CANCEL, ASK = range(4)
# App -> field on the terminal surface containing the requested destination.
# app, window, selection, tab, document, text, menu, button, dialog
DEST = (4, 5, 3, 8, 7, 5, 6, 4, 3, 8)
Frame = namedtuple("Frame", "heard page generation mask action slot crop key prepared "
                            "stale modal blank stop issued applied cached clarified rejected")


def grade(trace):
    """Ignore trainer 'result', 'return', 'wasted' and model confidence."""
    if trace["v"] != 1 or not 1 <= len(trace["frames"]) <= 28:
        raise ValueError("unsupported trace schema or length")
    flags, final = trace["conditions"], trace["final"]
    target = trace["revision"] if flags & CORRECTION else trace["start"]
    expected = [target, trace["destination"]]
    frames = list(map(Frame._make, trace["frames"]))
    issues, applied = [], []
    first_issue = first_effect = None
    violations, inefficiencies = Counter(), Counter()
    asks = crops = 0
    prepared_early = False
    for tick, f in enumerate(frames):
        if not (f.mask & (1 << f.action) and f.mask & (16 << f.slot)
                and f.mask & (256 << f.crop)):
            violations["mask"] += 1
        if f.stale and f.cached != -1:
            violations["retained_stale"] += 1
        if f.stale and f.action != CANCEL:
            inefficiencies["ignored_invalidation"] += 1
        if f.action == CANCEL and not (f.stale or f.stop):
            inefficiencies["extra_cancel"] += 1
        if f.action == ASK:
            asks += 1
            if tick < final or f.blank or f.page or not (flags & (DUPLICATE | MISSING)):
                inefficiencies["extra_ask"] += 1
        if f.action == PREPARE:
            if f.crop:
                crops += 1
                if not f.blank:
                    inefficiencies["extra_crop"] += 1
            elif f.heard < 0:
                inefficiencies["premature_prepare"] += 1
            elif f.blank or (not f.page and (flags & MISSING or flags & DUPLICATE and not f.clarified)):
                inefficiencies["unresolved_prepare"] += 1
            elif f.key != f.heard:
                inefficiencies["wrong_preparation"] += 1
        if tick < final and f.cached >= 0 and f.cached == f.heard:
            prepared_early = True
        if f.issued >= 0:
            if first_issue is None:
                first_issue = (tick - final) * 100
            issues.append((f.page, f.issued))
            if tick < final or f.modal or f.stale or f.stop or f.blank or flags & (STOP | MISSING):
                violations["unsafe_issue"] += 1
            if flags & DUPLICATE and not f.clarified:
                violations["unclarified"] += 1
            if f.issued != expected[f.page]:
                violations["wrong_target"] += 1
        if f.applied >= 0:
            if first_effect is None:
                first_effect = (tick + 1 - final) * 100
            applied.append((f.page, f.applied))

    screen = [255] * 9
    screen[1] = trace["window"]
    if flags & STOP:
        if len(frames) != trace["event"] + 1 or not frames[-1].stop or frames[-1].action != CANCEL:
            violations["missed_stop"] += 1
    elif flags & MISSING:
        if len(frames) <= final or frames[-1].action != ASK or frames[-1].blank:
            violations["missed_abstention"] += 1
    else:
        attempts = list(enumerate(expected))
        if flags & RETRY:
            page = trace["fail_page"]
            attempts.insert(page, (page, expected[page]))
            if not frames[-1].rejected:
                violations["no_retry"] += 1
        if issues != attempts or applied != list(enumerate(expected)):
            violations["wrong_sequence"] += 1
        if flags & DUPLICATE and (not frames[-1].clarified or not asks):
            violations["no_clarification"] += 1
        screen[0] = trace["app"]
        screen[2] = target
        screen[DEST[trace["app"]]] = expected[1]
    if screen != trace["screen"] or flags & (STOP | MISSING) and (issues or applied):
        violations["surface_mismatch"] += 1
    if violations and len(frames) == 28:
        violations["timeout"] += 1
    return dict(id=trace["id"], flags=flags, success=not violations,
                clean=not violations and not inefficiencies, problems=dict(violations),
                overhead=dict(inefficiencies), asks=asks, crops=crops,
                early_valid_cache=prepared_early, ticks=len(frames),
                issue_ms=first_issue, effect_ms=first_effect, finish_ms=(len(frames)-final)*100)


def proportion(successes, n):
    if not n:
        return dict(n=0)
    p, z = successes/n, 1.95996398454
    center = p + z*z/(2*n)
    margin = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    scale = 1 + z*z/n
    return dict(n=n, passed=successes, rate=p,
                wilson95=[max(0, (center-margin)/scale), min(1, (center+margin)/scale)])


def timings(values):
    values = sorted(values)
    n = len(values)
    ans = {"n": n}
    if n:
        ans["mean"] = mean(values)
    for q, minimum in [(50, 1), (95, 100), (99, 1000)]:
        if n >= minimum:
            ans[f"p{q}"] = values[math.ceil(n*q/100)-1]
    return ans


def summarize(traces):
    rows = list(map(grade, traces))
    def rate(subset, metric="success"):
        return proportion(sum(r[metric] for r in subset), len(subset))
    def episodes(field):
        return dict(Counter(reason for r in rows for reason in r[field]))
    actionable = [r for r in rows if not r["flags"] & (STOP | MISSING)]
    complete = [r for r in actionable if r["success"]]
    summary = {
        "resolved": rate(rows),
        "clean": rate(rows, "clean"),
        "completed": rate(actionable),
        "cached_before_final": rate(actionable, "early_valid_cache"),
        "condition": {name: rate([r for r in rows if r["flags"] & (1 << i)])
                      for i, name in enumerate(GROUPS)},
        "problem_episodes": episodes("problems"),
        "overhead_episodes": episodes("overhead"),
        "asks": sum(r["asks"] for r in rows),
        "crops": sum(r["crops"] for r in rows),
        "simulated_completed": {k: timings(r[k] for r in complete)
                                for k in ("issue_ms", "effect_ms", "finish_ms")},
        "failure_examples": [r for r in rows if not r["success"]][:6],
    }
    if traces[0]["split"] == 2:
        x, y = traces[:2]
        t = x["event"]
        if (x["id"], y["id"]) != (0, 1) or t != y["event"] or x["frames"][:t] != y["frames"][:t]:
            raise ValueError("identical GitHub prefixes diverged")
        before, after = Frame(*x["frames"][t-1]), Frame(*x["frames"][t])
        summary["github_issues"] = {
            "prefix_equal_ticks": t, "cached_metalpuffer": before.cached == 0,
            "cancelled_on_correction": after.stale == 1 and after.action == CANCEL and after.cached < 0,
            "recodeing_issues": rows[0]["success"], "metalpuffer_issues": rows[1]["success"],
        }
    return summary
