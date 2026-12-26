"""Complete the 70-row published schedule. Keep the two historical arms paired.

The selected 30 already have independent CPU replays in cpu-study. The other
40 exports pass through the very same binaries. No elapsed time from a replay
is used here. Descriptive clocks always come from the historical raw ticks.
"""

from __future__ import annotations

import csv
from io import StringIO
from pathlib import Path
from statistics import fmean, median

from .archive import PREFIX, STUDY, unpack_one
from .archive_metrics import collect
from .common import PIN, REPO, digest, git, read, require, seal, sha
from .legacy_replay import check_one, run_slots
from .monitor import problems
from .report import export_table
from .statistics import paired_bootstrap, summary
from .workspace import source_check, verify_manifest


def timetable():
    data = git(REPO, "show", f"{PIN}:{PREFIX}heldout.csv", binary=True)
    table = list(csv.DictReader(StringIO(data.decode())))
    require(len(table) == 70 and len(set(r["id"] for r in table)) == 70, "published coverage")
    pairs = table[:60]
    require(
        [int(r["sequence"]) for r in pairs] == list(range(1, 61))
        and sum(r["arm"] == "prior" for r in pairs[::2]) == 15
        and {int(x["seed"]) for x in pairs} == set(range(263201, 263231)),
        "published arm order",
    )
    for a, b in zip(pairs[::2], pairs[1::2], strict=True):
        require(
            a["phase"] == b["phase"] == "axis_pairs"
            and a["seed"] == b["seed"]
            and {a["arm"], b["arm"]} == {"prior", "p3v2"},
            "different historical pair",
        )
    require(
        all(x["phase"] == "axis_consecutive" and x["arm"] == "p3v2" for x in table[60:])
        and [int(r["sequence"]) for r in table[60:]] == list(range(1, 11))
        and [int(x["seed"]) for x in table[60:]] == list(range(263301, 263311)),
        "published consecutive block",
    )
    return digest(data), table


def records(study, folder, *, create=False):
    ref = read(study / "build/reference.json")
    verify_manifest(ref, full=True)
    require(ref["revision"] == PIN, "wrong historical reference")
    packed = study / "packed"
    source = study / "published"
    _, published, verified = collect(source, study / "replays")
    existing = {r["seed"]: r for r in published}
    replays = {r["seed"]: r for r in verified}
    checksum, table = timetable()
    selected = []
    pending = []
    for slot, x in enumerate(table):
        seed = int(x["seed"])
        first = x["phase"] == "axis_pairs" and x["arm"] == "p3v2"
        target = source / str(seed) if first else folder / "inputs" / f"{len(pending):03d}"
        item = unpack_one(source, x, target=target, create=create and not first)
        item.update(
            slot=slot,
            phase=x["phase"],
            original_arm=x["arm"],
            eval_seed=seed + 7000000,
            sequence=int(x["sequence"]),
            rollouts=item["steps"] // 16384,
        )
        if first:
            proof = replays[seed]
            require(
                all(
                    existing[seed][k] == item[k]
                    for k in ("archive", "games", "policy", "wall_ms", "score", "steps")
                )
                and proof["probe_sha256"] == sha(packed / "check")
                and proof["scorer_sha256"] == sha(packed / "release")
                and proof["games"] == item["games"]
                and proof["policy"] == item["policy"],
                "existing selected policy replay drift",
            )
            selected.append(item | dict(receipt=proof["verdict_sha256"], identical=True))
        else:
            pending.append(item | dict(position=len(pending)))
    require(len(selected) == 30 and len(pending) == 40, "unexpected number of control policies")
    plan = dict(
        kind="Published controls and consecutive policies",
        eligible=False,
        table=checksum,
        source=STUDY,
        reference=PIN,
        digest=ref["digest"],
        probe=sha(packed / "check"),
        scorer=sha(packed / "release"),
        matched=selected,
        rows=pending,
    )
    if create:
        seal(folder / "plan.json", plan | dict(engine=source_check()))
    prior = read(folder / "plan.json")
    require(prior == plan | dict(engine=prior["engine"]), "published launch schedule changed")
    return ref, packed, prior


def compare(rows):
    require(
        [r["slot"] for r in rows] == list(range(70)) and all(r["identical"] is True for r in rows),
        "missing published CPU check",
    )
    long = [x for x in rows[:60] if x["original_arm"] == "prior"]
    short = [x for x in rows[:60] if x["original_arm"] == "p3v2"]
    later = rows[60:]
    require(
        len(long) == len(short) == 30
        and len(later) == 10
        and len({r["policy"] for r in rows}) == 70
        and all(
            a["seed"] == b["seed"] and a["rollouts"] == 213 and b["rollouts"] == 172
            for a, b in zip(long, short)
        )
        and all(r["rollouts"] == 172 for r in later),
        "published pair identity or budget drift",
    )

    def summarize(block):
        return dict(
            launches=len(block),
            score=summary([r["score"] for r in block]),
            successes=sum(r["score"] >= 700 for r in block),
            truncated=sum(r["truncated"] for r in block),
            subsecond=sum(r["wall_ms"] < 1000 for r in block),
            medians={
                name: median(r[name] for r in block)
                for name in ("exit_ms", "wall_ms", "eval_ms", "engine_ms", "decisions", "steps", "sps")
            },
        )

    controls, candidates, consecutive = map(summarize, (long, short, later))
    bounds = paired_bootstrap(long, short, draws=20000)
    changes = {
        name: summary([a[name] - b[name] for a, b in zip(long, short)])
        for name in ("wall_ms", "exit_ms", "engine_ms", "eval_ms", "decisions")
    }
    signed = [b["score"] - a["score"] for a, b in zip(long, short)]
    require(bounds["mean_delta_points"] == fmean(signed), "paired raw scores differ")
    return dict(
        kind="Historical full release table with independent CPU replay",
        eligible=False,
        source=STUDY,
        reference=PIN,
        training_launches=0,
        timed_launches=0,
        groups=dict(paired_213=controls, paired_172=candidates, consecutive_172=consecutive),
        bootstrap=bounds,
        paired_reduction=changes,
        score_changes=summary(signed),
        score_below_control=sum(s < 0 for s in signed),
        score_above_control=sum(s > 0 for s in signed),
        strict_quality_supported=bool(
            candidates["successes"] == 30
            and bounds["lower95_delta_points"] >= 0
            and candidates["score"]["p10"] >= controls["score"]["p10"]
        ),
        fully_verified_exports=len(rows),
        episodes=len(rows) * 1024,
        live_decisions=sum(r["decisions"] for r in rows),
        logged_rollouts=sum(r["rollouts"] for r in rows),
        optimizer_updates=sum(r["rollouts"] for r in rows) * 4,
    )


def verify_all(study, folder):
    study, folder = [Path(d).expanduser().resolve() for d in (study, folder)]
    ref, packed, plan = records(study, folder)
    complete = list(plan["matched"])
    for row in plan["rows"]:
        key = f"{row['position']:03d}"
        receipt = read(folder / "receipts" / (key + ".json"))
        require(
            receipt["state"] == "verified"
            and receipt["identity"] == row["policy"]
            and not problems(receipt["before"], timing=False),
            "unverified supplemental CPU result",
        )
        result = check_one(row, folder, Path(ref["root"]), packed)
        require(receipt["hash"] == result["receipt"], "published receipt drift")
        result.pop("position")
        complete.append(result)
    complete.sort(key=lambda x: x["slot"])
    return compare(complete), complete


def replay_all(study, folder, *, resume=False, prepare=False, timeout=7200):
    study, folder = [Path(d).expanduser().resolve() for d in (study, folder)]
    require(
        timeout > 0 and not git(REPO, "status", "--porcelain", "--", "tools/metalswarm"),
        "use a committed engine",
    )
    if not resume:
        folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    ref, packed, plan = records(study, folder, create=not resume)
    if prepare:
        return dict(
            eligible=False,
            existing=len(plan["matched"]),
            pending=len(plan["rows"]),
            order=sha(folder / "plan.json"),
        )
    run_slots(ref, packed, plan, folder, timeout)
    result, rows = verify_all(study, folder)
    export_table(folder / "published-all.csv", rows)
    seal(folder / "analysis.json", result)
    return result
