"""Recheck a prior local CPU study from the untracked archive of actual model exports.

Compares every original launch to committed metadata before replay. Runs the original
queue and packed path, each followed by a separate split/unsplit and lockstep audit.
No launch here is a new training seed, a holdout or a speed measurement.
"""

from __future__ import annotations

import gzip
import re
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median
from zipfile import ZipFile

from .bench import archive_replay, lockstep_rows, original_command
from .common import (
    EXACT,
    PIN,
    REPO,
    Blocked,
    Invalid,
    atomic,
    digest,
    git,
    read,
    require,
    seal,
    sha,
    strict_loads,
)
from .monitor import problems, sample
from .recipes import BASE, PACKED
from .report import export_table
from .validate import (
    OFFSET,
    N,
    audit_games,
    episode_bytes,
    episodes,
    metrics,
    policy,
    reconcile,
    seed_check,
)
from .workspace import source_check, verify_manifest

DEFAULT_SOURCE = Path.home() / "metalpuffer/bench/verification/work/20261221.zip"
LOCAL_SHA = "1aaacf8588179282bc1637f526461b5cc26aeb876628d506ab80304c407afa57"
EXTRA = {"buildbits8.log", "jobs", "probeqos.log", "qos_probe.c", "trial13.log", "vprofbuild.log"}
WEAK = [1, 8, 40, 100, 140]
SOURCE = "bench/verification/evidence/"


def prior_files():
    manifest = strict_loads(git(REPO, "show", f"{EXACT}:{SOURCE}manifest.json", binary=True))
    data = git(REPO, "show", f"{EXACT}:{SOURCE}measurements.json.gz", binary=True)
    require(
        digest(data) == manifest["files"]["measurements.json.gz"] and manifest["selected"] == 11,
        "incorrect historical measurements",
    )
    return strict_loads(gzip.decompress(data))


def reconcile_local(z, records):
    names = z.namelist()
    require(
        len(names) == len(set(names)) == 4002 and set(names) == set(records) - EXTRA,
        "local archive does not cover committed decisions",
    )
    require(all(0 <= f.file_size <= 128000 for f in z.infolist()), "unexpected archive entry size")
    count = 0
    for name in names:
        data = z.read(name)
        committed = records[name]
        if name.endswith((".mpw", ".gz")):
            value = digest(data)
        elif name.endswith(".json"):
            value = strict_loads(data)
        elif name.endswith(".jsonl"):
            rows = [strict_loads(x) for x in data.splitlines()]
            metrics(rows, rollouts=committed["rollouts"])
            count += len(rows)
            value = dict(sha256=digest(data), valid=True, last=rows[-1], rollouts=len(rows))
        else:
            value = data.decode()
        require(committed == value, "archived content drift " + name)
    return count


def history(row, folder, records, seed, rollouts, expected, episode_name):
    """Reconcile original clocks only for full launches, never invent times for partial schedules."""
    cmd = records[folder + "/command.json"]
    train = records[folder + "/train.jsonl"]
    require(
        train["rollouts"] == rollouts and "NaNs=NO" in records[folder + "/process.log"],
        "invalid log or rollout budget",
    )
    if rollouts == 172:
        require(cmd == expected, "different archived command " + folder)
        outcome = records[folder + "/result.json"]
        seed_check(cmd, outcome, seed)
        first, exit_ns, verified = outcome["ticks"]
        require(
            all(type(v) is int for v in (first, exit_ns, verified))
            and 0 < first < exit_ns < verified
            and (exit_ns - first) / 1e9 == outcome["launch_to_exit_s"]
            and (verified - first) / 1e9 == outcome["launch_to_score_s"]
            and 0 < outcome["cpu_seconds"] <= (verified - exit_ns) / 1e9
            and outcome["mpw_sha256"] == row["policy"]
            and outcome["episode_sha256"] == records[episode_name]
            and (outcome["hidden"], outcome["layers"]) == (32, 1)
            and (outcome["engine_s"], outcome["steps"], outcome["sps"])
            == tuple(train["last"][k] for k in ("elapsed_s", "steps", "sps")),
            "historical clocks or policy changed " + folder,
        )
        return outcome
    require(
        rollouts in WEAK
        and records[folder + "/weak.json"]
        == dict(seed=seed, rollouts=rollouts, returncode=0, success=True),
        "weak control metadata",
    )
    args = expected["argv"].copy()
    args[args.index("--total-steps") + 1] = str(rollouts * 512 * 32)
    env = {key: str(expected[key]) for key in ("MP_NO_PSO_CACHE", "MP_ROLLOUT_PATH", "MP_CPU_SHARE")}
    require(cmd == dict(argv=args, env=env, weak_rollouts=rollouts), "weak control command")
    outcome = records[f"baseline/oracle/{seed}.csv.json"]
    require(
        outcome["seed"] == seed + OFFSET and outcome["sha256"] == records[episode_name],
        "weak control oracle",
    )
    return outcome


def inputs(folder, ref, *, create=False):
    archive = folder / "source.zip"
    require(sha(archive) == LOCAL_SHA, "different policy archive")
    records = prior_files()
    items = []
    with ZipFile(archive) as z:
        count = reconcile_local(z, records)
        names = [n.removesuffix("/net.mpw") for n in z.namelist() if n.endswith("/net.mpw")]
        require(len(names) == 330, "missing archived exports")
        # Confirmation, controls and development. The order is independent of the scores.
        names.sort(
            key=lambda s: (0 if s.startswith("confirm/") else 1 if s.startswith("baseline/") else 2, s)
        )
        for position, name in enumerate(names):
            match = re.fullmatch(r"(confirm|baseline|t[0-9]+/pairs)/([0-9]+)(-[ab])?", name)
            require(match, "unrecognized export label")
            group, code, arm = match.groups()
            seed = int(code)
            controls = group == "baseline"
            paired = group.endswith("/pairs")
            require(bool(arm) == paired, "missing arm identity")
            r = 172 if not controls or seed <= 265010 else WEAK[(seed - 265011) // 6]
            key = f"{position:03d}"
            path = folder / "inputs" / key
            note = dict(
                position=position,
                archive_member=name,
                seed=seed,
                eval_seed=seed + OFFSET,
                rollouts=r,
                phase="development" if paired else "short" if r != 172 else group,
                original_arm=arm[1:] if arm else "",
                policy=records[name + "/net.mpw"],
            )
            episode_name = name + "/episodes.csv.gz" if r == 172 else f"baseline/oracle/{seed}.csv.gz"
            expected = original_command(ref, Path("$REPO"), seed, Path("$WORK") / name, BASE)
            old = history(note, name, records, seed, r, expected, episode_name)
            if create:
                path.mkdir(parents=True, exist_ok=False)
                seal(path / "net.mpw", z.read(name + "/net.mpw"))
                seal(path / "episodes.csv.gz", z.read(episode_name))
            require(
                policy(path / "net.mpw") == note["policy"]
                and sha(path / "episodes.csv.gz") == records[episode_name],
                "archive input drift",
            )
            game = episodes(path / "episodes.csv.gz")
            reconcile(game, old)
            if group == "confirm":
                for secondary in ("checked", "crosscheck/queue", "crosscheck/original"):
                    require(
                        records[name + "/" + secondary + ".csv.gz"] == records[episode_name],
                        "archived confirmation mismatch",
                    )
            items.append(
                note | {k: game[k] for k in ("games", "score", "frames", "decisions", "truncated")}
            )
    verify_cohort(items)
    return items, count


def verify_cohort(items):
    require([row["position"] for row in items] == list(range(330)), "historical index")
    require(
        Counter(r["phase"] for r in items) == dict(confirm=30, baseline=10, development=260, short=30),
        "historical coverage",
    )
    require(
        {r["seed"] for r in items if r["phase"] == "confirm"} == set(range(266001, 266031))
        and {r["seed"] for r in items if r["phase"] in ("baseline", "short")} == set(range(265001, 265041)),
        "control seed coverage",
    )
    groups = defaultdict(list)
    for row in items:
        groups[row["seed"]].append(row)
    require(len(groups) == len(set(x["policy"] for x in items)) == 200, "missing distinct policies")
    for values in groups.values():
        if values[0]["phase"] == "development":
            require(
                [v["original_arm"] for v in values] == ["a", "b"]
                and all(values[0][k] == values[1][k] for k in ("policy", "games", "decisions", "score")),
                "original paired launches used unequal policies",
            )
        else:
            require(len(values) == 1, "duplicate confirmation or control")
    return groups


def check_one(item, folder, ref, packed, *, area="replays", variant=None):
    key = f"{item['position']:03d}"
    src = folder / "inputs" / key
    out = folder / area / key
    verdict = read(out / "verdict.json")
    require(
        verdict["kind"] == "archived scorer check"
        and verdict["timed"] is False
        and verdict["seed"] == item["seed"]
        and verdict["policy"] == item["policy"] == policy(src / "net.mpw")
        and verdict["scorer_sha256"] == sha(packed / "release"),
        "wrong archived verdict",
    )
    for arm, recipe in (("queue", BASE), ("packed", PACKED if variant is None else variant)):
        file = out / (arm + ".csv.gz")
        spec = read(out / (arm + ".json"))
        log = read(out / (arm + "-result.json"))
        require(
            spec
            == dict(
                reference=str(ref),
                trainer=str(ref),
                config=recipe,
                seed=item["seed"],
                folder=str(file),
                archived_policy=str(src / "net.mpw"),
                scorer_path=str(packed / "release"),
            ),
            "wrong archived replay command",
        )
        actual = audit_games(file, src / "episodes.csv.gz")
        reconcile(actual, log)
        require(
            log["seed"] == item["eval_seed"]
            and log["episode_sha256"] == sha(file)
            and actual["games"] == item["games"]
            and verdict["runs"][arm] == dict(identical=True, **actual),
            "replay mismatch",
        )
    auditor = out / "audit"
    audit = read(auditor / "audit.json")
    original = read(auditor / "reference.json")
    checked = audit_games(auditor / "reference.csv.gz", src / "episodes.csv.gz")
    reconcile(checked, original)
    probe = audit["lockstep"]
    require(
        audit == verdict["audit"]
        and audit["audit"] is True
        and audit["probe"] is True
        and audit["ordered_games"] == item["games"]
        and original["seed"] == item["eval_seed"]
        and audit["reference_sha256"] == original["episode_sha256"] == sha(auditor / "reference.csv.gz")
        and original["original_identical"] is True
        and audit["decisions_checked"] == item["decisions"]
        and probe["lanes"] == N
        and probe["identical"] is True
        and probe["probe_sha256"] == sha(packed / "check")
        and probe["file_sha256"] == sha(auditor / "lockstep.bin")
        and lockstep_rows(auditor / "lockstep.bin") == episode_bytes(src / "episodes.csv.gz"),
        "unverified frozen judge or live state probe",
    )
    return item | dict(identical=True, receipt=sha(out / "verdict.json"))


def aggregation(rows, count):
    groups = verify_cohort(rows)
    distinct = [group[0] for group in groups.values()]
    require(all(x["identical"] for x in rows), "invalid policy replay")

    def summarize(sample):
        return dict(
            policies=len(sample),
            mean_score=fmean(x["score"] for x in sample),
            minimum=min(x["score"] for x in sample),
            successes=sum(x["score"] >= 700 for x in sample),
            median_decisions=median(x["decisions"] for x in sample),
            truncations=sum(x["truncated"] for x in sample),
        )

    confirmation = [x for x in distinct if x["phase"] == "confirm"]
    short = [
        summarize([x for x in distinct if x["rollouts"] == budget]) | dict(rollouts=budget)
        for budget in WEAK
    ]
    return dict(
        kind="Additional archived policy replay only",
        eligible=False,
        training_launches=0,
        source_zip=LOCAL_SHA,
        historical_revision=EXACT,
        reference=PIN,
        logged_updates=count,
        verified_exports=len(rows),
        policies=len(distinct),
        repeated_pairs=len(rows) - len(distinct),
        games=len(rows) * N,
        decisions=sum(r["decisions"] for r in rows),
        unique_games=len(distinct) * N,
        unique_decisions=sum(x["decisions"] for x in distinct),
        distinct_policy_summary=summarize(distinct),
        confirmation=summarize(confirmation),
        confirmation_below_700=[
            dict(seed=x["seed"], score=x["score"], decisions=x["decisions"])
            for x in confirmation
            if x["score"] < 700
        ],
        short_budgets=short,
        full_budget=summarize([x for x in distinct if x["rollouts"] == 172]),
    )


def load_study(study, folder, *, source=None):
    study, folder = Path(study).expanduser().resolve(), Path(folder).expanduser().resolve()
    ref = read(study / "build/reference.json")
    frozen = verify_manifest(ref, full=True)
    packed = study / "packed"
    if source is not None:
        src = Path(source).expanduser().resolve()
        require(
            src.is_file() and src.stat().st_size == 24152855 and sha(src) == LOCAL_SHA,
            "missing or different local CPU verification archive",
        )
        folder.mkdir(mode=0o700, parents=True, exist_ok=False)
        seal(folder / "source.zip", src.read_bytes())
    rows, count = inputs(folder, frozen, create=source is not None)
    plan = dict(
        kind="untimed prior policy replay",
        eligible=False,
        archive=LOCAL_SHA,
        historical_revision=EXACT,
        reference=PIN,
        reference_digest=ref["digest"],
        scorer=sha(packed / "release"),
        probe=sha(packed / "check"),
        logged_updates=count,
        rows=rows,
    )
    if source is not None:
        seal(folder / "plan.json", plan | dict(engine=source_check()))
    saved = read(folder / "plan.json")
    require(
        saved == plan | dict(engine=saved["engine"]) and ref["revision"] == PIN,
        "archived replay plan changed",
    )
    return ref, packed, saved


def readiness(folder, deadline):
    from .diagnostic_pause import boundary, pause_aware_wait

    while True:
        boundary(folder)
        obs = sample(folder, 0.5, pressure=False)
        if (
            not problems(obs, timing=False)
            and obs["thermal"] == "nominal"
            and obs.get("available_mb", 0) >= 2300
            and obs["cpu"] is not None
            and obs["cpu"] < 30
            and obs["disk_gb"] >= 6
        ):
            return obs
        if time.monotonic() >= deadline:
            raise Blocked(
                "CPU or memory unavailable for archival recheck, unstarted exports remain pending"
            )
        pause_aware_wait(folder, 10)


def verify_legacy(study, folder):
    folder = Path(folder).expanduser().resolve()
    ref, packed, plan = load_study(study, folder)
    checked = []
    for item in plan["rows"]:
        key = f"{item['position']:03d}"
        marker = read(folder / "receipts" / (key + ".json"))
        require(
            marker["state"] == "verified"
            and marker["identity"] == item["policy"]
            and not problems(marker["before"], timing=False),
            "invalid replay receipt " + key,
        )
        result = check_one(item, folder, Path(ref["root"]), packed)
        require(marker["hash"] == result["receipt"], "changed replay digest")
        checked.append(result)
    return aggregation(checked, plan["logged_updates"]), checked


def replay_exports(study, folder, *, source=DEFAULT_SOURCE, resume=False, prepare=False, timeout=21600):
    """Retain interruptions. Only a slot with no receipt or output can be launched."""
    folder = Path(folder).expanduser().resolve()
    ref, packed, plan = load_study(study, folder, source=None if resume else source)
    require(
        source_check() == plan["engine"]
        and not git(REPO, "status", "--porcelain", "--", "tools/metalswarm"),
        "use the committed replay engine",
    )
    if prepare:
        return dict(
            ready=len(plan["rows"]),
            distinct=len(verify_cohort(plan["rows"])),
            logged_updates=plan["logged_updates"],
            eligible=False,
        )
    run_slots(ref, packed, plan, folder, timeout)
    summary, checked = verify_legacy(study, folder)
    export_table(folder / "replays.csv", checked)
    seal(folder / "analysis.json", summary)
    return summary


def run_slots(ref, packed, plan, folder, timeout):
    """A prefix with a receipt can be verified, never relabeled or rerun."""
    require(
        source_check() == plan["engine"] and plan["rows"] and timeout > 0, "wrong replay runner or schedule"
    )
    end = time.monotonic() + timeout
    count = 0
    failures = []
    require(not (folder / "analysis.json").exists(), "replay already complete, use --audit-only")
    for item in plan["rows"]:
        key = f"{item['position']:03d}"
        receipt = folder / "receipts" / (key + ".json")
        output = folder / "replays" / key
        if receipt.is_file():
            info = read(receipt)
            if info["state"] == "verified":
                require(info["hash"] == sha(output / "verdict.json"), "changed completed export")
                count += 1
            else:
                failures.append(key)
            continue
        if output.exists():
            seal(
                receipt,
                dict(state="interrupted", identity=item["policy"], error="existing unfinished output"),
            )
            failures.append(key)
            continue
        if time.monotonic() >= end:
            raise Blocked("archive verification window ended, no timed results")
        before = readiness(folder, end)
        from .diagnostic_pause import boundary

        boundary(folder)
        require(
            sha(packed / "check") == plan["probe"] and sha(packed / "release") == plan["scorer"],
            "packed binary changed",
        )
        try:
            archive_replay(
                ref, packed / "check", packed / "release", folder / "inputs" / key, output, item["seed"]
            )
            result = check_one(item, folder, Path(ref["root"]), packed)
        except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
            info = dict(state="failed", error=str(exc))
            failures.append(key)
        else:
            info = dict(state="verified", hash=result["receipt"])
            count += 1
        seal(
            receipt,
            info | dict(identity=item["policy"], before=before, after=sample(folder, 0.25, pressure=False)),
        )
        atomic(folder / "progress.json", dict(verified=count, failed=failures, total=len(plan["rows"])))
        if len(failures) >= 3:
            raise Invalid("repeated prior replay failures, inspect receipts")
    require(not failures and count == len(plan["rows"]), "some archival replays failed")
