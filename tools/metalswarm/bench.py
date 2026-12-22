"""One machine-wide measurement lane, an immutable launcher and independent CPU audits."""

from __future__ import annotations

import struct
import sys
import time
from pathlib import Path

from .common import (
    MACHINE,
    MEASURING,
    PIN,
    REPO,
    finite,
    lock,
    read,
    require,
    run,
    seal,
    sha,
    strict_loads,
)
from .monitor import quiet, sample
from .recipes import BASE, PACKED, crossed, recipe, validate
from .store import expand
from .validate import (
    OFFSET,
    N,
    audit_games,
    episode_bytes,
    policy,
    reconcile,
    validate_trial,
)
from .workspace import verify_engine, verify_manifest


def original_command(reference, trainer, seed, trial, cfg):
    # The supervisor computes an independent expected invocation in a separate interpreter
    # from the timed launcher. No training process, policy or model is preloaded.
    import importlib.util

    learn = reference / "bench/learning"
    sys.path.insert(0, str(learn))
    try:
        obj = importlib.util.spec_from_file_location("ms_expected", learn / "run_one.py")
        mod = importlib.util.module_from_spec(obj)
        obj.loader.exec_module(mod)
        mod.ROOT = trainer
        args, runtime, _ = mod.command("gpu-short", seed, trial)
        args, runtime, _ = recipe(args, runtime, cfg)
        return dict(
            argv=args,
            cwd=str(trainer),
            MP_NO_PSO_CACHE=1,
            workers=cfg["workers"],
            dynamic=True,
            eval_seed=seed + OFFSET,
            preset="gpu-short",
            **runtime,
        )
    finally:
        sys.path.remove(str(learn))
        h2h = str(reference / "bench/head_to_head")
        while h2h in sys.path:
            sys.path.remove(h2h)


def lockstep_rows(output):
    return ordered_rows(output.read_bytes())


def ordered_rows(blob):
    record = struct.Struct("<5i")
    require(len(blob) == record.size * N, "truncated lockstep check")
    body = [b"env,episode,score,frames,steps,truncated\n"]
    for lane, (i, s, f, t, z) in enumerate(record.iter_unpack(blob)):
        require(lane == i, "reordered lockstep lanes")
        body.append(f"{i},0,{s},{f},{t},{z}\n".encode("ascii"))
    return b"".join(body)


def compare_probe(probe, ref, trial, seed, target, *, workers=10, deadline=None, pass_fds=()):
    """Every populated lane and step on deterministic game streams, including slot reuse."""
    model = trial / "net.mpw"
    out = target / "lockstep.bin"
    elapsed = run(
        [probe, "mpw:" + str(model), str(seed + OFFSET), str(workers)],
        ref,
        out,
        timeout=180,
        deadline=deadline,
        pass_fds=pass_fds,
    )
    require(lockstep_rows(out) == episode_bytes(trial / "episodes.csv.gz"), "probe or action mismatch")
    return dict(
        seconds=elapsed,
        probe_sha256=sha(probe),
        file_sha256=sha(out),
        checks=["state", "logits", "sampled action", "observation", "physics", "rewards", "log"],
        lanes=N,
        identical=True,
    )


def independent(ref, trial, seed, target, probe, *, workers=10, deadline=None, pass_fds=()):
    target.mkdir(parents=True, exist_ok=False)
    cmd = [
        "python3",
        "bench/head_to_head/evaluate.py",
        "--policy",
        "mpw:" + str(trial / "net.mpw"),
        "--hidden",
        "32",
        "--layers",
        "1",
        "--episodes",
        "1024",
        "--seed",
        str(seed + OFFSET),
        "--crosscheck",
        "--out",
        str(target / "reference.csv.gz"),
    ]
    before = time.monotonic_ns()
    run(cmd, ref, target / "reference.json", timeout=180, deadline=deadline, pass_fds=pass_fds)
    stats = read(target / "reference.json")
    require(
        stats["seed"] == seed + OFFSET
        and stats["original_identical"] is True
        and stats["episode_sha256"] == sha(target / "reference.csv.gz"),
        "frozen reference failed",
    )
    games = audit_games(trial / "episodes.csv.gz", target / "reference.csv.gz")
    reconcile(games, stats)
    split = time.monotonic_ns()
    checked = compare_probe(
        probe, ref, trial, seed, target, workers=workers, deadline=deadline, pass_fds=pass_fds
    )
    end = time.monotonic_ns()
    info = dict(
        command=cmd,
        audit=True,
        probe=True,
        audit_ms=(end - before) / 1e6,
        reference_ms=(split - before) / 1e6,
        lockstep=checked,
        decisions_checked=games["decisions"],
        ordered_games=games["games"],
        reference_sha256=stats["episode_sha256"],
    )
    seal(target / "audit.json", info)
    return info


def make_spec(seed, arm, ref, base_probe, build=None, *, trainer=False, scorer=False):
    candidate = build if build and (trainer or scorer) else None
    cfg = crossed(build["config"] if trainer else BASE, build["config"] if scorer else BASE)
    packed = cfg["scorer"] == "packed"
    probe = Path(build["probe"] if packed else base_probe)
    return dict(
        seed=seed,
        arm=arm,
        revision=candidate["revision"] if candidate else PIN,
        reference=ref["root"],
        reference_digest=ref["digest"],
        trainer=build["root"] if trainer else ref["root"],
        config=cfg,
        scorer_path=build["scorer"] if packed else None,
        probe=str(probe),
        probe_hash=sha(probe),
        build_digest=candidate["digest"] if candidate else ref["digest"],
    )


def compare_plan(order, ref, probe, build):
    return [
        make_spec(s, arm, ref, probe, build, trainer=arm == "candidate", scorer=arm == "candidate")
        for s, arm in expand(order)
    ]


def factorial(seeds, ref, probe, build):
    """A balanced four-way cross. Every combination launches a new trainer."""
    out = []
    for index, seed in enumerate(seeds):
        arms = ["BB", "BC", "CB", "CC"]
        arms = arms[index % 4 :] + arms[: index % 4]
        for arm in arms:
            out.append(make_spec(seed, arm, ref, probe, build, trainer=arm[0] == "C", scorer=arm[1] == "C"))
    return out


def attribution(rows):
    by_seed = {}
    for r in rows:
        require(r["state"] == "verified", "incomplete crossed trial")
        arm = by_seed.setdefault(r["seed"], {})
        require(r["arm"] not in arm, "duplicate crossed arm")
        arm[r["arm"]] = r
    out = []
    for seed, arms in by_seed.items():
        require(set(arms) == {"BB", "BC", "CB", "CC"}, "missing crossed arm")
        a, b, c, d = [arms[k] for k in ("BB", "BC", "CB", "CC")]
        for one, two in ((a, b), (c, d)):
            require(
                one["policy"] == two["policy"] and one["games"] == two["games"],
                "scorer comparison used different policy or games",
            )
        out.append(
            dict(
                seed=seed,
                baseline_scorer_saving_ms=a["eval_ms"] - b["eval_ms"],
                candidate_scorer_saving_ms=c["eval_ms"] - d["eval_ms"],
                trainer_saving_ms=(a["exit_ms"] + b["exit_ms"] - c["exit_ms"] - d["exit_ms"]) / 2,
                score_difference=d["score"] - a["score"],
                game_length_difference=d["decisions"] - a["decisions"],
                baseline_ns_per_decision=a["eval_ms"] * 1e6 / a["decisions"],
                candidate_ns_per_decision=d["eval_ms"] * 1e6 / d["decisions"],
                same_weights=a["policy"] == d["policy"],
            )
        )
    return out


def attest(spec, ref, build):
    require(ref.get("mode") == "complete" and spec["reference_digest"] == ref["digest"], "CPU-only archive")
    verify_manifest(ref)
    if spec["revision"] != PIN:
        require(
            build and build["revision"] == spec["revision"] and build["digest"] == spec["build_digest"],
            "candidate drift",
        )
        verify_manifest(build)
    require(sha(spec["probe"]) == spec["probe_hash"], "lockstep binary changed")


def usage(trial):
    resource = read(trial / "usage.json")
    require(finite(resource["peak_child_rss_bytes"], "RSS") > 0, "missing memory telemetry")
    for key in ("child_user_seconds", "child_system_seconds", "voluntary_switches", "involuntary_switches"):
        require(finite(resource[key], key) >= 0, "negative process counter")
    return dict(
        usage=resource,
        peak_child_mib=resource["peak_child_rss_bytes"] / 2**20,
        usage_sha256=sha(trial / "usage.json"),
    )


def measure(j, row, ref, build=None):
    """Reserve only after the idle gate. Interruptions after reservation consume the slot."""
    spec = strict_loads(row["planned"])
    cfg = validate(spec["config"])
    folder = Path(row["folder"])
    trial = folder / "trial"
    seed = spec["seed"]
    deadline = j.get("deadline")
    expected = original_command(Path(spec["reference"]), Path(spec["trainer"]), seed, trial, cfg)
    with lock(MACHINE) as handle:
        verify_engine(j)
        attest(spec, ref, build)
        if cfg["scorer"] == "packed":
            require(not j.get("disqualified:" + sha(spec["scorer_path"])), "previously disqualified scorer")
        started = False
        try:
            with lock(MEASURING, wait=True) as timing:
                first = quiet(j.root, observe=j.observe)
                if deadline is not None and time.time() >= deadline:
                    from .common import Blocked

                    raise Blocked("campaign reached its deadline")
                j.begin(row["id"])
                started = True
                folder.mkdir(parents=True, exist_ok=False)
                seal(folder / "spec.json", spec | {"folder": str(trial)})
                start_ns = time.time_ns()
                lower = time.monotonic_ns()
                cmd = [sys.executable, "-B", "-m", "tools.metalswarm.timed", folder / "spec.json"]
                run(
                    cmd,
                    REPO,
                    folder / "parent.log",
                    timeout=240,
                    deadline=deadline,
                    pass_fds=(handle.fileno(), timing.fileno()),
                )
                upper = time.monotonic_ns()
            stats = validate_trial(trial, seed, expected, start_ns, (lower, upper), cfg["rollouts"])
            stats.update(usage(trial))
            after = sample(j.root)
            j.observe(after)
            # Retain the run if the system was slower than hoped. Do not select by speed.
            checks = independent(
                Path(spec["reference"]),
                trial,
                seed,
                folder / "audit",
                Path(spec["probe"]),
                workers=cfg["workers"],
                deadline=deadline,
                pass_fds=(handle.fileno(),),
            )
            verify_engine(j)
            attest(spec, ref, build)
            require(all(sha(trial / k) == v for k, v in stats["hashes"].items()), "trial files changed")
            require(checks["ordered_games"] == stats["games"], "audit not bound to result")
            for f in folder.rglob("*"):
                if f.is_file():
                    f.chmod(0o400)
            evidence = (
                stats
                | checks
                | dict(
                    before=first,
                    after=after,
                    command=list(map(str, cmd)),
                    spec_sha256=sha(folder / "spec.json"),
                    audit_sha256=sha(folder / "audit" / "audit.json"),
                    reference_report_sha256=sha(folder / "audit" / "reference.json"),
                    parent_sha256=sha(folder / "parent.log"),
                    absolute_parent_window=[lower, upper],
                    created_ns=start_ns,
                    config=cfg,
                    build_digest=spec["build_digest"],
                )
            )
            seal(folder / "attestation.json", evidence)
            j.finish(row["id"], evidence=evidence)
        except Exception as exc:
            if not started:
                raise
            j.finish(row["id"], error=f"{type(exc).__name__}: {exc}")
            if cfg["scorer"] == "packed" and (folder / "audit").exists():
                j.set("disqualified:" + sha(spec["scorer_path"]), str(exc))
            raise


def check_evidence(row, planned=None):
    """Re-read raw evidence before analysis. No summary-only final pass."""
    folder = Path(row["folder"])
    trial = folder / "trial"
    stats = read(folder / "attestation.json")
    spec = read(folder / "spec.json")
    require(
        spec["seed"] == row["seed"] and spec["arm"] == row["arm"] and spec["revision"] == row["revision"],
        "plan and verdict differ",
    )
    require(
        row["state"] == "verified" and all(row.get(k) == v for k, v in stats.items()),
        "journal evidence differs",
    )
    require(
        "archived_policy" not in spec
        and Path(spec["folder"]) == trial
        and stats["spec_sha256"] == sha(folder / "spec.json")
        and stats["audit_sha256"] == sha(folder / "audit" / "audit.json")
        and stats["reference_report_sha256"] == sha(folder / "audit" / "reference.json")
        and stats["parent_sha256"] == sha(folder / "parent.log"),
        "attested file drift",
    )
    if planned is not None:
        require(planned | {"folder": str(trial)} == spec, "different launch plan")
    require(
        spec["build_digest"] == stats["build_digest"] and spec["config"] == stats["config"],
        "build or recipe drift",
    )
    check = read(folder / "audit" / "audit.json")
    require(
        all(stats.get(k) == v for k, v in check.items() if k != "command")
        and check["audit"] is True
        and check["probe"] is True
        and check["lockstep"]["identical"] is True
        and check["lockstep"]["probe_sha256"] == spec["probe_hash"]
        and check["lockstep"]["lanes"] == N
        and check["ordered_games"] == stats["games"]
        and check["decisions_checked"] == stats["decisions"],
        "incomplete independent audit",
    )
    require(all(sha(trial / k) == v for k, v in stats["hashes"].items()), "trial artifact changed")
    config = validate(spec["config"])
    expected = original_command(Path(spec["reference"]), Path(spec["trainer"]), spec["seed"], trial, config)
    original = validate_trial(
        trial,
        spec["seed"],
        expected,
        stats["created_ns"],
        stats["absolute_parent_window"],
        config["rollouts"],
    )
    original.update(usage(trial))
    require(all(original[k] == stats.get(k) for k in original), "raw trial revalidation differs")
    reference = read(folder / "audit" / "reference.json")
    require(
        reference["seed"] == spec["seed"] + OFFSET
        and reference["original_identical"] is True
        and reference["episode_sha256"] == sha(folder / "audit" / "reference.csv.gz"),
        "reference crosscheck changed",
    )
    checked = audit_games(trial / "episodes.csv.gz", folder / "audit" / "reference.csv.gz")
    reconcile(checked, reference)
    require(
        reference["episode_sha256"] == check["reference_sha256"]
        and lockstep_rows(folder / "audit" / "lockstep.bin") == episode_bytes(trial / "episodes.csv.gz")
        and checked["games"] == stats["games"]
        and checked["score"] == stats["score"]
        and sha(folder / "audit" / "lockstep.bin") == stats["lockstep"]["file_sha256"]
        and sha(trial / "net.mpw") == stats["policy"],
        "audit hash mismatch",
    )
    return True


def archive_replay(
    ref, probe, scorer, source, destination, seed, *, timed=False, observe=None, variant=None
):
    """Untrained scorer validation on an archived export, outside all campaign decisions."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    frozen = verify_manifest(ref)
    from .quarantine import admissible

    admissible(probe, scorer)
    recipe = PACKED if variant is None else validate(variant)
    require(
        recipe["scorer"] == "packed" and crossed(BASE, recipe) == recipe, "only a CPU scorer is allowed"
    )
    require(variant is None or not timed, "generated kernel checks are untimed")
    require(policy(source / "net.mpw"), "bad export")
    runs = {}
    with lock(MACHINE, wait=True) as handle:
        if timed:
            quiet(destination, observe=observe)
        for name, cfg in (("queue", BASE), ("packed", recipe)):
            file = destination / (name + ".csv.gz")
            spec = dict(
                reference=str(frozen),
                trainer=str(frozen),
                config=cfg,
                seed=seed,
                folder=str(file),
                archived_policy=str(source / "net.mpw"),
                scorer_path=str(scorer),
            )
            meta = destination / (name + ".json")
            seal(meta, spec)
            log = destination / (name + "-result.json")
            run(
                [sys.executable, "-m", "tools.metalswarm.timed", meta],
                REPO,
                log,
                timeout=90,
                pass_fds=(handle.fileno(),),
            )
            stat = read(log)
            actual = audit_games(file, source / "episodes.csv.gz")
            reconcile(actual, stat)
            require(stat["seed"] == seed + OFFSET and sha(file) == stat["episode_sha256"], "wrong replay")
            runs[name] = dict(identical=True, **actual)
            if timed:
                runs[name]["native_and_parse_ms"] = stat["cpu_seconds"] * 1000
        info = independent(
            frozen,
            source,
            seed,
            destination / "audit",
            probe,
            workers=recipe["workers"],
            pass_fds=(handle.fileno(),),
        )
    verdict = dict(
        kind="archived scorer check",
        seed=seed,
        policy=policy(source / "net.mpw"),
        timed=timed,
        scorer_sha256=sha(scorer),
        runs=runs,
        audit=info,
    )
    seal(destination / "verdict.json", verdict)
    return verdict
