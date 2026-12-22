"""Git isolation and immutable build manifests. Only MetalSwarm-owned worktrees are changed."""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

from .common import (
    BUILDER,
    CONTRACT,
    HERE,
    PIN,
    REPO,
    Invalid,
    atomic,
    digest,
    free_gb,
    git,
    inventory,
    lock,
    read,
    require,
    run,
    seal,
    sha,
)
from .quarantine import admissible
from .recipes import BASE, SCORER, prepare_sources, validate

CORE = (
    "Makefile",
    "src",
    "envs",
    "examples",
    "shaders",
    "runtime",
    "bench/head_to_head",
    "bench/learning",
    "bench/cross-platform/reference",
    "bench/cross-platform/eval",
    "bench/cross-platform/parity",
    "bench/flash_regression",
)
REFERENCE_OUTPUTS = (
    "metalpuffer",
    "bench/learning/build/queue",
    "bench/head_to_head/build/shard",
    "bench/cross-platform/build/breakout_eval",
    "bench/learning/build/gate/audit_metal",
)
OBJECTS = tuple(
    f"bench/cross-platform/build/{name}.o"
    for name in ("breakout_ref_fma", "eval_policy", "eval_policy_mpw", "eval_policy_puffer")
)
KEYS = (
    *OBJECTS,
    "runtime/puffernet.h",
    "bench/learning/run_one.py",
    "bench/learning/queue_eval.py",
    "bench/head_to_head/evaluate.py",
    "bench/head_to_head/common.py",
    "bench/cross-platform/eval/eval_protocol.h",
    "examples/puffer_breakout.metal",
)
SHA = re.compile("[a-f0-9]{40}")


def source_check(repo=REPO):
    require(git(repo, "rev-parse", PIN + "^{tree}") == CONTRACT["tree"], "unrecognized release tree")
    require(not git(repo, "diff", "--name-only", PIN, "--", *CORE), "baseline sources differ")
    require(not git(repo, "status", "--porcelain", "--", *CORE), "unexpected core files")
    return git(repo, "rev-parse", "HEAD")


def pin_engine(j):
    """Record clean, committed coordination sources, separate from each experimental checkout."""
    require(j.get("engine") == git(REPO, "rev-parse", "HEAD"), "unrecognized engine head")
    require(not git(REPO, "status", "--porcelain", "--", "tools/metalswarm"), "uncommitted engine changes")
    names = git(REPO, "ls-files", "--", "tools/metalswarm").splitlines()
    files = {name: sha(REPO / name) for name in names}
    fingerprint = digest(files)
    if j.get("engine_sources"):
        require(j.get("engine_sources") == fingerprint, "coordination files changed")
    else:
        file = j.root / "engine-sources.json"
        if not file.exists():
            seal(file, files)
        require(read(file) == files, "source inventory drift")
        j.set("engine_sources", fingerprint)
    return fingerprint


def verify_engine(j):
    j.verify_contract()
    file = j.root / "engine-sources.json"
    require(not file.stat().st_mode & 0o222 and not file.is_symlink(), "mutable engine inventory")
    tracked = read(file)
    require(
        digest(tracked) == j.get("engine_sources")
        and all(
            (REPO / name).resolve() == REPO / name
            and name.startswith("tools/metalswarm/")
            and sha(REPO / name) == expected
            for name, expected in tracked.items()
        ),
        "swarm code changed",
    )
    return True


def worktree(folder, revision, branch=None):
    folder = Path(folder).resolve()
    require(SHA.fullmatch(revision) and not folder.exists(), "new worktree and full revision required")
    require(free_gb(folder.parent) > 3.5, "insufficient space for a new worktree")
    options = ["--detach"]
    if branch:
        require(re.fullmatch(r"metalswarm/[a-z0-9/-]+", branch), "local branches only")
        options = ["-b", branch]
    git(REPO, "worktree", "add", "--quiet", *options, str(folder), revision)
    require(
        git(folder, "rev-parse", "HEAD") == revision and not git(folder, "status", "--porcelain"),
        "checkout failed",
    )
    return folder


def discard_tree(root, folder):
    """Retire disposable clean worktrees only. The revision, patch and binaries remain."""
    folder = Path(folder).resolve()
    owned = (Path(root) / "trees").resolve()
    require(
        owned in folder.parents and folder != REPO and (folder / ".git").is_file(), "outside scratch area"
    )
    require(not git(folder, "status", "--porcelain"), "uncommitted work, leaving worktree intact")
    git(REPO, "worktree", "remove", str(folder))


def record_files(root, names, readonly=True):
    result = {}
    for name in sorted(set(names)):
        p = root / name
        require(
            p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root),
            f"missing or linked input {name}",
        )
        if readonly:
            p.chmod(0o500 if p.stat().st_mode & 0o111 else 0o400)
        info = p.stat()
        result[name] = [sha(p), info.st_size, info.st_mtime_ns]
    return result


def freeze_reference(ref, folder, *, cpu_only=False):
    ref = Path(ref).resolve()
    require(source_check(ref) == PIN, "use the detached release")
    names = git(ref, "ls-files", "--", *CORE).splitlines()
    for prefix in ("bench/cross-platform/build", "bench/learning/build", "bench/head_to_head/build"):
        names.extend(str(f.relative_to(ref)) for f in (ref / prefix).rglob("*") if f.is_file())
    outputs = REFERENCE_OUTPUTS[1:4] if cpu_only else REFERENCE_OUTPUTS
    names.extend(outputs)
    files = record_files(ref, names)
    manifest = dict(
        root=str(ref),
        revision=PIN,
        files=files,
        mode="CPU replay" if cpu_only else "complete",
        digest=digest({k: v[0] for k, v in files.items()}),
    )
    seal(folder / "reference.json", manifest)
    return manifest


def verify_manifest(manifest, *, full=False):
    root = Path(manifest["root"])
    if full:
        require(
            digest({k: v[0] for k, v in manifest["files"].items()}) == manifest["digest"],
            "manifest contents drift",
        )
        if "mode" in manifest:
            for k in KEYS:
                require(k in manifest["files"], "incomplete frozen reference")
        else:
            require(
                "metalpuffer" in manifest["files"]
                and "bench/metalswarm/candidate.json" in manifest["files"],
                "incomplete candidate",
            )
    for name, (h, size, mtime) in manifest["files"].items():
        if (
            not full
            and name not in KEYS
            and name not in REFERENCE_OUTPUTS
            and Path(name).name not in ("release", "check")
        ):
            continue
        file = root / name
        st = file.stat()
        require(
            file.resolve() == file
            and file.is_relative_to(root)
            and not st.st_mode & 0o222
            and (st.st_size, st.st_mtime_ns) == (size, mtime)
            and sha(file) == h,
            f"frozen file drift {name}",
        )
    if full:
        require(git(root, "rev-parse", "HEAD") == manifest["revision"], "worktree revision changed")
        require(not git(root, "status", "--porcelain"), "dirty controlled tree")
    return root


def check_release(tree, folder, *, diagnostic=False, deadline=None, heartbeat=None):
    """Reproduce exactly the published two commands. Preserve each outcome on a failed host."""
    folder.mkdir(parents=True, exist_ok=False)
    records = []
    cmds = [
        ["bash", "bench/learning/check_m4.sh", folder / "baseline"],
        ["python3", "bench/learning/run_one.py", "42", folder / "replay", "--preset", "gpu-short"],
    ]
    with lock(BUILDER, wait=True) as handle:
        for i, cmd in enumerate(cmds):
            log = folder / f"command-{i + 1}.log"
            evidence = dict(command=list(map(str, cmd)), cwd=str(tree), log=str(log), passed=False)
            try:
                duration = run(
                    cmd,
                    tree,
                    log,
                    timeout=1800,
                    deadline=deadline,
                    heartbeat=heartbeat,
                    pass_fds=(handle.fileno(),),
                )
                evidence.update(passed=True, elapsed=duration)
            except (Invalid, subprocess.TimeoutExpired) as exc:
                evidence["error"] = str(exc)
            records.append(evidence)
            atomic(folder / "outcomes.json", records)
            if not evidence["passed"] and not diagnostic:
                # A failed command consumed this qualification attempt. A pre-launch
                # lock or deadline refusal still propagates as Blocked from run().
                raise Invalid(evidence["error"])
    if all(r["passed"] for r in records):
        from .release_audit import live
        from .validate import audit_games, policy

        left, right = folder / "baseline" / "short", folder / "replay"
        require(policy(left / "net.mpw") == policy(right / "net.mpw"), "seed-42 trainer not reproducible")
        audit_games(left / "episodes.csv.gz", right / "episodes.csv.gz")
        require(
            read(left.parent / "reference.json")["original_identical"] is True, "reference game mismatch"
        )
        require(
            (left.parent / "activation.json").stat().st_size and (left.parent / "math.json").stat().st_size,
            "missing numerical checks",
        )
        seal(
            folder / "proof.json",
            dict(
                sha256=inventory(folder),
                revision=git(tree, "rev-parse", "HEAD"),
                seed=42,
                policy=sha(left / "net.mpw"),
                checked=live(folder, Path(tree)),
                verified=True,
                scope=[
                    "three-path parity",
                    "release",
                    "numerical",
                    "activation",
                    "export",
                    "repeated launch",
                ],
            ),
        )
    return records


def verify_release(folder, revision):
    folder = Path(folder)
    proof = read(folder / "proof.json")
    require(
        proof["revision"] == revision and proof["verified"] and proof["seed"] == 42, "wrong release check"
    )
    files = proof["sha256"]
    require(
        {
            "outcomes.json",
            "command-1.log",
            "command-2.log",
            "baseline/short/net.mpw",
            "baseline/reference.csv.gz",
            "baseline/reference.json",
            "baseline/activation.json",
            "baseline/math.json",
            "replay/net.mpw",
            "baseline/parity/plugin.json",
            "baseline/parity/inline.json",
            "baseline/parity/fp32.json",
            *[
                prefix + "/" + name
                for prefix in ("baseline/short", "replay")
                for name in (
                    "result.json",
                    "command.json",
                    "train.jsonl",
                    "episodes.csv.gz",
                    "process.log",
                    "ck",
                )
            ],
        }
        <= set(files),
        "incomplete release proof",
    )
    require(
        all(
            (folder / k).resolve() == folder / k
            and (folder / k).is_relative_to(folder)
            and sha(folder / k) == v
            for k, v in files.items()
        ),
        "release evidence changed",
    )
    commands = read(folder / "outcomes.json")
    require(len(commands) == 2 and all(c["passed"] for c in commands), "release command failed")
    require(
        files["replay/net.mpw"] == files["baseline/short/net.mpw"] == proof["policy"],
        "release exports differ",
    )
    from .release_audit import live

    tree = Path(commands[0]["cwd"])
    require(
        commands[1]["cwd"] == str(tree)
        and tree.is_absolute()
        and commands[0]["command"] == ["bash", "bench/learning/check_m4.sh", str(folder / "baseline")]
        and commands[1]["command"]
        == ["python3", "bench/learning/run_one.py", "42", str(folder / "replay"), "--preset", "gpu-short"]
        and git(tree, "rev-parse", "HEAD") == revision,
        "unexpected release invocation",
    )
    require(proof["checked"] == live(folder, tree), "qualification details changed")
    return sha(folder / "proof.json")


def verify_qualification(manifest):
    folder = Path(manifest["archive"])
    q = manifest["qualification"]
    require(
        manifest["integrated"]
        and verify_release(folder / "integrated", manifest["revision"]) == q["proof"],
        "integrated gates changed",
    )
    require(
        set(q["tests"]) == {"grad", "env", "algo"}
        and all(sha(folder / f"{k}.log") == v for k, v in q["tests"].items()),
        "numerical or environment tests changed",
    )
    return digest(q)


def build_cpu(ref, target, config=BASE, *, source=None, deadline=None):
    target = Path(target)
    source = source or HERE / "scorers"
    for name in OBJECTS:
        obj = Path(ref) / name
        require(
            obj.resolve() == obj and obj.is_file() and not obj.stat().st_mode & 0o222,
            "unfrozen evaluator object",
        )
    objects = {name: sha(Path(ref) / name) for name in OBJECTS}
    with lock(BUILDER, wait=True) as handle:
        run(
            [
                "bash",
                HERE / "scorers" / "build.sh",
                source,
                ref,
                target,
                config["lanes"],
                config["optimization"],
            ],
            ref,
            target.parent / (target.name + "-build.log"),
            deadline=deadline,
            pass_fds=(handle.fileno(),),
        )
    require(
        objects == {name: sha(Path(ref) / name) for name in OBJECTS},
        "reference object changed during build",
    )
    admissible(target / "release", target / "check")
    return record_files(target, ["release", "check"])


def build_frozen_cpu(ref, folder):
    """For scorer-only checks on a machine without Metal. Never certifies a baseline."""
    folder.mkdir(parents=True, exist_ok=False)
    require(source_check(ref) == PIN, "unexpected CPU source")
    with lock(BUILDER, wait=True) as handle:
        for name in ("head_to_head/build_eval", "learning/build_queue"):
            run(
                ["bash", f"bench/{name}.sh"],
                ref,
                folder / (name.split("/")[-1] + ".log"),
                pass_fds=(handle.fileno(),),
            )
    return freeze_reference(ref, folder, cpu_only=True)


def candidate(j, experiment, *, clean=False):
    """Create one branch per proposal. Independent replays check out its exact commit."""
    base = j.get("engine")
    require(SHA.fullmatch(base) and source_check() == base, "swarm engine moved")
    run_id = j.get("run_id")
    num = experiment["id"]
    root = j.root
    trees = root / "trees"
    trees.mkdir(exist_ok=True)
    revision = experiment.get("revision")
    work = trees / f"x{num}-{time.time_ns()}"
    cfg = validate(__import__("json").loads(experiment["config"]))
    if clean:
        require(revision and SHA.fullmatch(revision), "no recorded revision")
        tree = worktree(work, revision)
        require(read(tree / "bench/metalswarm/candidate.json") == cfg, "recipe drift")
        return tree, revision
    branch = f"metalswarm/{run_id}/x{num}-{time.time_ns()}"
    tree = worktree(work, base, branch)
    paths = prepare_sources(tree, cfg)
    git(tree, "add", "--", *paths)
    git(
        tree,
        "commit",
        "--quiet",
        "-m",
        f"MetalSwarm {experiment['owner']} experiment {num} ({digest(cfg)[:12]})",
    )
    revision = git(tree, "rev-parse", "HEAD")
    require(
        sorted(git(tree, "diff", "--name-only", base, revision).splitlines()) == paths,
        "unexpected files in patch",
    )
    patch = root / "patches" / (revision + ".patch")
    seal(patch, git(tree, "format-patch", "-1", "--stdout", revision, binary=True))
    with j.tx():
        j.db.execute(
            "UPDATE experiments SET revision=?,patch=?,command=?,updated=? WHERE id=?",
            (
                revision,
                str(patch),
                f"python3 -m tools.metalswarm replay --experiment {num}",
                time.time(),
                num,
            ),
        )
        j.event(
            experiment["owner"],
            "patch",
            dict(experiment=num, revision=revision, files=paths, sha256=sha(patch), branch=branch),
        )
    return tree, revision


def build_candidate(tree, folder, ref, cfg, *, integrated=False, deadline=None, heartbeat=None):
    """Build outside the timing window. No parallel build jobs under memory pressure."""
    folder.mkdir(parents=True, exist_ok=False)
    if integrated:
        check_release(tree, folder / "integrated", deadline=deadline, heartbeat=heartbeat)
    else:
        with lock(BUILDER, wait=True) as handle:
            run(
                ["make", "-j2", "metalpuffer"],
                tree,
                folder / "make.log",
                deadline=deadline,
                heartbeat=heartbeat,
                pass_fds=(handle.fileno(),),
            )
    if integrated:
        for name in ("grad", "env", "algo"):
            run(
                [tree / "metalpuffer", f"--test-{name}"],
                tree,
                folder / f"{name}.log",
                deadline=deadline,
                timeout=900,
                heartbeat=heartbeat,
            )
    score_dir = tree / SCORER
    # Keep candidate binaries in the ignored build directory, out of the tracked patch.
    build = tree / "bench/learning/build/ms"
    build.parent.mkdir(parents=True, exist_ok=True)
    build_cpu(ref, build, cfg, source=score_dir, deadline=deadline)
    rel = str(build.relative_to(tree))
    names = git(
        tree,
        "ls-files",
        "--",
        "src",
        "shaders",
        "runtime",
        "examples",
        "envs",
        "bench/metalswarm/candidate.json",
        str(SCORER),
    ).splitlines()
    names.extend(["metalpuffer", rel + "/release", rel + "/check"])
    files = record_files(tree, names)
    for name in ("metalpuffer", rel + "/release", rel + "/check"):
        dest = folder / Path(name).name
        os.link(tree / name, dest)
    manifest = dict(
        root=str(tree),
        files=files,
        revision=git(tree, "rev-parse", "HEAD"),
        digest=digest({k: v[0] for k, v in files.items()}),
        config=cfg,
        scorer=str(build / "release"),
        probe=str(build / "check"),
        integrated=integrated,
        archive=str(folder),
    )
    if integrated:
        manifest["qualification"] = dict(
            proof=sha(folder / "integrated/proof.json"),
            tests={k: sha(folder / f"{k}.log") for k in ("grad", "env", "algo")},
        )
    seal(folder / "build.json", manifest)
    return manifest
