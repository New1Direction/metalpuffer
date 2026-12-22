"""Reconstruct the first divergence from four independent single-lane traces."""

import struct
from pathlib import Path

from .bench import lockstep_rows
from .common import HERE, digest, read, require, sha
from .legacy_replay import check_one
from .quarantine import RETIRED, admissible
from .validate import N, audit_games, episode_bytes, reconcile

CASES = {"150": 365, "182": 182}
FAILED = ["150", "151", "182"]
PREFIX = 183


def fields(a, b):
    out = []
    desc = [
        "paddle_x",
        "paddle_y",
        "ball_x",
        "ball_y",
        "ball_vx",
        "ball_vy",
        "paddle_width",
        "ball_speed",
        "score",
        "balls_fired",
        "hits",
        "num_balls",
        "tick",
        "rng",
        "mask0",
        "mask1",
        "mask2",
        "mask3",
    ]
    for field, pos, end in [
        ("observation", 0, 118),
        ("logit", 118, 121),
        ("action", 121, 122),
        ("state", 122, 140),
        ("log", 140, 145),
        ("reward", 145, 146),
        ("terminal", 146, 147),
    ]:
        for s in range(min(len(a), len(b)) // 588):
            low = s * 588 + pos * 4
            high = s * 588 + end * 4
            if a[low:high] != b[low:high]:
                for i in range(pos, end):
                    p = s * 588 + i * 4
                    if a[p : p + 4] != b[p : p + 4]:
                        fmt = "<I" if 130 <= i < 140 else "<f"
                        out.append(
                            dict(
                                step=s,
                                field=field,
                                entry=desc[i - pos] if field == "state" else i - pos,
                                frozen=struct.unpack_from(fmt, a, p)[0],
                                challenger=struct.unpack_from(fmt, b, p)[0],
                            )
                        )
                        break
                break
    return sorted(out, key=lambda a: a["step"])


def verify_traces(root, prior, ref):
    disagreements = root / "disagreements"
    plan = read(disagreements / "plan.json")
    require(
        plan["source"] == sha(root / "additional-exports/plan.json")
        and plan["entries"] == FAILED
        and plan["reference"] == ref["digest"]
        and plan["packed"] == RETIRED["release"] == prior["scorer"]
        and plan["check"] == RETIRED["check"] == prior["probe"]
        and not plan["eligible"],
        "disagreement plan changed",
    )
    trace = disagreements / "trace"
    builds = read(trace / "builds.json")
    require(
        builds["cases"] == CASES
        and sha(trace / "trace.c") == builds["source"] == sha(HERE / "forensics/trace.c"),
        "trace source drift",
    )
    outcomes = read(disagreements / "outcome.json")
    require(len(outcomes) == len(CASES), "missing witness")
    records = {}
    for key, lane in CASES.items():
        item = prior["rows"][int(key)]
        result = read(disagreements / key / "result.json")
        folder = disagreements / key
        queue = root / "additional-exports/replays" / key / "queue.csv.gz"
        historical = root / "additional-exports/inputs" / key / "episodes.csv.gz"
        reference = audit_games(folder / "reference.csv.gz", queue)
        original = read(folder / "reference.json")
        reconcile(reference, original)
        old = audit_games(folder / "packed.csv.gz", historical)
        require(
            result in outcomes
            and result["input"] == result["packed"] == result["probe"] == old["games"] == item["games"]
            and result["reference"] == result["queue"] == reference["games"] != item["games"]
            and original["original_identical"] is True
            and result["original_identical"] is True
            and original["seed"] == item["eval_seed"]
            and original["episode_sha256"] == sha(folder / "reference.csv.gz")
            and result["seed"] == item["seed"]
            and result["policy"] == item["policy"]
            and lockstep_rows(folder / "probe.bin") == episode_bytes(historical),
            "changed disagreement",
        )
        paths = {}
        base = (trace / (key + "-frozen.dat")).read_bytes()
        for name in ("frozen", "direct", "policy", "both"):
            raw = (trace / (key + "-" + name + ".dat")).read_bytes()
            require(0 < len(raw) <= 588 * 36000 and len(raw) % 588 == 0, "malformed trace")
            paths[name] = dict(count=len(raw) // 588, hash=digest(raw), differences=fields(base, raw))
        require(
            paths["frozen"] == paths["policy"]
            and paths["direct"] == paths["both"]
            and paths["direct"]["differences"]
            and paths["direct"]["differences"][0]["entry"] == "ball_x"
            and paths["frozen"]["count"] == int(episode_bytes(queue).splitlines()[lane + 1].split(b",")[4])
            and paths["both"]["count"]
            == int(episode_bytes(historical).splitlines()[lane + 1].split(b",")[4]),
            "physics attribution changed",
        )
        records[key] = dict(lane=lane, policy=item["policy"], seed=item["seed"], paths=paths)
        fixed = root / "repair-witness"
        check_one(item | reference, fixed, Path(ref["root"]), fixed / "packed", area="checks")
    require(records == read(trace / "analysis.json"), "trace comparison drift")
    return records


def verify_matrix(root, *, extended=False):
    matrix = root / ("score-build-matrix" if extended else "repair-build-matrix")
    suffix = " and 3 witnesses" if extended else ""
    builds = {}
    for n in (4, 8, 12, 16):
        for opt in (2, 3):
            key = f"lanes{n}-O{opt}"
            info = read(matrix / (key + ".json"))
            require(
                (matrix / (key + "-build.log")).read_text().splitlines()
                == [f"Frozen collision regression passed for {n} lanes{suffix}"] * 2,
                "collision coverage missing",
            )
            builds[key] = {}
            for kind in ("release", "check"):
                file = matrix / key / kind
                admissible(file)
                require(
                    sha(file) == info[kind][0] and not file.stat().st_mode & 0o222,
                    "changed collision build",
                )
                if n == 4 and opt == 2:
                    require(
                        sha(file) == sha(root / "repair-witness/packed" / kind), "witness binaries differ"
                    )
                builds[key][kind] = sha(file)
    return builds


def game_differences(old, new):
    """Inputs must be validated episode files. No score-only comparisons."""
    a = episode_bytes(old).splitlines()
    b = episode_bytes(new).splitlines()
    require(len(a) == len(b) == N + 1 and a[0] == b[0], "invalid episode table")

    def values(record):
        lane, episode, score, frames, steps, capped = map(int, record.split(b","))
        return dict(score=score, frames=frames, decisions=steps, truncated=capped)

    return [
        dict(lane=i, archived=values(x), frozen=values(y))
        for i, (x, y) in enumerate(zip(a[1:], b[1:], strict=True))
        if x != y
    ]
