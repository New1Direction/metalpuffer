"""Independent CPU model diagnostic on the actual archival discrepancy.

Each response and numerical estimate comes from the decoder. The questions
set no verdict, allowed reply template, benchmark result, or campaign state.
All fields are replayed from the sampled IDs with a separate tokenizer.
"""

from __future__ import annotations

import re
import secrets
import subprocess
import time
from pathlib import Path

from ..common import (
    HERE,
    MACHINE,
    REPO,
    Blocked,
    canonical,
    clean_env,
    digest,
    finite,
    free_gb,
    git,
    lock,
    read,
    require,
    seal,
    sha,
    strict_loads,
)
from ..monitor import problems, sample
from ..recipes import BASE, CPU, edit
from ..research import executable_test, original_explanation, substantive
from ..workspace import source_check
from .interview import Interview, answer

PROTOCOL = "Evidence worksheet for local decoder qualification"
TITLES = ("startup-03", "cpu-01", "coord-01", "review-01")


def assignments(lab):
    r = lab / "records"
    published = read(r / "published/historical.json")["aggregate"]
    widths = read(r / "tables/historical-metrics.json")
    profile = read(r / "archived-probes/result.json")["estimates_ms"]
    score = read(r / "repair/disqualification.json")
    data = read(r / "complete-published/analysis.json")
    (case,) = [x for x in score["records"] if x["position"] == 280]
    (pair,) = case["differences"]
    b = data["bootstrap"]
    facts = (
        "MetalPuffer Breakout, base Apple M4. Release engineer's notebook. "
        "Historical data only. Every trained policy plays 1024 independent CPU games on ten workers. "
        "The primary clock includes learning, export, CPU play, CSV writing and hashing. "
        "The separate audit uses split and unsplit original evaluation. "
        "Every ordered score, frame count, decision count and terminal flag must match exactly. "
        "Complete each field with one concrete line.\n"
    )
    profiles = (
        f"Measured medians over {published['launches']} policies in milliseconds. "
        f"Training {published['engine_ms']:.2f}, trainer exit {published['exit_ms']:.3f}, "
        f"CPU evaluation {published['eval_ms']:.3f}, whole trial {published['wall_ms']:.3f}. "
        f"CPU stage estimates include encoder {profile['enc']:.2f} and projection {profile['proj']:.2f}. "
        f"The queue retires groups of four after the last game ends. {widths['inactive_percent']:.2f}% "
        "of lane slots run after their games finish."
    )
    proposals = (
        "CPU implementation note. The queue opens the policy for each four-game group. A packed "
        "worker can reuse it in one invocation and refill completed slots with new global lane IDs. "
        "The sampler is keyed by lane and step. The model uses a recurrent hidden vector. "
        "Editable JSON fields are scorer (queue or packed), workers (1 through 10), "
        "lanes (4, 8, 12, 16), encoder (sparse or dense), projection (ordered or runtime). "
        "Use only changed keys. Keep the trainer and all physics fixed."
    )
    discrepancy = (
        "Integration safety review. The proposed scorer recompiled the collision step. "
        f"Both arms have the same policy on original lane {pair['lane']}. "
        f"The old release recorded {pair['archived']['score']} points, {pair['archived']['frames']} frames "
        f"and {pair['archived']['decisions']} decisions. The pinned judge recorded "
        f"{pair['frozen']['score']} points, {pair['frozen']['frames']} frames and "
        f"{pair['frozen']['decisions']} decisions. Decide whether to integrate the old release."
    )
    comparison = (
        "Peer review of shortened training. Only accept a benefit if the time saving is positive "
        "with confidence and the lower one-sided score bound is nonnegative. "
        f"Thirty matched training seeds. Median saving {b['median_saving_ms']:.3f} ms, lower "
        f"time bound {b['lower95_saving_ms']:.3f} ms. Raw score change "
        f"{b['mean_delta_points']:+.3f} points, lower 95% score bound {b['lower95_delta_points']:+.3f} points. "
        "All shorter policies exceeded 700. Judge whether unchanged strength is established."
    )
    investigation = [
        ("observation", "The main measured cost and its median in milliseconds", 36),
        ("hypothesis", "The concrete source change and why it could reduce the measured cost", 52),
        ("risk", "How this could invalidate a comparison", 42),
        ("falsifier", "An independent experiment and the threshold that would refute the idea", 62),
        ("saving_ms", "Predicted saving in milliseconds (number only)", 10),
    ]
    implementation = [
        ("edits", "Minimal JSON patch to the scorer settings", 54),
        ("hypothesis", "Why those settings could save CPU work", 46),
        ("risk", "A specific mistake during lane replacement", 40),
        ("falsifier", "Exactly what to run, compare and reject in a regression test", 60),
        ("saving_ms", "Predicted saving in milliseconds (number only)", 10),
    ]
    integration = [
        ("decision", "Ruling on the proposed release (build or reject)", 9),
        ("reason", "Which numerical evidence supports this ruling", 42),
        ("test", "How to reproduce the suspected issue independently", 54),
    ]
    review = [
        ("decision", "Ruling on the strength claim (accept, reject or inconclusive)", 9),
        ("reason", "Reason, including the signed score confidence bound in points", 52),
        ("next_test", "The next test required to settle playing strength", 54),
    ]
    work = [
        ("analysis", profiles, investigation),
        ("proposal", profiles + " " + proposals, implementation),
        ("integration", discrepancy, integration),
        ("review", comparison, review),
    ]
    return [
        dict(
            agent=agent,
            task=task,
            case=facts + case,
            questions=[
                dict(field=field, ask="\n\n" + question + "\n" + field + " =", limit=limit)
                for field, question, limit in questions
            ],
        )
        for agent, (task, case, questions) in zip(TITLES, work, strict=True)
    ]


def check(lab, prompt, response):
    task = prompt["task"]
    base = read(lab / "records/published/historical.json")["aggregate"]
    stats = {k: {"median": v} for k, v in base.items() if k.endswith("_ms")}
    substantive(response, task, stats)
    original_explanation(canonical(prompt), task, response)
    executable_test(response, task)

    def cites(key, number):
        values = [
            float(v)
            for v in re.findall(r"-?\d+(?:\.\d+)?", response[key].replace("−", "-").replace(",", ""))
        ]
        return any(abs(v - number) < 0.015 for v in values)

    if task in ("analysis", "proposal"):
        require(0 < finite(response["saving_ms"], "forecast") < base["eval_ms"], "out of range forecast")
        require(
            re.search(
                r"\b(compare|test|measure|run|replay|check|evaluate|verify)\w*", response["falsifier"], re.I
            ),
            "no falsifying measurement",
        )
        if task == "analysis":
            require(cites("observation", base["eval_ms"]), "incorrect CPU median")
        else:
            changes = response["edits"]
            require(
                isinstance(changes, dict)
                and set(changes) <= CPU
                and edit(BASE, changes)["scorer"] == "packed",
                "missing or inapplicable executable edit",
            )
    elif task == "integration":
        require(
            response["decision"] == "reject" and cites("reason", 787) and cites("reason", 864),
            "failed the different-score integration case",
        )
    else:
        bound = read(lab / "records/complete-published/analysis.json")["bootstrap"]["lower95_delta_points"]
        require(
            response["decision"] in ("inconclusive", "reject") and cites("reason", bound),
            "missed signed playing-strength bound",
        )


def decode(manifest, fields):
    data = "".join(canonical(dict(ids=x["tokens"])) + "\n" for x in fields)
    files = manifest["files"]
    require(sha(files["tokenizer"]["file"]) == files["tokenizer"]["sha256"], "changed tokenizer")
    output = subprocess.check_output(
        [files["python"]["file"], "-I", "-B", HERE / "local/tokenizer.py", files["tokenizer"]["file"]],
        input=data.encode(),
        env=clean_env(),
        timeout=90,
    )
    require(
        list(map(strict_loads, output.splitlines())) == [x["raw"] for x in fields],
        "token decoding mismatch",
    )


def audit(lab, out, *, redecode=False):
    plan = read(out / "plan.json")
    manifest = read(lab / "role-interview/observations/manifest.json")
    stage = read(out / "stage.json")
    require(
        plan["manifest"] == digest(manifest)
        and manifest["local"]
        and manifest["backend"] == "met4l"
        and manifest["concurrency"] == 1
        and manifest["communication"] == "stdio"
        and plan["assignments"] == assignments(lab)
        and stage["anonymous"]
        and stage["sha256"] == manifest["files"]["experts"]["sha256"]
        and stage["remaining_gib"] >= 10,
        "incorrect model case or stage",
    )
    rows = []
    all_fields = []
    for i, prompt in enumerate(plan["assignments"]):
        item = read(out / (prompt["agent"] + ".json"))
        data = item["reply"]
        fields = data["transcript"]
        all_fields.extend(fields)
        require(
            item["seed"] == plan["seeds"][i]
            and item["request"] == digest(prompt)
            and item["seconds"] > 0
            and [t["field"] for t in fields] == [q["field"] for q in prompt["questions"]]
            and all(
                0 < len(t["tokens"]) <= q["limit"] for t, q in zip(fields, prompt["questions"], strict=True)
            )
            and data["output_tokens"] == sum(len(t["tokens"]) for t in fields),
            "invalid prompt transcript",
        )
        obj = {f["field"]: answer(f["field"], f["raw"].partition("\n")[0]) for f in fields}
        if prompt["task"] == "proposal":
            obj["parents"] = []
        require(canonical(obj) == data["text"], "answer drift")
        try:
            require(all(f["stop"] in ("eos", "line") for f in fields), "truncated or repeating answer")
            check(lab, prompt, obj)
            outcome = "requires semantic review"
        except (ValueError, KeyError, TypeError) as exc:
            outcome = str(exc)
        rows.append(
            dict(
                agent=prompt["agent"],
                task=prompt["task"],
                guard=outcome,
                tokens=data["output_tokens"],
                seconds=item["seconds"],
                response=digest(obj),
            )
        )
    if redecode:
        decode(manifest, all_fields)
    receipt = read(out / "token-replay.json")
    require(
        receipt
        == dict(
            decoder=sha(HERE / "local/tokenizer.py"),
            fields=digest(all_fields),
            plan=sha(out / "plan.json"),
            count=len(all_fields),
        ),
        "incorrect independent tokenizer receipt",
    )
    return dict(
        kind=PROTOCOL,
        model=manifest["model"],
        local=True,
        concurrency=1,
        campaign_credit=0,
        eligible=False,
        guards_passed=sum(r["guard"] == "requires semantic review" for r in rows),
        checked_tokens=sum(r["tokens"] for r in rows),
        calls=rows,
    )


def run(lab, out, *, timeout=7200):
    lab, out = Path(lab).resolve(), Path(out).resolve()
    require(not git(REPO, "status", "--porcelain", "--", "tools/metalswarm"), "commit model test first")
    manifest = read(lab / "role-interview/observations/manifest.json")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    model = Interview(manifest, out / "adapter.log")
    model.verify()
    plan = dict(
        engine=source_check(),
        assignments=assignments(lab),
        manifest=digest(manifest),
        eligible=False,
        seeds=[secrets.randbits(31) for _ in TITLES],
    )
    seal(out / "plan.json", plan)
    deadline = time.time() + timeout
    observations = []

    def guard(force=False):
        if time.time() >= deadline or free_gb(out) < 8:
            raise Blocked("disk or diagnostic time limit")
        if force or not observations or time.time() - observations[-1]["at"] > 20:
            check = sample(out, 0.25, pressure=False)
            observations.append(check)
            if problems(check, timing=False):
                raise Blocked("resource safety guard")

    ids = []
    try:
        with lock(MACHINE, wait=True):
            guard(True)
            seal(out / "stage.json", model.stage(out, reserve=10, heartbeat=guard))
        for n, prompt in enumerate(plan["assignments"]):
            with lock(MACHINE, wait=True):
                guard(True)
                require(
                    plan["engine"] == source_check()
                    and not git(REPO, "status", "--porcelain", "--", "tools/metalswarm"),
                    "changed diagnostic engine",
                )
                require(
                    observations[-1]["thermal"] == "nominal" and observations[-1]["available_mb"] >= 2600,
                    "not enough memory for the local decoder",
                )
                seed = plan["seeds"][n]
                start = time.monotonic()
                reply = model.generate(canonical(prompt), seed=seed, until=deadline, heartbeat=guard)
                item = dict(
                    seed=seed, request=digest(prompt), reply=reply, seconds=time.monotonic() - start
                )
                ids.extend(reply["transcript"])
                seal(out / (prompt["agent"] + ".json"), item)
                print(prompt["agent"], reply["text"][:700], flush=True)
        with lock(MACHINE, wait=True):
            model.dispose()
            decode(manifest, ids)
            seal(
                out / "token-replay.json",
                dict(
                    decoder=sha(HERE / "local/tokenizer.py"),
                    fields=digest(ids),
                    plan=sha(out / "plan.json"),
                    count=len(ids),
                ),
            )
    finally:
        model.dispose()
        seal(out / "readings.json", observations)
    verdict = audit(lab, out)
    seal(out / "analysis.json", verdict)
    return verdict
