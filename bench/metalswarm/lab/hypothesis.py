"""Whether a hypothesis may enter the laboratory. Checked before it is registered, never after."""

from __future__ import annotations

import json
import re
from pathlib import Path

import evaluator as ev
from record import HERE, ROOT, Lab, canonical, digest

import ledger  # MetalSwarm's, for its evidence checker

SCHEMA = json.loads((HERE / "HYPOTHESIS_SCHEMA.json").read_text())
DEFAULTS = {"min_cold_speedup": 0.8, "max_error_ratio": 1.5, "sustained_s": 0, "sustained_pairs": 0}
TYPES = {"object": dict, "array": list, "string": str, "integer": int, "number": (int, float), "boolean": bool}


def matches(value, schema: dict, where: str = "") -> list[str]:
    """The part of JSON Schema that HYPOTHESIS_SCHEMA.json uses, so the laboratory needs no packages."""
    at = where or "hypothesis"
    if (kind := schema.get("type")) and (not isinstance(value, TYPES[kind]) or isinstance(value, bool) and kind != "boolean"):
        return [f"{at} must be of type {kind}"]
    bad = []
    if "enum" in schema and value not in schema["enum"]:
        bad.append(f"{at} must be one of {', '.join(map(str, schema['enum']))}")
    if isinstance(value, str):
        if len(value.strip()) < schema.get("minLength", 0) or len(value) > schema.get("maxLength", 10**6):
            bad.append(f"{at} is too short or too long")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            bad.append(f"{at} does not match {schema['pattern']}")
    elif isinstance(value, (int, float)):
        if not schema.get("minimum", value) <= value <= schema.get("maximum", value):
            bad.append(f"{at} is out of range")
    elif isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            bad.append(f"{at} needs at least {schema['minItems']} items")
        for i, x in enumerate(value):
            bad += matches(x, schema.get("items", {}), f"{at}[{i}]")
    elif isinstance(value, dict):
        known = schema.get("properties", {})
        bad += [f"{at} is missing {k}" for k in schema.get("required", []) if k not in value]
        if schema.get("additionalProperties", True) is False:
            bad += [f"{at} has unknown field {k}" for k in value if k not in known]
        for k, x in value.items():
            bad += matches(x, known.get(k, {}), f"{where}.{k}" if where else k)
    return bad


def agents() -> dict[str, dict]:
    data = json.loads((HERE / "AGENT_REGISTRY.json").read_text())
    return {a["id"]: {**a, "division": d["id"]} for d in data["divisions"] for a in d["agents"]}


def complete(spec: dict) -> dict:
    """The acceptance rule with every default written out."""
    k = spec["experiment"].get("workload", {}).get("k", 1)
    return {**DEFAULTS, "max_error": float(k), **spec["accept"]}


def plain(source: bytes) -> str:
    """A source without comments and spacing."""
    return re.sub(r"\s+", "", re.sub(r"//[^\n]*|/\*.*?\*/", " ", source.decode(errors="replace"), flags=re.S))


def fingerprint(spec: dict, sources: dict[str, bytes]) -> str:
    """What is physically compared. Two hypotheses with the same fingerprint are the same experiment. The
    director also compares compiled code, which sees through renamed variables."""
    x = {k: v for k, v in spec["experiment"].items() if k not in ("baseline", "candidate")}
    return digest(canonical({"experiment": x, "sources": {k: digest(plain(v)) for k, v in sources.items()}}))


def located(name: str, base: Path) -> Path:
    """Protected baselines are always this laboratory's own. Everything else belongs to the pack."""
    return (HERE if name.startswith("baselines/") else base) / name


def version(spec: dict, files: dict[str, bytes]) -> str:
    """Names a claim together with the exact sources it is about."""
    return digest(canonical({"spec": spec, "sources": {arm: digest(data) for arm, data in files.items()}}))


def sources(spec: dict, base: Path = HERE) -> dict[str, bytes]:
    x = spec["experiment"]
    return {arm: located(x[arm], base).read_bytes() for arm in ev.ARMS} if x["runner"] == "kernel" else {}


def check(spec: dict, lab: Lab, base: Path = HERE, root: Path = ROOT) -> list[str]:
    """Every reason to refuse registration. `base` holds candidates, `root` holds the quoted files."""
    if bad := matches(spec, SCHEMA):
        return bad
    if spec["agent"] not in agents():
        bad.append(f"{spec['agent']} is not in AGENT_REGISTRY.json")
    for item in spec["evidence"]:
        if item["kind"] == "journal":
            lab.journal.refresh()
            n = item.get("event", -1)
            if not 0 <= n < len(lab.journal.events) or item["quote"] not in json.dumps(lab.journal.events[n], ensure_ascii=False):
                bad.append(f"journal event {n} does not hold the quote")
        else:
            bad += ledger.check_evidence({k: v for k, v in item.items() if k != "event"}, root)
    if all(i["kind"] == "web" and not i.get("opened") for i in spec["evidence"]):
        bad.append("unopened web pages cannot support a hypothesis alone")
    x, need = spec["experiment"], {"kernel": ("workload", "baseline", "candidate"), "program": ("program", "arms", "expected_work"),
                                   "population": ("task", "learners", "steps", "arms"), "breakout": ("campaign",), "sweep": ("points", "seconds")}
    bad += [f"experiment.{k} is needed by runner {x['runner']}" for k in need[x["runner"]] if k not in x]
    if bad:
        return bad
    if x["runner"] == "kernel":
        files = {arm: Path(x[arm]) for arm in ev.ARMS}
        for arm, f in files.items():
            if f.is_absolute() or ".." in f.parts or not located(x[arm], base).is_file():
                bad.append(f"experiment.{arm}: no such file {f}")
        if not bad:
            if files["candidate"].parts[:2] != ("candidates", spec["id"]):
                bad.append(f"the candidate must be in candidates/{spec['id']}/")
            if files["baseline"].parts[0] not in ("baselines", "candidates"):
                bad.append("the baseline must be protected or an earlier candidate. The director runs it only where that candidate is verified")
            bad += [f"candidate {b}" for b in ev.scan_source((base / files["candidate"]).read_text())]
        w = x["workload"]
        if w["op"] == "gemm" and not {"m", "n"} <= w.keys():
            bad.append("a matrix product needs m, k and n")
        elif sum(ev.sizes(w, 1)) * 4 > ev.MOST_BYTES / 8:
            bad.append("the workload is too large for a kernel experiment")
        if spec["accept"]["blocks"] < 3:
            bad.append("a kernel needs at least 3 blocks per launch")
    a = complete(spec)
    if a["max_error"] > x.get("workload", {}).get("k", 1):
        bad.append("accept.max_error may not exceed k, the textbook bound")
    if a["sustained_pairs"] and a["sustained_s"] < 1:
        bad.append("sustained pairs need accept.sustained_s of at least 1")
    if x["runner"] != "program" and "clock" in x or x.get("program") == "memory" and x.get("clock", "wall") != "wall":
        bad.append("only Metal programs have a GPU clock")
    if x["runner"] == "program":
        for arm in ev.ARMS:
            args = x["arms"].get(arm)
            if not isinstance(args, str) or not re.fullmatch(r"[a-z]+=[a-z0-9_]+( [a-z]+=[a-z0-9_]+)*", args):
                bad.append(f"experiment.arms.{arm} must be a list like 'mode=serial threads=64'")
            elif x["program"] in ("memory", "gpu_memory"):
                v = dict(p.split("=") for p in args.split())
                if not (v.get("bytes", "").isdigit() and v.get("passes", "").isdigit()) or int(v["bytes"]) * int(v["passes"]) != x["expected_work"] or int(v["bytes"]) > 2**30:
                    bad.append(f"experiment.arms.{arm} does not move expected_work bytes, or needs more than 1 GiB")
    if x["runner"] == "sweep" and spec["mode"] != "exploratory":
        bad.append("a sweep only explores")
    if not bad:
        old = [r["status"] for r in lab.rows("select status from standing where hypothesis=? and status not in ('registered','blocked')", spec["id"])]
        if old and lab.one("select version from hypotheses where id=?", spec["id"])["version"] != version(spec, sources(spec, base)):
            bad.append(f"{spec['id']} is already {old[0]}. A changed claim needs a new id and `follows`")
        mark = fingerprint(spec, sources(spec, base))
        for e in lab.journal.of("registered", fingerprint=mark):
            other = e["spec"]["id"]
            decided = lab.one("select status, site from standing where hypothesis=? and status in ('supported','verified','refuted')", other)
            if other != spec["id"] and decided and spec.get("follows", {}).get("id") != other:
                bad.append(f"{other} already tested this and is {decided['status']} on {decided['site']}")
    return bad


def register(spec: dict, lab: Lab, base: Path = HERE, root: Path = ROOT, note: str = "") -> dict:
    """Write a hypothesis into the journal, with its sources in the store. From here on it cannot change."""
    if bad := check(spec, lab, base, root):
        raise ValueError("\n".join(bad))
    files = sources(spec, base)
    keys = {arm: lab.store.put(data) for arm, data in files.items()}
    name = version(spec, files)
    if known := lab.journal.of("registered", version=name):
        return known[0]
    return lab.add("registered", spec=spec, sources=keys, version=name, fingerprint=fingerprint(spec, files),
                   division=agents()[spec["agent"]]["division"], accept=complete(spec), **({"note": note} if note else {}))
