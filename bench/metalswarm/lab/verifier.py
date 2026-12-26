"""The second opinion. Written apart from evaluator.py and rules.py so that a mistake in either
has to be made twice before a false claim survives.

audit()      recomputes a verdict from the raw artifacts, with a different estimator and a
             randomization test in place of Student's t, and checks the seed commitment
replicate()  rebuilds both arms from the stored sources and measures them again on new seeds: one
             process alive at a time, whole runs instead of interleaved blocks, inputs from
             Python's generator, and answers checked with exactly rounded sums

Shared with the evaluator on purpose: the compiler call, the sandbox and the C host programs. A fault
in those is not caught here. The planted cheats in tests/ exist for that reason.
"""

from __future__ import annotations

import array
import hashlib
import hmac
import json
import math
import mmap
import random
import secrets
import statistics as st
import struct
import tempfile
import time
from pathlib import Path

import adapters
import evaluator as ev

CONFIRMED, FAILED, UNCLEAR = "confirmed", "not confirmed", "inconclusive"
FLIPS = 20_000
LEVEL = 0.05
SAMPLES = 12  # outputs checked with exact arithmetic after every batch


def flip_test(values: list[float], rng: random.Random) -> float:
    """Chance that random signs give a mean at least this large, if the values are symmetric about zero."""
    n, total = len(values), sum(values)
    if n <= 14:
        hits = sum(sum(v if mask >> i & 1 else -v for i, v in enumerate(values)) >= total - 1e-12 for mask in range(2**n))
        return hits / 2**n
    hits = sum(sum(v if rng.random() < 0.5 else -v for v in values) >= total - 1e-12 for _ in range(FLIPS))
    return (hits + 1) / (FLIPS + 1)


def interval(values: list[float], rng: random.Random) -> tuple[float, float]:
    """The shifts a randomization test at LEVEL does not reject, one-sided at each end."""
    def edge(sign: int) -> float:
        v = [sign * x for x in values]
        low, high = min(v) - 1e-9, st.fmean(v)
        for _ in range(25):  # the largest shift that is still rejected
            mid = (low + high) / 2
            low, high = (mid, high) if flip_test([x - mid for x in v], random.Random(7)) <= LEVEL else (low, mid)
        return sign * low

    return edge(1), edge(-1)


def reanalyse(rows: list[dict], accept: dict) -> dict:
    """Speedup from raw rows: log ratio of the arms' median batch times, one value per launch. The least time
    of any empty request is taken out of both. A launch where that is over half of an arm's time is not used."""
    clean, values, idle = [], [], sorted([ns for r in rows for ns in r.get("empty") or []] or [0])[0]
    for r in rows:
        if r["contaminated"] or r["fault"]:
            continue
        slow, fast = (st.median(b[i] for b in r["warm"]) for i in (0, 1))
        if 2 * idle <= min(slow, fast):
            clean.append(r)
            values.append(math.log((slow - idle) / (fast - idle)))
    if len(clean) < max(5, math.ceil(0.75 * accept["launches"])):
        return {"clean": len(clean)}
    rng = random.Random(1)
    low, high = interval(values, rng)
    return {"clean": len(values), "speedup": math.exp(st.fmean(values)), "low": math.exp(low), "high": math.exp(high),
            "p": flip_test([v - math.log(accept["min_speedup"]) for v in values], rng)}


def audit(plan: dict, rows: list[dict], verdict: dict) -> list[str]:
    """Reasons not to believe a recorded verdict."""
    bad, accept = [], plan["accept"]
    secret = verdict["secret"]
    if hashlib.sha256(bytes.fromhex(secret)).hexdigest() != plan["commitment"]:
        bad.append("the revealed seed does not match its commitment")
    if [r["launch"] for r in rows] != list(range(len(rows))):
        bad.append("launches are missing or out of order")
    for r in rows:
        seed = hmac.new(bytes.fromhex(secret), f"launch {r['launch']}".encode(), hashlib.sha256).digest()
        if r["order"] != random.Random(seed).sample(["baseline", "candidate"], 2):
            bad.append(f"launch {r['launch']} did not run in the order its seed gives")
    said, now = verdict["verdict"], reanalyse(rows, accept)
    faults = [r for r in rows if r["fault"]]
    if said == "supported":
        if len(rows) < accept["launches"]:
            bad.append(f"stopped after {len(rows)} of {accept['launches']} launches")
        if faults:
            bad.append("the candidate failed in some launches")
        if any(e and e["candidate"]["worst"] > accept["max_error"] for e in (r["errors"] for r in rows)):
            bad.append("an output was outside the error limit")
        if "p" not in now or now["low"] <= accept["min_speedup"] * 0.995:
            bad.append(f"the raw rows give at least {now.get('low', 0):.4g}, not above {accept['min_speedup']:g}")
    elif said == "refuted" and "at most" in verdict["reason"] and "p" in now and now["low"] > accept["min_speedup"]:
        bad.append(f"the raw rows support the speedup: at least {now['low']:.4g}")
    return bad


# Replication

class Kernel:
    """One arm in one process, with inputs and expected answers made here."""

    def __init__(self, bench: ev.Bench, arm: str, passes: int):
        self.w, self.passes = bench.x["workload"], passes
        self.dot = self.w["op"] == "dot"
        self.na, self.nb, self.nc = ev.sizes(self.w, passes)
        self.path = bench.work / f"verify-{arm}"
        self.path.unlink(missing_ok=True)  # new physical pages for every launch
        with self.path.open("wb") as f:
            f.truncate(4 * (self.na + self.nb + self.nc))
        with self.path.open("r+b") as f:
            self.map = mmap.mmap(f.fileno(), 0)
        self.p = ev.Process(arm, [*ev.sandbox(bench.state, bench.work), bench.exe[arm], self.path, self.w["pool"], passes], bench.work)

    def ask(self, pool: array.array, rng: random.Random) -> None:
        """New inputs, cut from a long table of normal deviates at a random place, and empty outputs."""
        n = self.na + self.nb
        start = rng.randrange(len(pool) - n + 1)
        self.x = pool[start : start + n]
        self.map[: 4 * n] = self.x.tobytes()
        self.map[4 * n :] = b"\xff" * (4 * self.nc)

    def errors(self, rng: random.Random) -> list[float]:
        """Errors of random outputs of the batch that just ran. fsum rounds the exact sum of exact products once."""
        w, k, found = self.w, self.w["k"], []
        for _ in range(SAMPLES):
            i = rng.randrange(self.nc)
            got = struct.unpack_from("f", self.map, 4 * (self.na + self.nb + i))[0]
            if self.dot:
                p, q = divmod(i, w["pool"])
                terms = [self.x[q * k + r] * self.x[self.na + 16 * p + r] for r in range(k)]
            else:
                call, at = divmod(i, w["m"] * w["n"])
                p, q = divmod(call, w["pool"])
                row, col = divmod(at, w["n"])
                a, b = (q * w["m"] + row) * k, self.na + p * w["n"] + col
                terms = [self.x[a + r] * self.x[b + r * w["n"]] for r in range(k)]
            e = abs(got - math.fsum(terms)) / (2.0**-24 * math.fsum(map(abs, terms)))
            found.append(e if e < 1e30 else 1e30)
        return found


def measure(bench, arm: str, passes: int, batches: int, pool, rng) -> tuple[float, list[float]]:
    """Median ns per batch for one arm alone, on the raw monotonic clock, and errors from every batch, the
    timed ones included."""
    clock, times, errors = time.CLOCK_MONOTONIC_RAW, [], []
    if bench.kernel:
        k = Kernel(bench, arm, passes)
        try:
            for i in range(batches + 1):
                k.ask(pool, rng)
                t = time.clock_gettime_ns(clock)
                k.p.run(f"passes={passes}")
                t = time.clock_gettime_ns(clock) - t
                errors += k.errors(rng)
                if i:
                    times.append(t)
        finally:
            k.p.close()
        return st.median(times), errors
    p, args = bench.start(arm), bench.args(arm, passes)
    try:
        for i in range(batches + 1):
            t = time.clock_gettime_ns(clock)
            ns, reply = p.run(args)
            wall = time.clock_gettime_ns(clock) - t
            bench.check(arm, args, passes, reply, {}, rng)
            if i:
                key = bench.x.get("clock", "wall")
                times.append(wall if key == "wall" else reply[key])
    finally:
        p.close()
    return st.median(times), errors


def idle_times(bench, count: int) -> list[int]:
    """What asking for nothing costs, from a process that does nothing else and rests between requests."""
    if bench.kernel:
        bench.fresh_memory()  # the process needs its file, although it will never be asked to use it
    p, clock, times = bench.start("baseline"), time.CLOCK_MONOTONIC_RAW, []
    try:
        for _ in range(count):
            time.sleep(0.004)  # about as long as a process waits for its next batch
            t = time.clock_gettime_ns(clock)
            p.ping()
            times.append(time.clock_gettime_ns(clock) - t)
    finally:
        p.close()
    return times


def replicate(plan: dict, sources: dict[str, bytes], state: Path) -> dict:
    """An independent measurement of a supported claim. One test at 5%, fixed in advance."""
    accept, rng = plan["accept"], random.Random(secrets.randbits(128))
    rows, worst, squares = [], {"baseline": 0.0, "candidate": 0.0}, {"baseline": [], "candidate": []}
    with tempfile.TemporaryDirectory(prefix="lab-verify-") as temp:
        bench = adapters.bench(plan, sources, state, Path(temp))
        if getattr(bench, "whole", False):  # already whole processes with exact digests: repeat them on new seeds
            secret = secrets.token_hex(32)
            rows = [bench.launch(secret, i) for i in range(accept["launches"])]
            if faults := [r["fault"] for r in rows if r["fault"]]:
                return {"verdict": FAILED, "reason": f"replication: {faults[0]}", "numbers": {}, "rows": rows}
        pool = array.array("f", (rng.gauss(0, 0.5) for _ in range(2 * sum(ev.sizes(bench.x["workload"], plan["passes"])[:2])))) if bench.kernel else None
        for i in range(0 if rows else accept["launches"]):
            watch, order, ns, empty = ev.Watch(), rng.sample([*ev.ARMS, "empty"], 3), {}, []
            for arm in order:
                if arm == "empty":
                    if bench.x.get("clock", "wall") == "wall":
                        empty = idle_times(bench, accept["blocks"])
                    continue
                try:
                    ns[arm], errors = measure(bench, arm, plan["passes"], accept["blocks"], pool, rng)
                except ev.Fault as x:
                    if not bench.kernel or x.arm == "baseline":
                        raise ev.Refuse(f"{x}. The repeat settles nothing") from None
                    return {"verdict": FAILED, "reason": f"replication: {x}", "numbers": {"launches": i}, "rows": rows}
                if errors:
                    worst[arm] = max(worst[arm], *errors)
                    squares[arm] += [e * e for e in errors]
            seen = watch.end(uses_gpu=not bench.kernel and bench.x["program"] != "memory")
            rows.append({"launch": i, "order": order, "warm": [[ns["baseline"], ns["candidate"]]], "empty": empty, "fault": None, "errors": None, **seen})
    now = reanalyse(rows, accept)
    numbers = {**now, "min_speedup": accept["min_speedup"], "worst_error": worst if bench.kernel else None}
    if bench.kernel:
        rms = {a: math.sqrt(st.fmean(v)) for a, v in squares.items()}
        numbers["error_ratio"] = max(rms["candidate"], 1e-3) / max(rms["baseline"], 1e-3)
        if worst["candidate"] > accept["max_error"] or numbers["error_ratio"] > accept["max_error_ratio"]:
            return {"verdict": FAILED, "reason": "accuracy failed against exactly rounded sums", "numbers": numbers, "rows": rows}
    if "p" not in now:
        return {"verdict": UNCLEAR, "reason": f"only {now['clean']} undisturbed launches", "numbers": numbers, "rows": rows}
    if now["p"] <= LEVEL and now["low"] > accept["min_speedup"]:
        return {"verdict": CONFIRMED, "reason": f"{now['speedup']:.4g} times as fast on new seeds, at least {now['low']:.4g}", "numbers": numbers, "rows": rows}
    if now["high"] < accept["min_speedup"]:
        return {"verdict": FAILED, "reason": f"at most {now['high']:.4g} times as fast on new seeds", "numbers": numbers, "rows": rows}
    return {"verdict": UNCLEAR, "reason": f"between {now['low']:.4g} and {now['high']:.4g} times as fast on new seeds", "numbers": numbers, "rows": rows}


def main() -> int:
    """verifier.py PLAN_JSON VERDICT_JSON ROWS_JSON SOURCES_DIR STATE_DIR: a separate process, so the evaluator's memory is out of reach."""
    import sys

    plan, verdict, rows, sources, state = sys.argv[1:]
    plan, verdict, rows = (json.loads(Path(p).read_text()) for p in (plan, verdict, rows))
    if ev.require_lock() != plan["evaluator"]:
        raise SystemExit("the evaluator changed since this experiment was frozen")
    bad = audit(plan, rows, verdict)
    result = {"audit": bad}
    if verdict["verdict"] == "supported" and not bad:
        code = {arm: (Path(sources) / arm).read_bytes() for arm in ev.ARMS if (Path(sources) / arm).exists()}
        result["replication"] = replicate(plan, code, Path(state))
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
