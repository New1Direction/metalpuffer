#!/usr/bin/env python3
"""Summarize bench/bench.sh output: median Total SPS and learning metrics per (build, config).

Usage: python3 bench/summarize.py OUTDIR [--base NAME] [--md]
  --base NAME  also print each build's median SPS change against build NAME
  --md         print a Markdown table instead of plain text
"""
import gzip
import json
import re
import statistics
import sys
from collections.abc import Iterable
from pathlib import Path

FINAL_RE = re.compile(r"\[metalpuffer\] Finished .*?Total SPS=(\d+)")
RET_RE = re.compile(r"final_ep_return=([-\d.]+) \(peak=([-\d.]+)\)")
ELO_RE = re.compile(r"Elo=(-?\d+)")
TRAINED_RE = re.compile(r"Trained SPS=(\d+)")
SHADER_RE = re.compile(r"Shaders: ([^\n|]+)")
METRIC_RE = re.compile(r"\| ([a-z_][a-z0-9_]*)=([-\d.]+)")
SKIP_METRICS = {"final_ep_return", "ep_len", "approx_kl", "time", "steps"}


def parse_out(path: Path) -> dict:
    text = path.read_text(errors="replace")
    final = [ln for ln in text.splitlines() if "[metalpuffer] Finished" in ln]
    row = {"sps": None, "ret": None, "peak": None, "elo": None, "trained_sps": None, "metrics": {}}
    shader = SHADER_RE.search(text)
    row["shader"] = shader.group(1).strip() if shader else "?"
    if not final:
        return row
    line = final[-1]
    m = FINAL_RE.search(line)
    row["sps"] = int(m.group(1)) if m else None
    m = RET_RE.search(line)
    if m:
        row["ret"], row["peak"] = float(m.group(1)), float(m.group(2))
    m = ELO_RE.search(line)
    row["elo"] = int(m.group(1)) if m else None
    m = TRAINED_RE.search(line)
    row["trained_sps"] = int(m.group(1)) if m else None
    for key, val in METRIC_RE.findall(line):
        if key not in SKIP_METRICS:
            row["metrics"][key] = float(val)
    return row


def parse_jsonl(path: Path) -> tuple[dict | None, float | None, float | None]:
    """Return (last record, SPS over the first second, SPS after the first second)."""
    if not path.exists():
        return None, None, None
    recs = []
    with gzip.open(path, "rt") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                try:
                    recs.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue
    if not recs:
        return None, None, None
    last = recs[-1]
    first_s = next((r for r in recs if r["elapsed_s"] >= 1.0), None)
    if first_s is None or last["elapsed_s"] - first_s["elapsed_s"] < 1e-6:
        return last, None, None
    sps_first = first_s["steps"] / first_s["elapsed_s"]
    sps_rest = (last["steps"] - first_s["steps"]) / (last["elapsed_s"] - first_s["elapsed_s"])
    return last, sps_first, sps_rest


def med(vals: Iterable[float | None]) -> float | None:
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def fmt(v: float | None, nd: int = 2, scale: float = 1.0) -> str:
    return "-" if v is None else f"{v / scale:.{nd}f}"


def collect(outdir: str) -> dict[tuple[str, str], list[dict]]:
    groups = {}
    for out in sorted(Path(outdir).glob("*.out")):
        name, cfg, idx = out.stem.rsplit("_", 2)
        row = parse_out(out)
        last, sps_first, sps_rest = parse_jsonl(out.with_suffix(".jsonl.gz"))
        row["sync_ms"] = last.get("sync_ms") if last else None
        row["trained_json"] = last.get("trained_sps") if last else None
        row["sps_first"], row["sps_rest"] = sps_first, sps_rest
        gpu = out.with_suffix(".gpu")
        parts = gpu.read_text().split() if gpu.exists() else []
        row["gpu_before"] = parts[0] if parts else "?"
        row["other_gpu"] = parts[1] if len(parts) > 1 else "?"
        row["run"] = int(idx)
        groups.setdefault((name, cfg), []).append(row)
    return groups


def main() -> int:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return 2
    base = None
    if "--base" in args:
        base = args[args.index("--base") + 1]
    md = "--md" in args
    outdir = args[0]
    groups = collect(outdir)
    medians = {k: med(r["sps"] for r in rows) for k, rows in groups.items()}
    head = ["build", "cfg", "n", "median SPS (M)", "runs (M)", "trained SPS (M)", "1st s (M)", "after 1 s (M)",
            "sync_ms", "return", "Elo", "metrics", "other GPU % during", "shaders"]
    lines = []
    for (name, cfg), rows in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        rows.sort(key=lambda r: r["run"])
        metric_keys = sorted({k for r in rows for k in r["metrics"]})
        metrics = ", ".join(f"{k}={med(r['metrics'].get(k) for r in rows):.3f}" for k in metric_keys)
        trained = med((r["trained_sps"] or r["trained_json"]) for r in rows)
        cells = [name, cfg, str(len(rows)), fmt(medians[(name, cfg)], 2, 1e6),
                 " ".join(fmt(r["sps"], 2, 1e6) for r in rows), fmt(trained, 2, 1e6),
                 fmt(med(r["sps_first"] for r in rows), 2, 1e6), fmt(med(r["sps_rest"] for r in rows), 2, 1e6),
                 fmt(med(r["sync_ms"] for r in rows), 3), fmt(med(r["ret"] for r in rows), 3),
                 fmt(med(r["elo"] for r in rows), 0), metrics or "-",
                 " ".join(r["other_gpu"] for r in rows), rows[0]["shader"]]
        base_med = medians.get((base, cfg)) if base else None
        this_med = medians[(name, cfg)]
        if name != base and base_med and this_med:
            cells[3] += f" ({(this_med / base_med - 1) * 100:+.1f}%)"
        lines.append(cells)
    if md:
        print("| " + " | ".join(head) + " |")
        print("|" + "---|" * len(head))
        for c in lines:
            print("| " + " | ".join(c) + " |")
    else:
        for c in lines:
            print("  ".join(f"{h}={v}" for h, v in zip(head, c)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
