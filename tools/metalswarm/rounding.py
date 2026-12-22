"""Explain the three stored CPU divergences. Never linked into a scorer."""

from __future__ import annotations

import configparser
import re
import struct
import subprocess
from fractions import Fraction
from pathlib import Path

from .collision import fields, verify_traces
from .common import PIN, read, require, sha
from .workspace import verify_manifest


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def recover_x(velocity, speed):
    """Reproduce the wall correction with one or two single-precision roundings.

    All three witnesses start on the wall, reflect off the paddle, then advance by
    one negative horizontal velocity. The final frame corrects a negative x
    before advancing by the same velocity again.
    """
    require(f32(velocity) == velocity and velocity < 0 and 0 < speed < 10000, "unexpected wall state")
    factor = f32(f32(speed) * f32(1.1))
    dt = f32(1 / 60)
    product = Fraction(factor) * Fraction(dt)
    fused = product + Fraction(velocity)
    # Avoid assuming that the wider intermediate can represent these sums.
    require(all(Fraction(float(value)) == value for value in (product, fused)), "inexact intermediate")
    rounded = f32(float(product))
    split_before = f32(velocity + rounded)
    fused_before = f32(float(fused))
    frozen = f32(split_before + velocity)
    direct = f32(fused_before + velocity)

    def bits(v):
        return struct.unpack("<I", struct.pack("<f", v))[0]

    return dict(
        velocity=velocity,
        factor=factor,
        tick_rate=dt,
        rounded_offset=rounded,
        split_position=split_before,
        fused_position=fused_before,
        frozen=frozen,
        direct=direct,
        ulp_separation=abs(bits(frozen) - bits(direct)),
    )


# These offsets document the two specific local objects. Never generalize to
# other compiler versions or use this check to select an implementation.
FROZEN = {
    0x1568: "ldr s2, [x8, #0x34]",
    0x156C: "mov w9, #0xcccd",
    0x1570: "movk w9, #0x3f8c, lsl #16",
    0x1574: "fmov s0, w9",
    0x157C: "fmul s0, s2, s0",
    0x1580: "mov w7, #0x8889",
    0x1584: "movk w7, #0x3c88, lsl #16",
    0x1588: "fmov s2, w7",
    0x158C: "fmul s13, s0, s2",
    0x1A48: "fadd s2, s13, s11",
    0x1A4C: "fcmp s11, #0.0",
    0x1A50: "fcsel s2, s2, s11, mi",
    0x1A6C: "str s11, [x22, #0x5c]",
}
RETIRED = {
    0x1C84: "mov w9, #0x8889",
    0x1C88: "movk w9, #0x3c88, lsl #16",
    0x1C8C: "fmov s3, w9",
    0x1CA8: "ldr s1, [x8, #0x34]",
    0x1CAC: "mov w8, #0xcccd",
    0x1CB0: "movk w8, #0x3f8c, lsl #16",
    0x1CB4: "fmov s0, w8",
    0x1CBC: "fmul s1, s1, s0",
    0x1CC0: "fmul s0, s1, s3",
    0x1CC4: "ldr s4, [x0, #0x5c]",
    0x1CC8: "fmadd s1, s1, s3, s4",
    0x1CCC: "fcmp s4, #0.0",
    0x1CD0: "fcsel s1, s1, s4, mi",
    0x1CEC: "str s4, [x0, #0x5c]",
}


def instructions(obj, symbol, expected):
    assembly = subprocess.check_output(["/usr/bin/otool", "-tvV", obj], text=True, timeout=30)
    require(symbol + ":" in assembly, "missing archived function " + symbol)
    body = assembly.split(symbol + ":", 1)[1].strip().splitlines()
    found = {}
    for row in body:
        if not row or row.endswith(":"):
            break
        match = re.match(r"^([0-9a-f]+)\s+(.+)$", row)
        if match and int(match[1], 16) in expected:
            found[int(match[1], 16)] = " ".join(match[2].split())
    require(found == expected, "the archived compiler output differs for " + symbol)
    return dict(
        sha256=sha(obj),
        symbol=symbol,
        instructions={hex(offset): text for offset, text in sorted(found.items())},
    )


def verify_third(root):
    """The remaining queue comparison revealed a third policy with a different raw score."""
    target = root / "disagreements/score-trace"
    source = root / "disagreements/trace"
    plan = read(target / "plan.json")
    old = read(root / "repair/disqualification.json")
    pair = [row for row in old["records"] if row["seed"] == plan["seed"]]
    require(
        [r["position"] for r in pair] == [280, 281]
        and pair[0]["differences"] == pair[1]["differences"]
        and all(r["policy"] == plan["policy"] for r in pair)
        and plan["prior"] == sha(root / "repair/disqualification.json")
        and plan["source"] == sha(source / "trace.c")
        and plan["eligible"] is False,
        "new collision plan drift",
    )
    (example,) = pair[0]["differences"]
    require(example["lane"] == plan["lane"], "incorrect scoring discrepancy lane")
    expected = (target / "frozen.dat").read_bytes()
    records = {}
    for name in ("frozen", "direct", "policy", "both"):
        raw = (target / (name + ".dat")).read_bytes()
        game = example["archived" if name in ("direct", "both") else "frozen"]
        require(
            len(raw) == game["decisions"] * 588 and sha(source / name) == plan["builds"][name],
            "third trace length or binary differs",
        )
        log = struct.unpack_from("<5f", raw, len(raw) - 28)
        terminal = struct.unpack_from("<f", raw, len(raw) - 4)[0]
        require(
            log[1] == game["score"] and log[3] == game["frames"] and log[4] == terminal == 1,
            "third trace final reward or length changed",
        )
        records[name] = dict(
            steps=len(raw) // 588, hash=sha(target / (name + ".dat")), differences=fields(expected, raw)
        )
    require(
        records == read(target / "analysis.json")
        and records["frozen"] == records["policy"]
        and records["both"] == records["direct"]
        and records["direct"]["differences"][0]["entry"] == "ball_x",
        "third physics attribution changed",
    )
    return dict(lane=plan["lane"], seed=plan["seed"], policy=plan["policy"], paths=records)


def explain(root):
    root = Path(root).expanduser().resolve()
    study = root / "replication30"
    ref = read(study / "build/reference.json")
    original = verify_manifest(ref, full=True)
    require(ref["revision"] == PIN, "incorrect physics build")
    frozen = original / "bench/cross-platform/build/breakout_ref_fma.o"
    direct = study / "packed/release.o"
    paths = verify_traces(root, read(root / "additional-exports/plan.json"), ref)
    paths["280"] = verify_third(root)
    config = configparser.ConfigParser(interpolation=None)
    inputs = original / "bench/cross-platform/reference/pufferlib"
    config.read(inputs / "config/breakout.ini")
    speed = config.getfloat("env", "max_ball_speed")
    source = inputs / "ocean/breakout/breakout.cu"
    text = source.read_text()
    require(
        config.getint("env", "frameskip") == 3
        and speed == 448
        and all(
            t in text
            for t in (
                "#define TICK_RATE (1.0f / 60.0f)",
                "float offset = d_bcfg.max_ball_speed * 1.1f * TICK_RATE;",
                "env->ball_x += offset;",
                "env->ball_x += env->ball_vx;",
            )
        ),
        "different reference wall rule",
    )
    examples = []
    for key, item in paths.items():
        first = item["paths"]["direct"]["differences"][0]
        step = first["step"]
        trace_file = (
            root / "disagreements/score-trace/frozen.dat"
            if key == "280"
            else root / "disagreements/trace" / (key + "-frozen.dat")
        )
        data = trace_file.read_bytes()
        prev = struct.unpack_from("<8f5i5I", data, (step - 1) * 588 + 488)
        end = struct.unpack_from("<8f5i5I", data, step * 588 + 488)
        require(
            step > 0
            and prev[2] == 0
            and prev[4] > 0
            and end[4] < 0
            and end[10] == prev[10] + 1
            and end[12] == prev[12] + 3,
            "expected a three-frame paddle collision",
        )
        predicted = recover_x(end[4], speed)
        require(
            predicted["frozen"] == first["frozen"] == end[2]
            and predicted["direct"] == first["challenger"]
            and predicted["ulp_separation"] > 0,
            "arithmetic does not explain this witness",
        )
        examples.append(
            dict(
                position=int(key),
                seed=item["seed"],
                lane=item["lane"],
                decision_index=step,
                changes=item["paths"]["direct"]["differences"],
                **predicted,
            )
        )
    return dict(
        kind="Frozen vs withdrawn CPU object, local diagnostic only",
        eligible=False,
        reference=PIN,
        source_sha256=sha(source),
        examples=examples,
        frozen=instructions(frozen, "_bref_step_all", FROZEN),
        retired=instructions(direct, "_gpu_breakout_step_frame", RETIRED),
    )
