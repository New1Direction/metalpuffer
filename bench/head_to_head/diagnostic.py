"""Two sequential minibatches, four MinGRU layers, same tensors for both engines."""

from __future__ import annotations

import argparse
import gzip
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from common import CONFIG, HERE, ROOT, BUILD, dump, sha, require
from design import P, cmd, job
from evaluate import convert_matched

H = 32
B = 64
T = 32
D = 118
N = D * H + 4 * H + 4 * 3 * H * H
# Synthetic diagnostic only. This bound applies to the entire vector, including
# both consecutive updates. It is not the numerical/learning equivalence test.
RELATIVE_LIMIT = 0.005


def make_batch():
    # First half of the held-out inference challenge. Test both signs of
    # clipping, value clipping, rewards >1 and hidden-state resets mid-horizon.
    block = struct.Struct(f"<{B * D + B}f")
    obs, term, act, prev_lp, values, rewards = [], [], [], [], [], []
    raw = gzip.decompress((CONFIG / "inference.gz").read_bytes())
    for t in range(T):
        row = block.unpack_from(raw, t * block.size)
        obs.extend(row[: B * D])
        term.extend(row[B * D :])
        for b in range(B):
            i = t * B + b
            act.append((t + 2 * b) % 3)
            prev_lp.append(-3.9 if i % 13 == 1 else -1.09375 + (i % 7 - 3) * 0.1)
            values.append(-6.5 if i % 41 == 8 else (i % 17 - 8) / 10)
            rewards.append(
                0
                if not t
                else (7 if (i * 5 + t) % 11 == 0 else (-2 if i % 23 == 0 else 0))
            )
    items = obs + act + prev_lp + values + rewards + term
    return struct.pack(f"<{len(items)}f", *items)


def vector(p):
    arr = struct.unpack(f"<{N}f", p.read_bytes())
    require(all(math.isfinite(v) for v in arr), "nonfinite vector")
    return arr


def difference(reference, actual, initial):
    delta = [a - r for a, r in zip(actual, reference, strict=True)]
    energy = sum((x - y) ** 2 for x, y in zip(reference, initial, strict=True))
    return dict(
        n=N,
        max_abs=max(map(abs, delta)),
        mean_abs=sum(map(abs, delta)) / N,
        rms=math.sqrt(sum(x * x for x in delta) / N),
        relative_l2=math.sqrt(sum(x * x for x in delta) / energy),
    )


def mp(work):
    j = job("metal", "development", "A", P["development"][-1])
    j["config"].update(envs=B)
    j["steps"] = B * T
    args, cwd = cmd(j, work)
    args[0] = BUILD / "update_metal"
    args[args.index("--minibatches") + 1] = "2"
    env = dict(
        os.environ,
        H2H_UPDATE=str(work),
        MP_NO_PSO_CACHE="1",
        H2H_LIBM=str(BUILD / "libm.bin"),
    )
    for k in ("H2H_PIPE", "H2H_ACK", "H2H_BOUNDARIES", "MP_PROFILE_KERNELS"):
        env.pop(k, None)
    proc = subprocess.run(
        args, cwd=cwd, env=env, text=True, capture_output=True, timeout=90
    )
    require(
        proc.returncode == 0
        and "NaNs=NO" in (proc.stdout + proc.stderr).replace(" ", ""),
        proc.stdout[-1000:] + proc.stderr[-700:],
    )
    for fn in ("before", "after"):
        mpw = work / f"{fn}.mpw"
        subprocess.run(
            [ROOT / "metalpuffer", "--convert", work / f"{fn}.ck", mpw],
            check=True,
            cwd=ROOT,
            capture_output=True,
        )
        (work / f"{fn}.f32").write_bytes(convert_matched(mpw, H, 4))


def cuda(work):
    j = job("cuda", "development", "A", P["development"][-1])
    j["config"].update(envs=B, minibatch=B * T // 2)
    j["steps"] = B * T
    args, cwd = cmd(j, work)
    args[0] = BUILD / "cuda" / "update_matched"
    args.append("--base.cudagraphs=-1")
    env = dict(os.environ, H2H_UPDATE=str(work))
    subprocess.run(args, env=env, cwd=cwd, timeout=120, check=True)


def run(backend, out):
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        batch = make_batch()
        (work / "batch.f32").write_bytes(batch)
        initial_fixture = HERE / "raw/diagnostic/metal/before.f32.gz"
        if backend == "metal":
            mp(work)
        else:
            (work / "before.f32").write_bytes(
                gzip.decompress(initial_fixture.read_bytes())
            )
            cuda(work)
        report = {
            "backend": backend,
            "B": B,
            "T": T,
            "minibatches": 2,
            "layers": 4,
            "parameters": N,
            "seed": P["development"][-1],
            "batch_sha256": sha(work / "batch.f32"),
            "vectors": {},
        }
        for name in ("before", "after", "momentum"):
            data = work / (name + ".f32")
            vector(data)
            report["vectors"][name] = sha(data)
            (out / (name + ".f32.gz")).write_bytes(
                gzip.compress(data.read_bytes(), mtime=0)
            )
        if initial_fixture.is_file():
            report["common_initial"] = (
                gzip.decompress(initial_fixture.read_bytes())
                == (work / "before.f32").read_bytes()
            )
        dump(out / "update.json", report)
        ref = subprocess.run(
            [BUILD / "update_cpu", work],
            capture_output=True,
            cwd=ROOT,
            text=True,
            check=True,
        )
        import json

        report["cpu"] = json.loads(ref.stdout)
        for name in ("after", "momentum"):
            initial = vector(work / "before.f32") if name == "after" else [0] * N
            report[name] = difference(
                vector(work / f"ref_{name}.f32"), vector(work / f"{name}.f32"), initial
            )
        report["relative_limit"] = RELATIVE_LIMIT
        report["pass"] = all(
            report[name]["relative_l2"] <= RELATIVE_LIMIT
            for name in ("after", "momentum")
        )
        dump(out / "update.json", report)
        print({k: report[k] for k in ("after", "momentum", "pass")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("backend", choices=["metal", "cuda"])
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    run(a.backend, a.out.resolve())
