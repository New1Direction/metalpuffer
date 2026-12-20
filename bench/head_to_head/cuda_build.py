"""Reproducible isolated CUDA builds, including the separate diagnostic executable."""

from __future__ import annotations
import argparse
from pathlib import Path
import shutil
import subprocess
from common import HERE, XP, BUILD, source_check, sha, dump
from overlay import replace
from prepare import cuda
from portable import provision


def diagnostic(folder):
    src = folder / "src/pufferl.cu"
    text = src.read_text()
    point = "static void pufferl_forward_step(PuffeRL* pufferl, int buf, int t,"
    pos = text.index(point)
    text = text[:pos] + "static Prec h2h_dec;\n" + text[pos:]
    point = (
        "        Prec dec = arch_forward(&pol->arch, *w, *acts, obs_b, *st, stream);"
    )
    text = replace(text, point, point + "\n        h2h_dec = dec;")
    point = "TrainResult run_train(Ini* ini, TrainContext* ctx) {"
    text = replace(text, point, '#include "cuda_trace.cuh"\n' + point)
    point = "    PuffeRL* pufferl = create_pufferl(ini, ctx);"
    text = replace(text, point, point + "\n    h2h_infer(pufferl);")
    (folder / "src/pufferl.cu").write_text(text)
    for f in (
        XP / "eval/eval_protocol.h",
        XP / "eval/eval_policy.h",
        HERE / "native/cuda_trace.cuh",
    ):
        shutil.copy2(f, folder / "src")


def update(folder):
    src = folder / "src/pufferl.cu"
    point = "TrainResult run_train(Ini* ini, TrainContext* ctx) {"
    text = replace(
        src.read_text(),
        point,
        '#include <initializer_list>\n#include "cuda_update.cuh"\n' + point,
    )
    point = "    PuffeRL* pufferl = create_pufferl(ini, ctx);"
    src.write_text(replace(text, point, point + "\n    h2h_update(pufferl);"))
    shutil.copy2(HERE / "native/cuda_update.cuh", folder / "src")


def profile(folder):
    src = folder / "src/pufferl.cu"
    point = "        pufferl->profile.accum[PROF_TRAIN_MISC] +="
    text = replace(
        src.read_text(),
        point,
        r"""        printf("device_split %d 0 0 %.10g 0\n", (int)pufferl->epoch, (double)(h[TE_E]-h[TE_S])*1e-6);
"""
        + point,
    )
    src.write_text(text)


def build(up, source_only=False):
    source_check("cuda")
    # A source-only run in a restored kit precedes every make target.
    BUILD.mkdir(parents=True, exist_ok=True)
    cuda(up)
    folder = BUILD / "cuda"
    src = folder / "src/pufferl.cu"
    instrumented = src.read_bytes()
    stock = (up / "src/pufferl.cu").read_bytes()
    manifest = {}
    if not source_only:
        manifest["raylib"] = provision(folder)
    try:
        for group in ("stock", "puffer", "trace", "update", "profile"):
            if group == "trace":
                diagnostic(folder)
            elif group == "update":
                src.write_bytes(instrumented)
                update(folder)
            elif group == "profile":
                src.write_bytes(instrumented)
                profile(folder)
            else:
                src.write_bytes(stock if group == "stock" else instrumented)
            manifest[group] = {"sha256": sha(src), "builds": []}
            for mode in ("matched", "native"):
                if group == "update" and mode == "native":
                    continue
                name = group + "_" + mode
                binary = name + ("_impl" if group == "trace" else "")
                args = ["bash", "build.sh", "breakout", binary, "--cu"]
                if mode == "matched":
                    args.append("--float")
                details = {"command": args}
                if not source_only:
                    import time

                    t = time.monotonic()
                    subprocess.run(args, check=True, cwd=folder)
                    details["seconds"] = time.monotonic() - t
                    details["binary"] = sha(folder / binary)
                manifest[group]["builds"].append(details)
                if group == "trace":
                    shutil.copy2(HERE / "native/cuda_trace.sh", folder / name)
                    (folder / name).chmod(0o755)
    finally:
        src.write_bytes(instrumented)
    dump(BUILD / "cuda_sources.json", manifest)


if __name__ == "__main__":
    import os

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-only", action="store_true")
    build(Path(os.environ["PUFFERLIB"]).resolve(), ap.parse_args().source_only)
