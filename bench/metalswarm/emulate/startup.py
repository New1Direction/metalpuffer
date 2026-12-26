"""Run the engine's real training path on Linux against a stand-in for Metal, and compare what two engine trees
send to the GPU: every library, pipeline, buffer, argument and dispatch, in order.

  startup.py TREE_A TREE_B        compare over the published recipe and a few others
  startup.py --cost TREE_A TREE_B also time both with costs like an M4's (a model, not a measurement)

No kernel runs, so this says nothing about speed or learning. It shows that a change to how the engine starts leaves
the GPU's work alone. It needs clang and an ARC runtime, https://github.com/gnustep/libobjc2, whose build folder is
given in LIBOBJC2.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
APPLE = HERE / "apple"
SHIMS = ("Foundation/Foundation.h", "Metal/Metal.h", "MetalPerformanceShaders/MetalPerformanceShaders.h", "CommonCrypto/CommonDigest.h",
         "mach-o/dyld.h", "mach/mach_time.h", "dispatch/dispatch.h", "pthread/qos.h", "sys/sysctl.h")
UNITS = ("main", "ppo", "network", "td3", "dashboard")  # the rest needs a Mac's CPU or window server, and no recipe here calls it
CXX = next((c for c in ("clang++-20", "clang++-19", "clang++-18", "clang++") if shutil.which(c)), None)


def runtime() -> Path | None:
    lib = Path(os.environ.get("LIBOBJC2", "/nowhere")) / "libobjc.so"
    return lib.resolve().parent if CXX and lib.exists() else None


def build(tree: Path, out: Path, level: str = "-O1") -> Path:
    """The engine of one tree as a Linux program."""
    out.mkdir(parents=True)
    for s in SHIMS:
        (out / "include" / s).parent.mkdir(parents=True, exist_ok=True)
        (out / "include" / s).write_text('#include "apple.h"\n')
    (out / "window.mm").write_text('#include "live_view.hpp"\nnamespace mp { void LiveView::close() {} LiveView::~LiveView() {} }\n')  # the live view needs a Mac's window server
    # The trainer's real cache lives in /tmp. Redirect just its prefix in the
    # compiler's view, so concurrent comparisons cannot overwrite each other.
    header = (tree / "src/metal_ctx.hpp").resolve()
    text = header.read_text()
    prefix = 'std::string("/tmp/metalpuffer_pso_")'
    if text.count(prefix) != 1:
        raise RuntimeError("the engine cache location changed, cannot isolate this run")
    private = out / "metal_ctx.hpp"
    private.write_text(text.replace(prefix, '(std::string(std::getenv("FAKE_METAL_LOG")) + ".pso_")'))
    overlay = out / "overlay.json"
    overlay.write_text(json.dumps({"version": 0, "use-external-names": False, "roots": [
        {"type": "file", "name": str(header), "external-contents": str(private.resolve())},
    ]}))
    flags = [CXX, "-ivfsoverlay", str(overlay), "-x", "objective-c++", "-fobjc-runtime=gnustep-2.0", "-fobjc-arc", "-fblocks", "-std=c++20", level, "-fno-exceptions", "-w",
             f"-I{APPLE}", f"-I{out / 'include'}", f"-I{tree / 'src'}"]
    jobs = [subprocess.Popen([*flags, "-c", str(p), "-o", str(out / (p.stem + ".o"))], stderr=subprocess.PIPE, text=True)
            for p in [*(tree / "src" / f"{u}.mm" for u in UNITS), out / "window.mm", APPLE / "apple.mm"]]
    errors = []
    for j in jobs:
        err = j.communicate()[1]
        if j.returncode:
            errors.append(err)
    if errors:
        raise RuntimeError("\n".join(errors)[:4000])
    lib = runtime()
    subprocess.run([CXX, "-fuse-ld=lld", "-Wl,--unresolved-symbols=ignore-all", *map(str, out.glob("*.o")), f"-L{lib}", "-lobjc", "-lpthread", "-ldl",
                    f"-Wl,-rpath,{lib}", "-o", str(out / "engine")], check=True)
    return out / "engine"


def recipe(rollouts: int = 6) -> tuple[list[str], dict]:
    """The published Breakout command, shortened."""
    sys.path[:0] = [str(ROOT / "bench" / p) for p in ("verification", "learning", "head_to_head")]
    import run_one
    args, env, _ = run_one.command("gpu-short", 264001, Path("."))
    args = list(args)
    args[args.index("--total-steps") + 1] = str(rollouts * 512 * 32)
    return args[1:], env


def run(engine: Path, tree: Path, args: list[str], env: dict, folder: Path, **extra) -> tuple[float, int, str, str]:
    """(seconds, exit code, the GPU log, what the engine printed)"""
    folder.mkdir(parents=True)
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("MP_", "FAKE_"))}
    t = time.monotonic()
    full = {**clean, "MP_NO_PSO_CACHE": "1", "MP_CPU_SHARE": "0", **env, "FAKE_METAL_LOG": str(folder / "log"), **extra}
    r = subprocess.run([str(engine), *args], cwd=tree, env={k: v for k, v in full.items() if v is not None},
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
    log = folder / "log"
    return time.monotonic() - t, r.returncode, log.read_text() if log.exists() else "", r.stdout


# Other ways through the engine: name -> (arguments, environment). WORK is a folder that keeps files between two of them.
SMALL = "--num-envs 256 --bptt 16 --epochs 1 --minibatches 2 --total-steps 16384 --seed 7 --no-tui".split()
OTHERS = {
    "published": None,
    "published, bfloat16": None,
    "published, pipelines kept on disk": None,
    "squared": (["--env", "squared", "--arch", "mlp", "--hidden", "64", *SMALL], {}),
    "squared, 32-bit": (["--env", "squared", "--arch", "mingru", "--fp32", *SMALL], {}),
    "snake": (["--env", "snake", "--arch", "mingru", "--layers", "2", *SMALL], {}),
    "breakout on the CPU": (["--env", "breakout", "--backend", "cpu", "--arch", "mlp", *SMALL], {}),
    "curiosity": (["--env", "squared", "--arch", "mlp", "--layers", "1", "--hidden", "64", "--rnd-coef", "0.002", *SMALL], {}),
    "self-play": (["--env-metal", "examples/gpu_duel_arena.metal", "--self-play", "--arch", "mlp", "--layers", "1", *SMALL], {}),
    "TD3": (["--algo", "td3", "--env-metal", "examples/gpu_pointmass.metal", "--hidden", "128", *SMALL], {}),
    "save": (["--env", "squared", "--arch", "mingru", *SMALL, "--save", "WORK/ck"], {}),
    "evaluate": (["--env", "squared", "--arch", "mingru", "--num-envs", "256", "--eval", "--load", "WORK/ck", "--episodes", "64"], {}),
    "check every shader": (["--compile-shaders"], {}),
}


def case(name: str) -> tuple[list[str], dict]:
    if OTHERS[name] is not None:
        return OTHERS[name]
    args, env = recipe()
    for flag, file in (("--log", "log.jsonl"), ("--save", "best"), ("--export-infer", "net.mpw")):
        args[args.index(flag) + 1] = f"WORK/{file}"
    if "bfloat16" in name:
        args += ["--bf16"]
    return args, env


def commands(log: str) -> str:
    """What reaches the GPU, without when things were made."""
    return "\n".join(x for x in log.splitlines() if x[:1] not in "LP")


def made(log: str, kind: str) -> list[str]:
    return [x for x in log.splitlines() if x.startswith(kind + " ")]


def compare(name: str, engines: dict[str, Path], trees: dict[str, Path], work: Path) -> tuple[bool, str]:
    """Run both engines on one case. `engines` and `trees` have the keys "old" and "new"."""
    args, env = case(name)
    eager = name in ("published, pipelines kept on disk", "check every shader")
    result, files = {}, {}
    for k in ("old", "new"):
        keep = work / f"kept-{k}-{'save' if name == 'evaluate' else name.replace(' ', '-')}"  # evaluate loads what save wrote
        keep.mkdir(parents=True, exist_ok=True)
        extra = {"MP_NO_PSO_CACHE": None} if "on disk" in name else {}
        full = {**env, **extra}
        folder = work / f"{name.replace(' ', '-')}-{k}"
        _, code, log, said = run(engines[k], trees[k], [a.replace("WORK", str(keep)) for a in args], full, folder)
        result[k] = (code, log)
        files[k] = {p.name: p.read_bytes() for p in sorted(keep.iterdir()) if p.suffix != ".jsonl"}
        if "on disk" in name:
            archives = list(folder.glob("log.pso_*.binarchive"))
            if len(archives) != 1 or not archives[0].stat().st_size:
                return False, f"the {k} engine did not write exactly one private pipeline archive"
            files[k][archives[0].name] = archives[0].read_bytes()
        if code != (name == "evaluate"):  # without a GPU no episode ends, and the engine says so with a 1
            return False, f"the {k} engine stopped with {code}: {said.strip()[-300:]}"
    old, new = result["old"][1], result["new"][1]
    counts = f"{len(made(old, 'L'))} -> {len(made(new, 'L'))} libraries, {len(made(old, 'P'))} -> {len(made(new, 'P'))} pipelines"
    if not made(old, "P") or (not eager and "\n  pipeline " not in old):
        return False, "nothing was sent to the GPU, so there is nothing to compare"
    if eager and old != new:
        return False, "the engine should make everything first here, as before, and does not"
    for kind in "LP":
        if extra := set(made(new, kind)) - set(made(old, kind)):
            return False, f"not in the old engine: {sorted(extra)[0][:150]}"
    a, b = commands(old).splitlines(), commands(new).splitlines()
    if a != b:
        at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        return False, f"command {at} differs: {''.join(a[at:at + 1])[:120]!r} became {''.join(b[at:at + 1])[:120]!r}"
    if files["old"] != files["new"]:
        return False, "the engines wrote different files"
    return True, f"{len(a)} lines of GPU commands are identical, {counts}"


def sweep(engines: dict[str, Path], trees: dict[str, Path], work: Path) -> list[tuple[str, bool, str]]:
    """compare() for every case, three at a time. evaluate needs what save wrote, so it goes last."""
    from concurrent.futures import ThreadPoolExecutor
    first = [n for n in OTHERS if n != "evaluate"]
    with ThreadPoolExecutor(3) as pool:
        done = [(n, *r) for n, r in zip(first, pool.map(lambda n: compare(n, engines, trees, work), first))]
    return [*done, ("evaluate", *compare("evaluate", engines, trees, work))]


def cost(engines: dict[str, Path], trees: dict[str, Path], work: Path, runs: int = 15) -> str:
    """Launch to exit with a model of an M4's compile costs, in alternation."""
    import statistics as st
    args, env = case("published")
    gaps = []
    for i in range(runs):
        t = {}
        for k in (("old", "new") if i % 2 else ("new", "old")):
            keep = work / f"cost-{i}-{k}"
            keep.mkdir(parents=True)
            t[k], code, _, said = run(engines[k], trees[k], [a.replace("WORK", str(keep)) for a in args], env, keep / "run", FAKE_METAL_COST="1")
            if code:
                raise RuntimeError(said[-500:])
        gaps.append(1e3 * (t["old"] - t["new"]))
    return f"with modelled costs the new engine ends {st.median(gaps):.1f} ms earlier (middle half {st.quantiles(gaps)[0]:.1f} to {st.quantiles(gaps)[2]:.1f})"


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--cost"]
    if len(args) != 2 or not runtime():
        print(__doc__)
        return 2
    trees = {"old": Path(args[0]).resolve(), "new": Path(args[1]).resolve()}
    good = True
    with tempfile.TemporaryDirectory() as t:
        work = Path(t)
        engines = {k: build(trees[k], work / k) for k in trees}
        for name, same, said in sweep(engines, trees, work / "runs"):
            print(f"{'ok  ' if same else 'FAIL'} {name}: {said}", flush=True)
            good &= same
        if "--cost" in sys.argv:
            print(cost(engines, trees, work / "cost"))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
