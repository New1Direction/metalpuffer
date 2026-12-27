"""The protected measuring instrument. Research agents may read this file and may not change it.

What a candidate cannot do here:
  read or change the clock     it runs in another process, and this one times the conversation
  skip work                    every call has its own output, empty before the batch. All are looked at,
                               and calls picked at random afterwards are checked against a reference
  reuse an answer              no two calls in a run share both inputs, and a kernel may own no writable data
  fake the question            answers are scored against inputs kept in this process
  see what is being tested     seeds come from a secret whose hash is journaled before the first launch
  touch files or the network   it runs in a sandbox that hides the laboratory's state
  change the rules             a run refuses to start unless every protected file matches EVALUATOR.lock
"""

from __future__ import annotations

import ctypes
import hashlib
import hmac
import json
import mmap
import os
import platform
import random
import re
import select
import shutil
import statistics as st
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from record import HERE, SWARM, campaign, digest

PROGRAMS, BASELINES = HERE / "programs", HERE / "baselines"
LOCK = HERE / "EVALUATOR.lock"
MAC = platform.system() == "Darwin"
ARMS = ("baseline", "candidate")
# The Macs this laboratory aims at. Each is a kind of machine of its own: two of them share no verdict, no
# baseline, no control and no error budget, not even with the same chip. The M4 Pro mini is Mac16,11 and is not here.
TARGETS = {
    "mac-mini-m4": {"name": "Mac mini with M4", "chip": "Apple M4", "models": ("Mac16,10",)},
    "macbook-air-m4": {"name": "MacBook Air with M4", "chip": "Apple M4", "models": ("Mac16,12", "Mac16,13")},
    "macbook-air-m3": {"name": "MacBook Air with M3", "chip": "Apple M3", "models": ("Mac15,12", "Mac15,13")},
}

# Other programs' CPU use, as a share of the whole machine, that marks a launch as disturbed.
FOREIGN_CPU = 0.15
BATCH_NS = 4_000_000  # long enough that a pipe round trip of some 10 us does not matter


class Invalid(Exception):
    """The candidate broke a rule. That says nothing about its hypothesis."""


class Fault(Exception):
    """A benchmark process crashed, hung or gave no answer. `arm` says which."""

    def __init__(self, arm: str, why: str):
        super().__init__(f"{arm} {why}")
        self.arm = arm


class Refuse(Exception):
    """This machine or checkout cannot give a trustworthy result."""


# The lock

def protected() -> list[Path]:
    files = [HERE / f for f in ("record.py", "rules.py", "evaluator.py", "verifier.py", "adapters.py", "director.py", "hypothesis.py", "BENCHMARK_PROTOCOL.md", "HYPOTHESIS_SCHEMA.json")]
    files += [SWARM / f for f in ("campaign.py", "judge.py", "trial.py", "host.py")]
    files += [p for d in (PROGRAMS, BASELINES) for p in d.iterdir() if p.is_file()]
    return sorted(files)


def evaluator_hash() -> tuple[str, dict[str, str]]:
    files = {str(p.relative_to(SWARM)): campaign.sha(p) for p in protected() if p.is_file()}
    return digest(json.dumps(files, sort_keys=True)), files


def require_lock() -> str:
    now, files = evaluator_hash()
    want = json.loads(LOCK.read_text()) if LOCK.exists() else {"hash": None, "files": {}}
    if now != want["hash"]:
        changed = sorted(k for k in files.keys() | want["files"].keys() if files.get(k) != want["files"].get(k))
        raise Refuse(f"protected files differ from EVALUATOR.lock: {', '.join(changed)}. The owner relocks with: lab.py lock")
    return now


# The machine

def out(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def facts() -> dict:
    """Which machine this is, and nothing that names its owner."""
    if MAC:
        import host

        f = host.facts()
    else:
        cpu = re.search(r"model name\s*: (.*)", Path("/proc/cpuinfo").read_text())
        f = {"system": platform.system(), "machine": platform.machine(), "model": None, "chip": cpu.group(1) if cpu else platform.processor(),
             "gpu_cores": None, "memory_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30), "macos": None,
             "compiler": out("clang", "--version").splitlines()[:1]}
    return {**f, "cpus": os.cpu_count(), "platform": f"{'macos' if MAC else platform.system().lower()}-{f['machine']}"}


def target(f: dict) -> str | None:
    """Which target Mac this is. Chip and model must both match, so a name can never cover two kinds of machine."""
    return next((k for k, t in TARGETS.items() if f.get("chip") == t["chip"] and f.get("model") in t["models"]), None)


def is_target(f: dict) -> bool:
    return target(f) is not None


def site(f: dict) -> str:
    """The kind of machine a verdict holds for. Each has its own verdicts and its own error budget."""
    return target(f) or untargeted(f)


def untargeted(f: dict) -> str:
    """What a machine is called when it is not a target. A Mac had this name before it became one."""
    return "-".join(re.sub(r"[^a-z0-9]+", "-", str(x).lower()).strip("-") for x in (f["platform"], f.get("model"), re.sub(r"\(R\)|CPU|Processor|@.*", "", f["chip"])) if x)


def cpu_seconds() -> float:
    """CPU time used by everything on the machine so far, time stolen by a hypervisor included."""
    if not MAC:
        n = [int(x) for x in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]]
        return (sum(n) - n[3] - n[4]) / os.sysconf("SC_CLK_TCK")
    # The kernel's own counters. Adding up `ps` would lose the time of programs that have ended.
    libc, ticks, count = ctypes.CDLL(None), (ctypes.c_uint32 * 4)(), ctypes.c_uint32(4)
    if libc.host_statistics(libc.mach_host_self(), 3, ctypes.byref(ticks), ctypes.byref(count)):  # HOST_CPU_LOAD_INFO
        raise Refuse("macOS did not report its CPU counters")
    user, system, _, nice = ticks
    return (user + system + nice) / os.sysconf("SC_CLK_TCK")


def tree_seconds(pids: list[int]) -> float:
    """CPU time of live processes and everything below them. A sandbox does not pass its child's time on."""
    if MAC:  # sandbox-exec replaces itself with the kernel, so there is nothing below it
        total = 0.0
        for pid in pids:
            parts = [float(x) for x in out("ps", "-o", "time=", "-p", str(pid)).split(":") if x]
            total += sum(x * 60**i for i, x in enumerate(reversed(parts)))
        return total
    table = {}
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            f = path.read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue  # it ended meanwhile
        table[int(path.parent.name)] = int(f[1]), (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
    total, todo = 0.0, list(pids)
    while todo:
        pid = todo.pop()
        total += table.get(pid, (0, 0.0))[1]
        todo += [child for child, (parent, _) in table.items() if parent == pid]
    return total


class Watch:
    """Whether another program, heat or paging disturbed a launch."""

    def __init__(self):
        self.wall, self.cpu, self.own = time.monotonic(), cpu_seconds(), self._own()
        if MAC:
            import host

            self.state, self.gpu = host.state(), host.gpu_foreign.snapshot()

    @staticmethod
    def _own() -> float:
        """CPU time of this process and of every benchmark process, finished or live."""
        t = os.times()
        # bwrap does not hand its child's time on when it ends. sandbox-exec is the child, so it does.
        ended = t.children_user + t.children_system if MAC else Process.finished
        return t.user + t.system + ended + tree_seconds([p.pid for p in Process.live])

    def end(self, uses_gpu: bool) -> dict:
        """Call before the launch's processes are closed, or after. Both count."""
        wall = time.monotonic() - self.wall
        foreign = max(0.0, cpu_seconds() - self.cpu - (self._own() - self.own)) / wall / os.cpu_count()
        seen = {"wall_s": wall, "foreign_cpu": foreign}
        noisy = foreign > FOREIGN_CPU
        if MAC:
            import host

            after = host.state()
            grown = (after["swap_mb"] or 0) - (self.state["swap_mb"] or 0)
            seen |= {"thermal": after["thermal"], "swap_growth_mb": grown}
            noisy |= (after["thermal"] or 0) > 0 or grown > host.SWAP_GROWTH_MB
            if uses_gpu:
                share = host.foreign(self.gpu, host.gpu_foreign.snapshot(), wall, own=PROGRAM_NAMES)
                seen["foreign_gpu"] = share
                noisy |= share["percent"] is None or share["percent"] > host.QUIET_DURING
        return {**seen, "contaminated": noisy}


# Candidate source

HEADERS = {"lab_kernel.h", "arm_sme.h", "arm_neon.h", "immintrin.h", "stdint.h", "stddef.h", "string.h", "math.h", "cblas.h", "Accelerate/Accelerate.h"}
SYMBOLS = re.compile(r"_?(lab_gemm|lab_dot|cblas_\w+(\$\w+)*|bzero|memset_pattern\d+|mem(cpy|set|move)|v?s?(sqrt|fma|fabs|exp|tanh)f?|_*arm_(tpidr2_\w+|sme_\w+|get_current_vg)|__stack_chk_\w+|dyld_stub_binder|_GLOBAL_OFFSET_TABLE_)$")
FORBIDDEN = {
    r"\basm\b|__asm": "inline assembly",
    r"(?<![A-Za-z0-9])_*(constructor|destructor|ifunc|section|alias|weak|weakref|cleanup|tls_model|visibility)_*(?![A-Za-z0-9])": "a linker attribute",
    r"\bsyscall\b|\bextern\b": "a declaration of an outside symbol",
    r"__(TIME|DATE|TIMESTAMP|FILE|COUNTER)__|__builtin_(readcyclecounter|return_address|frame_address)": "a way to see the build or the clock",
    r"(?<![A-Za-z0-9])_*(thread|Thread_local|thread_local)(?![A-Za-z0-9])|##|\?\?|\\u": "a way to hide a declaration",
    r"\bstatic\s+(?!inline|const|_Static_assert)[\w\s\*]+(=|;|\[)": "writable static data",
    r"#\s*(pragma\s+(comment|clang\s+(fp|optimize))|undef|line)": "a directive that changes the build",
}


def scan_source(text: str) -> list[str]:
    """Rules a kernel must meet before it is compiled."""
    bare = re.sub(r"//[^\n]*|/\*.*?\*/", " ", text.replace("\\\n", ""), flags=re.S)
    bad = [f"uses {what}" for pattern, what in FORBIDDEN.items() if re.search(pattern, bare)]
    bad += [f"includes {h}" for h in re.findall(r'#\s*include\s*[<"]([^>"]+)', bare) if h not in HEADERS]
    if re.search(r"#\s*include\s*[^<\"\s]", bare):
        bad.append("includes a computed name")
    return bad


def scan_object(path: Path) -> list[str]:
    """Rules its compiled form must meet: code and constants only, and no outside symbol except math
    and BLAS. Any kind of symbol not known to be harmless is refused."""
    text = subprocess.run(["nm", "-m" if MAC else "-A", str(path)], capture_output=True, text=True, check=True).stdout
    bad = []
    for line in text.splitlines():
        name = line.split()[-1]
        if MAC:
            outside, harmless = "(undefined)" in line, "(__TEXT," in line
            # Apple Clang labels the linker's compact unwind records even for
            # a stateless C function. A label with the same name in __DATA is not safe.
            if re.fullmatch(r"\s*[0-9a-fA-F]{16}\s+\(__LD,__compact_unwind\)\s+non-external\s+ltmp[0-9]+", line):
                continue
            name = name.removeprefix("_")  # Mach-O puts one in front of every C name
        else:
            kind = line.split()[-2]
            outside, harmless = kind == "U", kind in "TtRrnN"
        if outside:
            if not SYMBOLS.match(name) or "weak" in line:
                bad.append(f"calls {name}")
        elif not harmless:
            bad.append(f"owns writable data or an unusual symbol: {name}")
    return bad


def compiler() -> dict:
    cc = shutil.which("clang")
    if not cc:
        raise Refuse("clang is not installed")
    flags = ["-O3", "-std=gnu11", "-fPIC", "-fno-math-errno"]
    if MAC:
        flags += ["-mcpu=apple-m4"] if "M4" in out("sysctl", "-n", "machdep.cpu.brand_string") else ["-mcpu=native"]
        links = ["-framework", "Accelerate"]
        blas = f"Accelerate, macOS {out('sw_vers', '-productVersion')} ({out('sw_vers', '-buildVersion')})"
    else:
        flags += ["-march=native"]
        links = ["-lopenblas", "-lpthread", "-lm"]
        lib = next((p for p in (Path("/usr/lib") / f"{platform.machine()}-linux-gnu").glob("**/libopenblas*.so") if p.is_file()), None)
        blas = f"{lib.resolve().name} sha256:{campaign.sha(lib)[:16]}" if lib else "no OpenBLAS"
    return {"cc": cc, "version": out(cc, "--version").splitlines()[0], "flags": flags, "links": links, "blas": blas}


def compile_to(cc: dict, args: list, target: Path, what: str) -> Path:
    r = subprocess.run([cc["cc"], *cc["flags"], *map(str, args), "-o", str(target)], capture_output=True, text=True)
    if r.returncode:
        raise Invalid(f"{what} does not compile: {r.stderr.strip().splitlines()[0] if r.stderr.strip() else r.returncode}")
    return target


def reference(folder: Path) -> ctypes.CDLL:
    lib = folder / "reference.so"
    if not lib.exists():
        compile_to({**compiler(), "flags": ["-O2", "-std=gnu11", "-fPIC", "-ffp-contract=off"]}, ["-shared", PROGRAMS / "reference.c", "-lm"], lib, "the reference")
    r = ctypes.CDLL(str(lib))
    P, L, D = ctypes.c_void_p, ctypes.c_long, ctypes.POINTER(ctypes.c_double)
    r.ref_fill.argtypes, r.ref_fill.restype = [ctypes.c_uint64, P, L], None
    r.ref_missing.argtypes, r.ref_missing.restype = [P, L], L
    r.ref_gemm.argtypes, r.ref_gemm.restype = [P, P, P, P, L, L, L, L, L, D, D], None
    r.ref_dot.argtypes, r.ref_dot.restype = [P, P, P, P, L, L, L, D, D], None
    return r


def build_kernel(folder: Path, arm: str, source: bytes, workload: dict, cc: dict, trusted: bool) -> Path:
    """Scan, compile and link one kernel with the timing host. `trusted` is for the protected baselines."""
    folder.mkdir(parents=True, exist_ok=True)
    text = source.decode()
    if not trusted and (bad := scan_source(text)):
        raise Invalid("; ".join(bad))
    path = folder / arm / "kernel.c"  # one name for both arms, so that equal code gives equal objects
    path.parent.mkdir(exist_ok=True)
    path.write_text(text)
    shape = [f"-DLAB_{k.upper()}={v}" for k, v in workload.items() if k in ("m", "k", "n")]
    shape += ["-DLAB_DOT"] if workload["op"] == "dot" else []
    obj = compile_to(cc, [*shape, "-I", PROGRAMS, "-c", path], folder / f"{arm}.o", arm)
    if not trusted and (bad := scan_object(obj)):
        raise Invalid("; ".join(bad))
    return compile_to(cc, [*shape, "-I", PROGRAMS, PROGRAMS / "kernel_host.c", obj, *cc["links"]], folder / f"{arm}.host", arm)


# Trusted programs whose arms differ only in arguments. All but memory need a Mac.
# `concurrent` counts as an ANE measurement only where Core ML reports that placement.
PROGRAM_FILES = {"memory": "memory.c", "metal_dispatch": "metal_dispatch.mm", "occupancy": "occupancy.mm", "gpu_memory": "gpu_memory.mm", "concurrent": "concurrent.mm"}
PROGRAM_NAMES = tuple(PROGRAM_FILES)
FRAMEWORKS = ["-fobjc-arc", "-framework", "Metal", "-framework", "Foundation", "-framework", "CoreGraphics", "-framework", "CoreML", "-framework", "Accelerate"]


def build_program(folder: Path, name: str, cc: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    source = PROGRAMS / PROGRAM_FILES[name]
    if source.suffix == ".mm":
        if not MAC:
            raise Refuse(f"{name} needs Metal")
        cc = {**cc, "cc": shutil.which("clang++"), "flags": ["-O2", "-std=c++20", "-I", str(PROGRAMS)]}
        return compile_to(cc, [source, *FRAMEWORKS], folder / name, name)
    return compile_to(cc, ["-I", PROGRAMS, source, "-lpthread"], folder / name, name)


# Processes

def sandbox(state: Path, work: Path) -> list[str]:
    """A command prefix that lets a candidate write only its own folder and hides the laboratory's state."""
    if MAC and shutil.which("sandbox-exec"):
        rules = (f'(version 1)(allow default)(deny network*)(deny file-write*)(allow file-write* (subpath "{work}") (literal "/dev/null"))'
                 f'(deny file-read* (subpath "{state}"))(allow file-read* (subpath "{work}"))(deny process-fork)')
        return ["sandbox-exec", "-p", rules]
    if shutil.which("bwrap"):
        return ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", str(state), "--bind", str(work), str(work),
                "--unshare-all", "--die-with-parent", "--new-session"]
    raise Refuse("no sandbox for untrusted kernels: install bubblewrap on Linux, macOS has sandbox-exec")


ENV = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "HOME": "/nonexistent"}


class Process:
    """One benchmark process and the clock that times it."""

    live: list = []
    finished = 0.0  # CPU seconds of processes already closed

    def __init__(self, arm: str, command: list, cwd: Path, timeout: float = 120.0, env: dict | None = None):
        self.arm, self.timeout = arm, timeout
        self.errors = tempfile.TemporaryFile()
        self.p = subprocess.Popen(list(map(str, command)), cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors,
                                  bufsize=0, env=env or ENV)
        Process.live.append(self.p)
        self.fd, self.buffer = self.p.stdout.fileno(), b""
        try:
            word, body = self._line()
            if word != "ready":
                raise Fault(arm, f"said {word!r} instead of ready")
            self.facts = json.loads(body)
        except (Fault, json.JSONDecodeError) as x:
            self.close()
            # No candidate code has run yet, so this is the machine's fault and settles nothing.
            raise Refuse(f"a benchmark process did not start: {x}") from None

    def _ended(self) -> str:
        code = self.p.wait()
        self.errors.seek(0)
        said = self.errors.read(2000).decode(errors="replace").strip().splitlines()
        return f"exited early with status {code}" + (f": {said[-1][:200]}" if said else "")

    def _line(self) -> tuple[str, str]:
        end = time.monotonic() + self.timeout
        while b"\n" not in self.buffer:
            if not select.select([self.fd], [], [], max(0.0, end - time.monotonic()))[0]:
                self.p.kill()
                raise Fault(self.arm, f"gave no answer within {self.timeout:g} s")
            chunk = os.read(self.fd, 65536)
            if not chunk:
                raise Fault(self.arm, self._ended())
            self.buffer += chunk
        line, self.buffer = self.buffer.split(b"\n", 1)
        word, _, body = line.decode(errors="replace").partition(" ")
        return word, body

    def ping(self) -> int:
        """Nanoseconds to wake the process and hear back from it, with nothing done in between."""
        return self._ask(b"ping\n")[0]

    def run(self, args: str) -> tuple[int, dict]:
        """(nanoseconds on this process's clock, the reply)."""
        return self._ask(f"run {args}\n".encode())

    def _ask(self, message: bytes) -> tuple[int, dict]:
        try:
            start = time.perf_counter_ns()
            os.write(self.p.stdin.fileno(), message)
            word, body = self._line()
            ns = time.perf_counter_ns() - start
        except BrokenPipeError:
            raise Fault(self.arm, self._ended()) from None
        if word != "ok" or self.buffer:
            raise Fault(self.arm, f"answered {word!r}")
        return ns, json.loads(body)

    def close(self) -> None:
        if self.p in Process.live:
            Process.finished += tree_seconds([self.p.pid])
            Process.live.remove(self.p)
        for f in (self.p.stdin, self.p.stdout, self.errors):
            f.close()
        try:
            self.p.wait(5)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()


SCORED = 96  # calls checked against the reference after each batch
MOST_BYTES = 256 * 2**20  # of shared memory per arm


def sizes(w: dict, passes: int) -> tuple[int, int, int]:
    """Numbers of float32 values in A, B and C, as kernel_host.c lays them out."""
    if w["op"] == "dot":
        return w["pool"] * w["k"], w["k"] + 16 * passes, w["pool"] * passes
    return w["pool"] * w["m"] * w["k"], (w["k"] + passes) * w["n"], w["pool"] * passes * w["m"] * w["n"]


class Shared:
    """The file a kernel host maps, and a private copy of the inputs that the kernel cannot reach."""

    def __init__(self, path: Path, workload: dict, passes: int):
        w = self.w = workload
        self.dot, self.each = w["op"] == "dot", 1 if w["op"] == "dot" else w["m"] * w["n"]
        self.na, self.nb, self.nc = sizes(w, passes)
        self.path, total = path, 4 * (self.na + self.nb + self.nc)
        with path.open("wb") as f:
            f.truncate(total)
        with path.open("r+b") as f:
            self.map = mmap.mmap(f.fileno(), total)
        self.a = ctypes.addressof(ctypes.c_char.from_buffer(self.map))
        self.c = self.a + 4 * (self.na + self.nb)
        self.private = (ctypes.c_float * (self.na + self.nb))()
        self.x = ctypes.addressof(self.private)
        self.y = self.x + 4 * self.na

    def fill(self, ref, seed: int) -> None:
        ref.ref_fill(seed, self.x, self.na + self.nb)
        ctypes.memmove(self.a, self.x, 4 * (self.na + self.nb))
        ctypes.memset(self.c, 0xFF, 4 * self.nc)  # not a number until the kernel writes it

    def score(self, ref, passes: int, rng: random.Random) -> tuple[float, float, int]:
        """(worst error, sum of squared errors, number of outputs) in rounding units, see reference.c. The
        calls to check are chosen now, after the kernel has finished."""
        w, worst, total = self.w, ctypes.c_double(0), ctypes.c_double(0)
        done, errors = w["pool"] * passes, (ctypes.byref(worst), ctypes.byref(total))
        if ref.ref_missing(self.c, done * self.each):
            return 1e30, 1e60, 1
        calls = rng.sample(range(done), min(SCORED, done))
        array = (ctypes.c_long * len(calls))(*calls)
        if self.dot:
            ref.ref_dot(self.x, self.y, self.c, array, len(calls), w["pool"], w["k"], *errors)
        else:
            ref.ref_gemm(self.x, self.y, self.c, array, len(calls), w["pool"], w["m"], w["k"], w["n"], *errors)
        return worst.value, total.value, len(calls) * self.each


def stream(secret: str, name: str) -> random.Random:
    """Independent random numbers for each purpose, all fixed by the secret."""
    return random.Random(hmac.new(bytes.fromhex(secret), name.encode(), hashlib.sha256).digest())


def memory_answer(args: str, reply: dict) -> str | None:
    """The memory program's checksum and byte count, computed here."""
    a = dict(x.split("=") for x in args.split())
    n, passes = int(a["bytes"]) // 8, int(a.get("passes", 1))
    want = n * (n - 1) // 2 * (1 if a.get("op") == "copy" else passes) % 2**64
    if reply.get("sum") != want or reply.get("work") != int(a["bytes"]) * passes:
        return "the memory program did not do the declared work"
    return None


class Bench:
    """One experiment's two arms, built once, launched many times."""

    def __init__(self, plan: dict, sources: dict[str, bytes], state: Path, work: Path):
        self.plan, self.x, self.state = plan, plan["experiment"], state
        self.work = work.resolve()
        self.work.mkdir(parents=True, exist_ok=True)
        state.mkdir(parents=True, exist_ok=True)  # the sandbox covers it, so it has to exist
        self.kernel = self.x["runner"] == "kernel"
        self.ref = reference(self.work) if self.kernel else None
        if self.kernel:
            w, cc = self.x["workload"], plan["compiler"]
            self.exe = {arm: build_kernel(self.work, arm, sources[arm], w, cc, trusted=plan["trusted"][arm]) for arm in ARMS}
            self.objects = {arm: campaign.sha(self.work / f"{arm}.o") for arm in ARMS}
        else:
            exe = build_program(self.work, self.x["program"], plan["compiler"])
            self.exe = {arm: exe for arm in ARMS}
            self.extra = []
            if self.x["program"] == "concurrent":
                self.extra = [self.work / "probe.mlmodel"]
                subprocess.run([sys.executable, str(PROGRAMS / "make_model.py"), str(self.extra[0])], check=True)

    def fresh_memory(self) -> None:
        """New files, so new physical pages. Pages kept for a whole experiment would favor one arm by
        their placement in the caches, the same way in every launch, and no interval would show it."""
        for arm in ARMS:
            (self.work / f"{arm}.shared").unlink(missing_ok=True)
        self.shared = {arm: Shared(self.work / f"{arm}.shared", self.x["workload"], self.plan["passes"]) for arm in random.sample(ARMS, 2)}

    def start(self, arm: str) -> Process:
        if self.kernel:
            command = [self.exe[arm], self.shared[arm].path, self.x["workload"]["pool"], self.plan["passes"]]
            return Process(arm, [*sandbox(self.state, self.work), *command], self.work)
        p = Process(arm, [self.exe[arm], *self.extra], self.work, env={**ENV, "HOME": os.environ.get("HOME", "/")})
        self.seen = p.facts
        if " ane=" in self.x["arms"][arm] and not 0 < p.facts["layers"] <= 2 * p.facts["ane_layers"]:
            p.close()
            raise Refuse(f"Core ML places {p.facts['ane_layers']} of {p.facts['layers']} layers on the Neural Engine, so this would not measure it")
        return p

    def args(self, arm: str, passes: int) -> str:
        return f"passes={passes}" if self.kernel else self.x["arms"][arm]

    def refill(self, seed: int, *arms: str) -> None:
        if self.kernel:
            for arm in arms or ARMS:
                self.shared[arm].fill(self.ref, seed)

    def check(self, arm: str, args: str, passes: int, reply: dict, tally: dict, rng: random.Random) -> None:
        """Raises if the work was not done. Accuracy is recorded, and judged later by the rules."""
        if self.kernel:
            worst, total, n = self.shared[arm].score(self.ref, passes, rng)
            t = tally.setdefault(arm, {"worst": 0.0, "sum": 0.0, "n": 0})
            t["worst"], t["sum"], t["n"] = max(t["worst"], worst), t["sum"] + total, t["n"] + n
            return
        if self.x["program"] == "memory" and (why := memory_answer(args, reply)):
            raise Refuse(why)
        if reply.get("work") != self.x["expected_work"]:
            raise Refuse(f"{arm} reports {reply.get('work')} units of work, the plan needs {self.x['expected_work']}")

    def time(self, process: Process, arm: str, passes: int, tally: dict, rng: random.Random) -> int:
        args = self.args(arm, passes)
        ns, reply = process.run(args)
        self.check(arm, args, passes, reply, tally, rng)
        clock = self.x.get("clock", "wall")
        if clock != "wall":  # a GPU timestamp, only from a protected program and only if the wall clock allows it
            if not 0 < reply[clock] <= ns:
                raise Refuse(f"{arm}: {clock} is {reply[clock]}, outside the {ns} ns that passed")
            return reply[clock]
        return ns

    def calibrate(self) -> int:
        """Passes per batch, from the baseline alone. Frozen before the candidate has run once."""
        if not self.kernel:
            return 1
        most = 1
        while 4 * sum(sizes(self.x["workload"], most + 1)) <= MOST_BYTES and most < 100_000:
            most += max(1, most // 8)
        while True:
            self.fresh_memory()
            self.refill(1)
            p, passes = self.start("baseline"), self.plan["passes"]
            try:
                ns = min(p.run(f"passes={passes}")[0] for _ in range(4))
            finally:
                p.close()
            if ns >= BATCH_NS or passes == most:
                return passes
            self.plan["passes"] = min(most, max(passes + 1, min(passes * 8, round(passes * BATCH_NS * 1.1 / ns))))

    def launch(self, secret: str, index: int) -> dict:
        """One fresh pair of processes. Everything random about it follows from the secret."""
        rng, after, x = stream(secret, f"launch {index}"), stream(secret, f"checks {index}"), self.plan["accept"]
        order = rng.sample(ARMS, 2)
        row = {"launch": index, "order": order, "warm": [], "empty": [], "cold": None, "errors": None, "fault": None}
        wall = self.x.get("clock", "wall") == "wall"  # a GPU clock does not see the conversation
        tally: dict = {}
        if self.kernel:
            self.fresh_memory()
        watch, live = Watch(), {}
        try:
            for arm in order:
                live[arm] = self.start(arm)
            if wall:  # a third process that is only ever pinged, so that neither arm is woken more often
                live["empty"] = self.start("baseline")
            passes = self.plan["passes"]
            self.refill(rng.getrandbits(64))
            cold = {arm: self.time(live[arm], arm, 1, tally, after) for arm in order}
            row["cold"] = [cold[a] for a in ARMS]
            for block in range(-1, x["blocks"]):  # the first block warms up and is not recorded
                self.refill(rng.getrandbits(64))
                ns = {arm: live[arm].ping() if arm == "empty" else self.time(live[arm], arm, passes, tally, after) for arm in rng.sample(sorted(live), len(live))}
                if block >= 0:
                    row["warm"].append([ns[a] for a in ARMS])
                    row["empty"] += [ns["empty"]] if wall else []
        except Fault as e:
            if e.arm == "baseline" or not self.kernel:  # a protected program that fails settles nothing
                raise Refuse(f"{e}. No comparison is possible") from None
            row["fault"] = str(e)
        finally:
            row |= watch.end(uses_gpu=not self.kernel and self.x["program"] != "memory")
            for p in live.values():
                p.close()
        if not self.kernel:
            row["facts"] = self.seen
        if len(tally) == 2:
            row["errors"] = {a: {"worst": t["worst"], "rms": (t["sum"] / t["n"]) ** 0.5} for a, t in tally.items()}
        return row

    def sustained(self, secret: str, index: int, seconds: float) -> dict:
        """Each arm alone for `seconds`, one after the other. Returns nanoseconds per batch in order."""
        rng = stream(secret, f"sustained {index}")
        row = {"order": rng.sample(ARMS, 2), "seconds": seconds}
        for arm in row["order"]:
            if self.kernel:
                self.fresh_memory()
            p, times, tally = self.start(arm), [], {}
            try:
                end = time.monotonic() + seconds
                while time.monotonic() < end:  # preparing and checking a batch keeps a core busy too
                    self.refill(rng.getrandbits(64), arm)
                    times.append(self.time(p, arm, self.plan["passes"], tally, rng))
            finally:
                p.close()
            row.setdefault("worst", {})[arm] = tally.get(arm, {}).get("worst")
            row[arm] = times
        return row


def sustained_speedup(rows: list[dict]) -> float:
    """Median over pairs of the speed ratio in the last third of each run, when heat has built up. The shared
    cost stays in, which cannot move the ratio to the other side of 1."""

    def tail(times):
        return st.median(times[-max(1, len(times) // 3):])

    return st.median(tail(r["baseline"]) / tail(r["candidate"]) for r in rows)
