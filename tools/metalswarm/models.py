"""A single shared local decoder, private agent contexts and measured token usage.

IPC is via anonymous pipes to children we launch. There is deliberately no URL option.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import random
import secrets
import selectors
import subprocess
import sys
import time
from pathlib import Path

from .common import (
    HERE,
    MACHINE,
    SCHEDULE,
    Blocked,
    Invalid,
    canonical,
    clean_env,
    digest,
    lock,
    require,
    sha,
    strict_loads,
)
from .local.stage import cache_shard
from .monitor import problems, sample
from .trials import Interrupted, available

WEIGHTS = Path("/Volumes/Untitled/met4l_streaming")
TOKENIZER = Path.home() / ".cache/huggingface/hub/models--deepseek-ai--DeepSeek-V2-Lite/snapshots"
TOKEN_PYTHON = Path.home() / ".local/share/uv/tools/earshot/bin/python3.13"


def local_path(value):
    require(value and "://" not in str(value) and not str(value).startswith("//"), "local files only")
    file = Path(value).expanduser().resolve()
    require(file.is_file(), "missing " + str(file))
    return file


def files_for(kind, model=None, tokenizer=None, tokenizer_python=None):
    if kind == "gguf":
        file = local_path(model)
        with file.open("rb") as src:
            require(src.read(4) == b"GGUF", "invalid GGUF")
        return dict(weights=file)
    if kind == "met4l":
        folder = Path(model or WEIGHTS).expanduser().resolve()
        tok = tokenizer or next(iter(sorted(TOKENIZER.glob("*/tokenizer.json"))), None)
        python = tokenizer_python or (TOKEN_PYTHON if TOKEN_PYTHON.exists() else sys.executable)
        # Keep the venv path. Resolving the symlink would drop the installed package.
        python = Path(python).expanduser().absolute()
        require(python.is_file() and os.access(python, os.X_OK), "tokenizer runtime")
        return dict(
            resident=local_path(folder / "dsv2lite-resident.mn"),
            experts=local_path(folder / "routed_experts.bin"),
            tokenizer=local_path(tok),
            python=python,
        )
    require(kind == "apple", "choose a direct local runtime")
    return {}


def describe(kind, runtime, files):
    sources = {}
    for name, file in files.items():
        stat = file.stat()
        sources[name] = dict(file=str(file), size=stat.st_size, mtime=stat.st_mtime_ns, sha256=sha(file))
    return dict(
        backend=kind,
        model={
            "met4l": "DeepSeek-V2-Lite Q4 / met4L CPU",
            "gguf": files["weights"].name if kind == "gguf" else "",
            "apple": "SystemLanguageModel.default (on device)",
        }[kind],
        runtime=runtime,
        files=sources,
        concurrency=1,
        local=True,
        max_tokens=SCHEDULE["model_tokens_per_decision"],
        communication="stdio",
    )


class Pipe:
    def __init__(self, args, log, *, pass_fds=()):
        self.buf = bytearray()
        env = clean_env() | {"VECLIB_MAXIMUM_THREADS": "3", "TOKENIZERS_PARALLELISM": "false"}
        with log.open("ab") as output:
            self.proc = subprocess.Popen(
                list(map(str, args)),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=output,
                env=env,
                bufsize=0,
                start_new_session=True,
                pass_fds=pass_fds,
            )

    def send(self, data):
        while data:
            sent = self.proc.stdin.write(data)
            require(sent, "model pipe closed")
            data = data[sent:]

    def receive(self, until, size=None, beat=None):
        with selectors.DefaultSelector() as selector:
            selector.register(self.proc.stdout, selectors.EVENT_READ)
            while True:
                if size is not None and len(self.buf) >= size:
                    break
                if size is None and b"\n" in self.buf:
                    size = self.buf.index(10) + 1
                    break
                left = until - time.time()
                if left <= 0:
                    raise Blocked("model timeout")
                if not selector.select(min(5, left)):
                    if beat:
                        beat()
                    continue
                block = os.read(self.proc.stdout.fileno(), 65536)
                if not block:
                    raise Blocked(f"model pipe closed, exit {self.proc.wait(timeout=2)}")
                self.buf.extend(block)
                require(len(self.buf) <= 1048576, "unbounded model output")
        result = bytes(self.buf[:size])
        del self.buf[:size]
        return result

    def close(self):
        with contextlib.suppress(OSError):
            self.proc.stdin.close()
        if self.proc.poll() is None:
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
        self.proc.stdout.close()


class LocalModel:
    """One process per loaded model, serialized via the machine lock."""

    def __init__(self, manifest, log):
        self.manifest = manifest
        self.log = Path(log)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.kind = manifest["backend"]
        self.binary = Path(manifest["runtime"]["binary"])
        self.files = {k: Path(d["file"]) for k, d in manifest["files"].items()}
        self.model = self.tokens = self.cache = None
        self.hot_slots = 0

    def stage(self, folder, *, reserve=7, heartbeat=None):
        require(
            self.kind == "met4l" and self.cache is None and self.model is None,
            "staging requires idle met4L",
        )
        self.cache, receipt = cache_shard(
            folder, self.manifest["files"]["experts"], reserve=reserve, beat=heartbeat
        )
        return receipt

    def dispose(self):
        try:
            self.close()
        finally:
            if self.cache is not None:
                self.cache.close()
                self.cache = None

    def verify(self):
        require(sha(self.binary) == self.manifest["runtime"]["hash"], "model adapter drift")
        for k, f in self.files.items():
            stat = f.stat()
            entry = self.manifest["files"][k]
            require(
                stat.st_mtime_ns == entry["mtime"] and stat.st_size == entry["size"], "model file changed"
            )

    def start(self, until, heartbeat=None):
        self.verify()
        if self.kind == "apple" or self.model is not None:
            return
        args = [self.binary]
        pass_fds = ()
        if self.kind == "met4l":
            self.tokens = Pipe(
                [self.files["python"], "-I", "-B", HERE / "local/tokenizer.py", self.files["tokenizer"]],
                self.log,
            )
            experts = self.files["experts"]
            if self.cache is not None:
                fd = self.cache.fileno()
                pass_fds = (fd,)
                experts = f"/dev/fd/{fd}"
            args.extend((self.files["resident"], experts))
            self.hot_slots = 0
            if self.cache is None and self.manifest["runtime"].get("hot_slots_per_layer") == 8:
                current = sample(self.log.parent, 0.35, pressure=False)
                if current.get("available_mb", 0) >= 5500 and not problems(current, timing=False):
                    args.append("--hot8")
                    self.hot_slots = 8
        elif self.kind == "gguf":
            args.append(self.files["weights"])
        else:
            raise Invalid("local model type")
        self.model = Pipe(args, self.log, pass_fds=pass_fds)
        header = self.model.receive(until, beat=heartbeat).decode().split()
        require(
            len(header) == 2 and header[0] == "READY" and int(header[1]) > 0, "decoder did not initialize"
        )

    def close(self):
        if self.tokens:
            self.tokens.close()
            self.tokens = None
        if self.model:
            self.model.close()
            self.model = None

    def codec(self, data, until):
        self.tokens.send((canonical(data) + "\n").encode())
        return strict_loads(self.tokens.receive(until))

    def generate(self, prompt, *, seed, until, limit=512, heartbeat=None, prefix=""):
        """Must hold MACHINE for this call. Never invoke from a timed section."""
        require(len(prompt.encode()) <= 12288 and 1 <= limit <= 512, "input or token cap exceeded")
        self.start(until, heartbeat)
        if self.kind == "apple":
            proc = subprocess.run(
                [self.binary, "generate"],
                env=clean_env(),
                timeout=max(0.1, until - time.time()),
                input=prompt,
                text=True,
                capture_output=True,
            )
            data = strict_loads(proc.stdout or "{}")
            if proc.returncode or data.get("availability") != "available" or not data.get("text"):
                raise Blocked(str(data.get("availability", proc.stderr[:350])))
            return dict(
                text=data["text"],
                input_tokens=data.get("inputTokens"),
                output_tokens=data.get("outputTokens"),
            )
        if self.kind == "gguf":
            data = prompt.encode()
            self.model.send(f"{len(data)} {seed} {limit}\n".encode() + data)
            info = self.model.receive(until, beat=heartbeat)
            count, generated, nbytes = map(int, info.split())
            require(0 < generated <= limit and 0 < nbytes <= 65536, "bad model response")
            text = self.model.receive(until, nbytes, heartbeat).decode()
            return dict(text=text, input_tokens=count, output_tokens=generated)
        ids = self.codec({"prompt": prompt + prefix}, until)
        require(0 < len(ids) <= 2560 and len(ids) + limit <= 3072, "local model context too long")
        output = []
        text = ""
        traffic = prefill_bytes = 0
        t0 = time.monotonic()
        rng = random.Random(seed)
        for i in range(limit):
            batch = ids if i == 0 else output[-1:]
            self.model.send((f"{int(i == 0)} {len(batch)} " + " ".join(map(str, batch)) + "\n").encode())
            row = self.model.receive(until, beat=heartbeat).split()
            require(len(row) == 65, "short met4L output")
            if i == 0:
                prefill = time.monotonic() - t0
                prefill_bytes = int(row[0])
            traffic += int(row[0])
            choices = list(map(int, row[1::2]))
            logits = list(map(float, row[2::2]))
            require(all(math.isfinite(x) for x in logits), "bad model logit")
            selected = rng.choices(choices, weights=[math.exp((x - logits[0]) / 0.35) for x in logits])[0]
            if selected == 100001:
                break
            output.append(selected)
            text = prefix + self.codec({"ids": output}, until)
            if heartbeat:
                heartbeat()
            if len(output) >= 32 and output[-16:] == output[-32:-16]:
                break
            if text.count("\n") > 3 and len(set(text.splitlines()[-3:])) == 1:
                break
            if text.lstrip().startswith("{"):
                try:
                    json.JSONDecoder().raw_decode(text.lstrip())
                    break
                except ValueError:
                    pass
        require(text and output, "no model completion")
        return dict(
            text=text,
            input_tokens=len(ids),
            output_tokens=len(output),
            prefill_s=prefill,
            routed_bytes=traffic,
            prefill_bytes=prefill_bytes,
            hot_slots=self.hot_slots,
            decode_bytes=traffic - prefill_bytes,
            decode_steps=i,
        )


def infer(j, model, agent, task, prompt, *, prefix="", heartbeat=None):
    require(j.get("freeze") is None, "research is closed")
    available(j, timed=False, search=bool(j.get("start")), heartbeat=heartbeat)
    limit = SCHEDULE["model_tokens_per_decision"]
    seed = secrets.randbits(31)
    now = time.time()
    budget = min(
        j.get("freeze_by", float("inf")),
        j.get("deadline", float("inf")),
        now + (2700 if model.kind == "met4l" else 240),
    )
    if budget <= now:
        raise Blocked("reserved validation window")
    with lock(MACHINE):
        with j.tx():
            reserved = j.get("completion_reserved")
            require(reserved + limit <= SCHEDULE["model_completion_budget"], "model token budget exhausted")
            j.set("completion_reserved", reserved + limit)
            cid = j.db.execute(
                """INSERT INTO inference(at,agent,task,model,prompt_hash,prompt,state)
                      VALUES(?,?,?,?,?,?,'running')""",
                (
                    now,
                    agent,
                    task,
                    model.manifest["model"],
                    digest((prompt + prefix).encode()),
                    prompt + prefix,
                ),
            ).lastrowid
            j.db.execute(
                "UPDATE agents SET phase='thinking',calls=calls+1,last_seen=? WHERE id=?", (now, agent)
            )
            j.event(
                agent,
                "inference_started",
                dict(
                    id=cid,
                    task=task,
                    seed=seed,
                    concurrency=1,
                    submitted=now,
                    model_hash=digest(model.manifest),
                    request_sha256=digest((prompt + prefix).encode()),
                ),
            )
        start = time.monotonic()
        last_sample = start

        def beat():
            nonlocal last_sample
            if heartbeat:
                heartbeat()
            else:
                j.beat()
            if j.get("requested") == "stop":
                raise Interrupted("stop")
            if time.time() >= budget:
                raise Blocked("inference limit")
            if time.monotonic() - last_sample > 20:
                reading = sample(j.root)
                j.observe(reading)
                issues = problems(reading, timing=False)
                if issues:
                    raise Blocked(", ".join(issues))
                last_sample = time.monotonic()

        try:
            response = model.generate(
                prompt, seed=seed, until=budget, limit=limit, heartbeat=beat, prefix=prefix
            )
            elapsed = time.monotonic() - start
            with j.tx():
                j.db.execute(
                    """UPDATE inference SET response=?,input_tokens=?,output_tokens=?,elapsed=?,
                              state='completed' WHERE id=?""",
                    (response["text"], response["input_tokens"], response["output_tokens"], elapsed, cid),
                )
                actual = response["output_tokens"]
                if actual is not None:
                    j.set("completion_reserved", reserved + max(1, actual))
                j.db.execute(
                    "UPDATE agents SET phase='reading',last_seen=? WHERE id=?", (time.time(), agent)
                )
                j.event(
                    agent,
                    "inference_completed",
                    dict(
                        id=cid,
                        elapsed=elapsed,
                        response_sha256=digest(response["text"].encode()),
                        **{k: v for k, v in response.items() if k != "text"},
                    ),
                )
            return response["text"], cid
        except Exception as exc:
            model.close()
            with j.tx():
                j.db.execute(
                    """UPDATE inference SET state='failed',error=?,elapsed=? WHERE id=?""",
                    (str(exc), time.monotonic() - start, cid),
                )
                j.db.execute("UPDATE agents SET phase='failed',failures=failures+1 WHERE id=?", (agent,))
                j.event(agent, "inference_failed", dict(id=cid, error=str(exc)))
            raise
