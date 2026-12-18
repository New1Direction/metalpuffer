"""One benchmark run as the analysis sees it: the runner's outside measurements, the engine's own training log and
the evaluations of its checkpoints, turned into the per-run metrics of BENCHMARK_PLAN.md (section 8).

Clocks:
- **Outside clock:** time.time() at launch and exit, and checkpoint modification times. Every primary time uses it.
- **MetalPuffer's clock** (elapsed_s in its JSONL log) starts just before its training loop (src/ppo.mm), after
  setup and shader compilation.
- **PufferLib's clock** (uptime in its run log) starts at its start_time (src/pufferl.cu). It is moved forward by
  the time each CUDA graph capture takes, so it leaves capture out.

Metrics:
- **steady_sps:** agent steps per second of engine time, between the first log point at or after 10% of the budget
  and the last point. MetalPuffer logs every iteration; PufferLib logs binned means of agent_steps and uptime.
- **end_to_end_sps:** the budget divided by process wall time. Only for a run that finished.
- **training_s, non_training_s:** the engine clock at its last log point, and the rest of the process wall time
  (setup, compilation, final saves and teardown).
- **startup_s:** from launch to the zero of the engine's clock, anchored on the first checkpoint: its file time minus
  the engine time at its step.
- **time_to(T):** primary, from launch to the modification time of the first checkpoint whose curve score reaches
  T. A run where no checkpoint reaches T is censored at exit. The secondary time subtracts startup_s. A checkpoint
  without a score (non-finite logits, amendment 1) reaches nothing.
- **engine_time_to(T):** the engine clock at that checkpoint's step (amendment 11). A run where no checkpoint
  reaches T is censored at its clock's last log point.
- **train_return_end:** the training episode return the engine logged last (TRAIN_RETURN_KEY). Descriptive, and
  not in the plan: it shows whether a run without evaluations, such as Track A's, learned at all.
- **peak_memory_bytes:** the physical footprint where it was measured (macOS, amendment 1), otherwise the resident
  set. CUDA device memory comes from the GPU samplers.

Lost file times (amendment 11): a copy can truncate checkpoint file times to whole seconds, which says nothing
within a run of 1 to 3 s. A session declares this in TIMES_LOST_FILE, and its runs load with times_lost set. Then:
- **time_to(T)** is a bound, not a measurement. Lower: the engine clock at the checkpoint, since the clock cannot
  start before launch. Upper: that, plus all of the run's time outside its clock.
- **startup_s** is not measurable.
- **offset_window:** the whole seconds that survived allow a window of offsets from launch to the clock's zero. It
  checks the reconstruction (times_consistent) and enters no time.
"""

from __future__ import annotations

import bisect
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner import logs, upstream  # noqa: E402

STEADY_FROM = 0.1  # the steady-state window starts at this fraction of the budget
TIMES_LOST_FILE = "times_lost.json"  # in a session directory: a copy truncated its checkpoint file times (amendment 11)
LOWER, UPPER = "lower", "upper"  # amendment 11's two bounds on a time from launch whose file time was lost


def steady_rate(log_points: Sequence[tuple[int, float]], budget_steps: int) -> float | None:
    """Agent steps per second of engine time from the first (steps, engine seconds) point at or after STEADY_FROM of
    the budget to the last point; None without such a window."""
    start = next((p for p in log_points if p[0] >= STEADY_FROM * budget_steps), None)
    if start is None:
        return None
    end = log_points[-1]
    return (end[0] - start[0]) / (end[1] - start[1]) if end[1] > start[1] else None
# Each engine's training episode return in its own log. In Breakout an episode's return is its score.
# MetalPuffer: ep_return, the mean over its most recent finished episodes (src/ppo.mm). PufferLib: the env's
# episode_return, averaged over the episodes of a logging interval (pufferl.cu prefixes env stats with "env/").
TRAIN_RETURN_KEY = {"metalpuffer": "ep_return", "pufferlib": "env/episode_return"}
PUFFER_METRICS = "metrics"


@dataclass(frozen=True)
class Checkpoint:
    steps: int
    mtime: float
    final: bool
    score: float | None  # curve protocol; None when the policy could not be scored


@dataclass(frozen=True)
class Native:
    """The run's final checkpoint played in its own engine's env (runner/native_eval.py, BENCHMARK_PLAN.md amendment
    5). Every field is None when the policy could not be scored."""
    score: float | None  # mean score over the final protocol's envs, in the engine's own env
    reference_score: float | None  # the same envs and draws in the reference env
    envs: int | None
    diverged: int | None  # envs whose two copies parted
    median_step: int | None  # the median step after which they parted; None when none did


@dataclass(frozen=True)
class Run:
    job_id: str
    engine: str
    kind: str
    seed: int
    batch: int
    budget_steps: int
    launch_wall: float
    exit_wall: float
    wall_s: float
    returncode: int
    killed_reason: str | None
    user_cpu_s: float
    sys_cpu_s: float
    max_rss_bytes: int
    peak_footprint_bytes: int | None
    log_points: tuple[tuple[int, float], ...]  # (agent steps, engine clock in seconds)
    engine_metrics: dict  # the engine's own log, by key
    checkpoints: tuple[Checkpoint, ...]
    final_score: float | None
    config_args: tuple[str, ...] = ()  # the job's engine arguments beyond the track's own
    resolved: dict = field(default_factory=dict)  # PufferLib: the configuration its run log says it resolved
    native: Native | None = None  # amendment 5's native evaluation, when the run has one
    times_lost: bool = False  # amendment 11: the checkpoints' file times kept only their whole second

    @property
    def completed(self) -> bool:
        return self.returncode == 0 and self.killed_reason is None

    @property
    def peak_memory_bytes(self) -> int:
        return self.peak_footprint_bytes if self.peak_footprint_bytes is not None else self.max_rss_bytes

    @property
    def cpu_use(self) -> float:
        return (self.user_cpu_s + self.sys_cpu_s) / self.wall_s

    @property
    def training_s(self) -> float | None:
        return self.log_points[-1][1] if self.log_points else None

    @property
    def non_training_s(self) -> float | None:
        return self.wall_s - self.training_s if self.training_s is not None else None

    @property
    def train_return_end(self) -> float | None:
        """The training episode return the engine logged last: its own figure, not the evaluator's."""
        values = self.engine_metrics.get(TRAIN_RETURN_KEY.get(self.engine, ""), [])
        return float(values[-1]) if values and values[-1] is not None else None

    @property
    def steady_sps(self) -> float | None:
        return steady_rate(self.log_points, self.budget_steps)

    @property
    def end_to_end_sps(self) -> float | None:
        return self.budget_steps / self.wall_s if self.completed else None

    def engine_time_at(self, steps: int) -> float | None:
        """The engine clock at a step count, interpolated between log points. Zero steps at zero seconds is a point
        of every clock, so a step count before the first log point is timed at a steady rate from the clock's zero
        (amendment 11). None without a log, and past its last point."""
        points = self.log_points
        if points and points[0][0] > 0:
            points = ((0, 0.0), *points)
        xs = [p[0] for p in points]
        i = bisect.bisect_left(xs, steps)
        if i < len(xs) and xs[i] == steps:
            return points[i][1]
        if i == 0 or i == len(xs):
            return None
        (s0, t0), (s1, t1) = points[i - 1], points[i]
        return t0 + (t1 - t0) * (steps - s0) / (s1 - s0)

    @property
    def has_engine_times(self) -> bool:
        """Whether the run's log times every one of its checkpoints."""
        return all(self.engine_time_at(c.steps) is not None for c in self.checkpoints)

    def _engine_time(self, ck: Checkpoint) -> float:
        engine_t = self.engine_time_at(ck.steps)
        if engine_t is None:
            raise ValueError(f"{self.job_id}: no engine clock at the checkpoint of {ck.steps} steps")
        return engine_t

    @property
    def startup_s(self) -> float | None:
        if not self.checkpoints or self.times_lost:
            return None
        first = self.checkpoints[0]
        engine_t = self.engine_time_at(first.steps)
        return first.mtime - engine_t - self.launch_wall if engine_t is not None else None

    @property
    def offset_upper_s(self) -> float | None:
        """The most the engine clock's zero can trail the launch: all of the run's time outside its clock."""
        return self.exit_wall - self.launch_wall - self.training_s if self.training_s is not None else None

    def checkpoint_time(self, ck: Checkpoint, bound: str = LOWER) -> float:
        """Seconds from launch to the checkpoint's write: its file time, or the named bound when the file times
        were lost (amendment 11)."""
        if not self.times_lost:
            return ck.mtime - self.launch_wall
        return self._engine_time(ck) + (self.offset_upper_s if bound == UPPER else 0.0)

    def first_reaching(self, threshold: float) -> Checkpoint | None:
        return next((c for c in self.checkpoints if c.score is not None and c.score >= threshold), None)

    def time_to(self, threshold: float, secondary: bool = False, bound: str = LOWER) -> tuple[float, int]:
        """(time, event): event 1 when a checkpoint reached the threshold, 0 when censored at exit. `bound` matters
        only to a run whose file times were lost."""
        hit = self.first_reaching(threshold)
        t, event = (self.checkpoint_time(hit, bound), 1) if hit else (self.exit_wall - self.launch_wall, 0)
        if secondary:
            if self.startup_s is None:
                raise ValueError(f"{self.job_id}: no startup time to subtract")
            t -= self.startup_s
        return t, event

    def engine_time_to(self, threshold: float) -> tuple[float, int]:
        """(engine clock, event): the clock at the first checkpoint that reached the threshold, or censored at the
        clock's last log point (at zero for a run without a log)."""
        hit = self.first_reaching(threshold)
        return (self._engine_time(hit), 1) if hit else (self.training_s or 0.0, 0)

    @property
    def offset_window(self) -> tuple[float, float] | None:
        """For a run whose file times were lost: the offsets from launch to the engine clock's zero that put every
        checkpoint inside the whole second its file time kept, as [lo, hi). None when the times were measured."""
        if not self.times_lost or not self.checkpoints:
            return None
        written = [(c.mtime - self.launch_wall, self._engine_time(c)) for c in self.checkpoints]
        return max(second - t for second, t in written), min(second + 1.0 - t for second, t in written)

    @property
    def times_consistent(self) -> bool:
        """Whether some offset the bounds allow (0 to offset_upper_s) fits every surviving whole second."""
        window = self.offset_window
        if window is None:
            return True
        lo, hi = window
        return lo < hi and hi > 0.0 and lo <= self.offset_upper_s

    @property
    def second_changes(self) -> tuple[int, ...]:
        """The steps of each checkpoint whose file time is in a later second than the checkpoint before it."""
        cks = self.checkpoints
        return tuple(b.steps for a, b in zip(cks, cks[1:]) if int(b.mtime) > int(a.mtime))

    def steps_to(self, threshold: float) -> int | None:
        hit = self.first_reaching(threshold)
        return hit.steps if hit else None


def _metal_log(run_dir: Path) -> tuple[tuple[tuple[int, float], ...], dict]:
    path = run_dir / "train.jsonl"
    if not path.exists():
        return (), {}
    records = logs.read_jsonl(path).records
    points = tuple((int(r["steps"]), float(r["elapsed_s"])) for r in records)
    keys = records[-1].keys() if records else []
    return points, {k: [r.get(k) for r in records] for k in keys}


def parse_puffer_metrics(text: str) -> dict[str, list[float]]:
    """The [metrics] section of a PufferLib run log: each key's comma-separated values."""
    metrics: dict[str, list[float]] = {}
    in_metrics = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("[") and line.endswith("]"):
            in_metrics = line[1:-1].strip() == PUFFER_METRICS
        elif in_metrics and "=" in line:
            key, _, values = line.partition("=")
            metrics[key.strip()] = [float(v) for v in values.split(",") if v.strip()]
    return metrics


def _puffer_log(run_dir: Path, job_id: str) -> tuple[tuple[tuple[int, float], ...], dict, dict]:
    path = run_dir / "logs" / "breakout" / f"{job_id}.ini"
    if not path.exists():
        return (), {}, {}
    text = path.read_text()
    metrics = parse_puffer_metrics(text)
    steps, uptime = metrics.get("agent_steps", []), metrics.get("uptime", [])
    return tuple((int(s), float(t)) for s, t in zip(steps, uptime)), metrics, upstream.parse_run_log(text)


def _evaluations(run_dir: Path) -> tuple[tuple[Checkpoint, ...], float | None]:
    path = run_dir / "evals.json"
    if not path.exists():
        return (), None
    evals = json.loads(path.read_text())
    cks = tuple(Checkpoint(int(c["steps"]), float(c["mtime"]), bool(c["final"]),
                           c["curve"].get("score_mean") if "curve" in c else None)
                for c in sorted(evals["checkpoints"], key=lambda c: c["steps"]))
    final = evals.get("final_eval")
    return cks, (final["result"].get("score_mean") if final else None)


def _native(run_dir: Path) -> Native | None:
    path = run_dir / "native.json"
    if not path.exists():
        return None
    doc = json.loads(path.read_text())
    result, divergence = doc["report"].get("result"), doc.get("divergence")
    if result is None or divergence is None:
        return Native(None, None, None, None, None)
    return Native(result["native"]["score_mean"], result["reference"]["score_mean"], int(divergence["envs"]),
                  int(divergence["diverged"]), divergence["median_step"])


def load_run(run_dir: Path, budget_steps: int, times_lost: bool = False) -> Run:
    info = json.loads((run_dir / "job.json").read_text())
    job, rec = info["job"], info["record"]
    if job["engine"] == "metalpuffer":
        (points, metrics), resolved = _metal_log(run_dir), {}
    else:
        points, metrics, resolved = _puffer_log(run_dir, job["job_id"])
    checkpoints, final_score = _evaluations(run_dir)
    return Run(job_id=job["job_id"], engine=job["engine"], kind=job["kind"], seed=int(job["seed"]),
               batch=int(job["batch"]), budget_steps=budget_steps, launch_wall=float(rec["launch_wall"]),
               exit_wall=float(rec["exit_wall"]), wall_s=float(rec["wall_s"]), returncode=int(rec["returncode"]),
               killed_reason=rec.get("killed_reason"), user_cpu_s=float(rec["user_cpu_s"]),
               sys_cpu_s=float(rec["sys_cpu_s"]), max_rss_bytes=int(rec["max_rss_bytes"]),
               peak_footprint_bytes=rec.get("peak_footprint_bytes"), log_points=points, engine_metrics=metrics,
               checkpoints=checkpoints, final_score=final_score, config_args=tuple(job.get("config_args", ())),
               resolved=resolved, native=_native(run_dir), times_lost=times_lost)


@dataclass(frozen=True)
class Session:
    runs: tuple[Run, ...]
    interrupted: list[str]  # attempts set aside by the runner; reported, not analysed


def _checked_times(run: Run, session_dir: Path) -> Run:
    """run, once its checkpoint times agree with what its session says of them (amendment 11)."""
    if run.times_lost:
        kept = [c.steps for c in run.checkpoints if c.mtime != int(c.mtime)]
        if kept:
            raise SystemExit(f"{session_dir}: {TIMES_LOST_FILE} says the checkpoint file times were truncated, but "
                             f"{run.job_id} has {len(kept)} with a sub-second part")
        return run
    early = [c.steps for c in run.checkpoints if c.mtime < run.launch_wall]
    if early:
        raise SystemExit(f"{session_dir}: {run.job_id} has {len(early)} checkpoints timed before its launch. If a "
                         f"copy truncated the file times, say so in {session_dir / TIMES_LOST_FILE} "
                         "(BENCHMARK_PLAN.md amendment 11)")
    return run


def load_session(session_dir: Path, budget_for: Callable[[int], int]) -> Session:
    """Every finished run in a session directory. budget_for maps a run's batch to its step budget. A session with
    TIMES_LOST_FILE loads its runs with times_lost set."""
    times_lost = (session_dir / TIMES_LOST_FILE).exists()
    loaded, interrupted = [], []
    for run_dir in sorted(p for p in session_dir.iterdir() if p.is_dir()):
        if ".interrupted-" in run_dir.name:
            interrupted.append(run_dir.name)
        elif (run_dir / "job.json").exists():
            batch = json.loads((run_dir / "job.json").read_text())["job"]["batch"]
            loaded.append(_checked_times(load_run(run_dir, budget_for(int(batch)), times_lost), session_dir))
    return Session(tuple(loaded), interrupted)
