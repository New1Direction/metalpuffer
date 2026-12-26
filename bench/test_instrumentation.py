#!/usr/bin/env python3
"""Tests for the measurement additions: trained_sps and the opt-in per-kernel GPU profile.

Run from the repo root after `make`:  python3 -m unittest bench/test_instrumentation.py -v
Each test runs a short training (about 1 s) on the GPU.
"""
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "metalpuffer"
COMMON = ["--arch", "mlp", "--layers", "1", "--hidden", "64", "--epochs", "1", "--no-tui",
          "--num-envs", "2048", "--bptt", "16", "--total-steps", "3000000"]
SINGLE = ["--env", "squared", "--minibatches", "1"] + COMMON
SELF_PLAY = ["--env-metal", "examples/gpu_duel_arena.metal", "--self-play", "--minibatches", "2"] + COMMON
PROFILE_ROW = re.compile(r"^\[profile\]\s+(\w+)\s+([\d.]+) ms/iter\s+([\d.]+)%", re.M)
PROFILE_SUM = re.compile(r"^\[profile\] sum\s+([\d.]+) ms/iter \| command buffers\s+([\d.]+) ms/iter \| "
                         r"coverage\s+([\d.]+)%", re.M)


def run(args: list[str], env_extra: dict[str, str] | None = None) -> tuple[str, list[dict]]:
    """Run metalpuffer with a JSONL log; return (stdout+stderr, parsed log records)."""
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "log.jsonl"
        env = dict(os.environ)
        for key in ("MP_PROFILE_KERNELS", "MP_CPU_SHARE", "MP_CPU_LAG", "MP_CPU_THREADS", "MP_CPU_SHARE_DEBUG"):
            env.pop(key, None)
        env.update(env_extra or {})
        proc = subprocess.run([str(BIN), *args, "--log", str(log)], cwd=REPO, env=env,
                              capture_output=True, text=True, timeout=300, check=False)
        out = proc.stdout + proc.stderr
        if proc.returncode != 0:
            raise AssertionError(f"metalpuffer exited {proc.returncode}:\n{out[-2000:]}")
        recs = [json.loads(ln) for ln in log.read_text().splitlines() if ln.strip()]
    return out, recs


def final_line(out: str) -> str:
    lines = [ln for ln in out.splitlines() if "[metalpuffer] Finished" in ln]
    if not lines:
        raise AssertionError("no final summary line in output")
    return lines[-1]


def int_field(line: str, name: str) -> int:
    m = re.search(rf"{name}=(\d+)", line)
    if not m:
        raise AssertionError(f"'{name}=' missing from: {line}")
    return int(m.group(1))


class TrainedSpsTests(unittest.TestCase):
    def test_single_agent_trained_sps_equals_sps_in_every_log_record(self) -> None:
        _, recs = run(SINGLE)
        self.assertGreater(len(recs), 10)
        for rec in recs:
            self.assertIn("trained_sps", rec)
            self.assertAlmostEqual(rec["trained_sps"], rec["sps"], delta=1.0 + 1e-6 * rec["sps"])

    def test_self_play_trained_sps_is_half_of_sps(self) -> None:
        _, recs = run(SELF_PLAY)
        self.assertGreater(len(recs), 10)
        for rec in recs:
            self.assertAlmostEqual(rec["trained_sps"], rec["sps"] / 2.0, delta=1.0 + 1e-6 * rec["sps"])

    def test_final_line_reports_trained_sps_next_to_total_sps(self) -> None:
        out, _ = run(SELF_PLAY)
        line = final_line(out)
        total = int_field(line, "Total SPS")
        trained = int_field(line, "Trained SPS")
        self.assertAlmostEqual(trained, total / 2.0, delta=1.5)


class KernelProfileTests(unittest.TestCase):
    def test_profile_is_silent_unless_enabled(self) -> None:
        out, _ = run(SINGLE)
        self.assertNotIn("[profile]", out)

    def assert_profile(self, out: str, required: set[str]) -> dict[str, float]:
        rows = {name: float(ms) for name, ms, _ in PROFILE_ROW.findall(out)}
        missing = required - rows.keys()
        self.assertFalse(missing, f"profile rows missing {missing}; got {sorted(rows)}")
        for name in required:
            self.assertGreater(rows[name], 0.0, name)
        m = PROFILE_SUM.search(out)
        if m is None:
            self.fail("profile sum line missing")
        coverage = float(m.group(3))
        self.assertGreaterEqual(coverage, 80.0)
        self.assertLessEqual(coverage, 101.0)
        return rows

    def test_cpu_rollout_profile_preserves_the_update(self) -> None:
        # With CPU games, only GAE and training run on the GPU. The command
        # window contains no CPU gradient split or GPU rollout.
        args = ["--env", "breakout", "--backend", "cpu", "--arch", "mingru", "--hidden", "128",
                "--layers", "2", "--num-envs", "256", "--minibatches", "1", "--epochs", "1",
                "--bptt", "32", "--total-steps", "98304", "--seed", "5", "--no-tui"]
        with tempfile.TemporaryDirectory() as folder:
            plain, profiled = Path(folder) / "plain.bin", Path(folder) / "profiled.bin"
            run([*args, "--save", str(plain)])
            out, _ = run([*args, "--save", str(profiled)], {"MP_PROFILE_KERNELS": "1"})
            self.assertGreater(plain.stat().st_size, 0)
            self.assertEqual(plain.read_bytes(), profiled.read_bytes())
        self.assertRegex(out, PROFILE_SUM)
        self.assertIn("between buffers 0.000000 ms/iter", out)
        self.assertNotIn("[profile] dropped:", out)
        self.assertNotIn("invalid command windows", out)
        self.assertNotIn("rollout_net", {name for name, _, _ in PROFILE_ROW.findall(out)})

    def test_single_agent_profile_times_each_hot_kernel(self) -> None:
        # At 2048 envs our specialized rollout + flash_ppo take only 0.79 ms/iter across 40 profiled encoders,
        # so the fixed ~4.5 us hardware gaps between stage-boundary timestamped encoders reach ~19-22% of cmdbuf time.
        args = SINGLE + ["--num-envs", "8192", "--total-steps", str(20 * 8192 * 16)]
        out, _ = run(args, {"MP_PROFILE_KERNELS": "1"})
        rows = self.assert_profile(out, {"rollout_net", "env_step", "gae", "adv_stats", "flash_ppo",
                                         "flash_reduce", "grad_norm", "adamw"})
        self.assertGreater(rows["flash_ppo"], rows["adamw"])

    def test_self_play_profile_times_the_opponent_separately(self) -> None:
        # Config B's real batch (8192 slots), 20 iterations: at 2048 slots the fixed gaps between ~60 tiny
        # encoders are a third of the iteration and would hide a genuinely missing kernel.
        args = SELF_PLAY + ["--num-envs", "8192", "--total-steps", str(20 * 8192 * 16)]
        out, _ = run(args, {"MP_PROFILE_KERNELS": "1"})
        self.assert_profile(out, {"rollout_net", "rollout_opp", "env_step", "flash_ppo", "adamw"})


if __name__ == "__main__":
    unittest.main()
