"""Tests for parity/run_squared_parity.py, the Squared battery driver, with a stand-in harness (no GPU needed).

Run from the repository root: python3 bench/cross-platform/tests/test_run_squared_parity.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

XP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(XP / "parity"))

import run_squared_parity as rsp  # noqa: E402

# Prints a harness report for its arguments. FAKE_MISMATCH=<mode>:<policy> makes that run differ in one reward;
# FAKE_SETUP_ERROR makes every run fail to start.
FAKE_HARNESS = r'''#!/usr/bin/env python3
import json, os, sys
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
if os.environ.get("FAKE_SETUP_ERROR"):
    sys.stderr.write("cannot load plugin\n")
    sys.exit(2)
mode, policy = args["--mode"], args.get("--policy", "random")
if mode == "exhaustive":
    envs, steps = 121 * 120 * 34 * 5, 1
else:
    envs, steps = int(args["--envs"]), int(args["--steps"])
n = envs * steps
bad = os.environ.get("FAKE_MISMATCH") == f"{mode}:{policy}"
fields = dict.fromkeys(["r", "c", "tick", "rng", "target", "obs", "obs_padding", "reward", "terminal"], 0)
if bad:
    fields["reward"] = 1
kinds = {"target": 3, "timeout": 2, "out_of_bounds": 1, "unexplained": 0, "missed": 0, "reward_inconsistent": 0}
result = {"transitions": n, "exact_transitions": n - bad, "mismatch_by_field": fields,
          "reference_invariant_violations": 0, "episodes": {"reference": 6, "plugin": 6},
          "mean_return": {"reference": 0.5, "plugin": 0.5}, "mean_length": {"reference": 9.0, "plugin": 9.0},
          "mean_perf": {"reference": 0.5, "plugin": 0.5},
          "terminal_kinds": {"reference": kinds, "plugin": kinds}}
if mode == "free":
    result.update({"envs_never_diverged": envs - bad, "first_divergence_step": 7 if bad else None})
print(json.dumps({"ok": not bad, "mode": mode, "obs": args.get("--obs", "fp16"), "result": result}))
sys.exit(1 if bad else 0)
'''


class BatteryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.harness = self.dir / "squared_parity"
        self.harness.write_text(FAKE_HARNESS)
        self.harness.chmod(self.harness.stat().st_mode | stat.S_IXUSR)
        self.out = self.dir / "out"
        os.environ.pop("FAKE_MISMATCH", None)
        os.environ.pop("FAKE_SETUP_ERROR", None)

    def tearDown(self) -> None:
        os.environ.pop("FAKE_MISMATCH", None)
        os.environ.pop("FAKE_SETUP_ERROR", None)
        self.tmp.cleanup()

    def battery(self) -> None:
        argv = ["run_squared_parity", "--no-build", "--harness", str(self.harness), "--out", str(self.out)]
        with contextlib.redirect_stdout(io.StringIO()):
            rsp.main(argv[1:])

    def report(self) -> dict:
        return json.loads((self.out / "parity_report.json").read_text())

    def test_the_battery_covers_both_observation_formats_and_every_mode(self) -> None:
        runs = rsp.plan()
        self.assertEqual(len(runs), 15)
        for obs in ("fp16", "fp32"):
            names = {r["name"] for r in runs if r["name"].endswith(obs)}
            expected = {f"{m}_{p}_{obs}" for m in ("lockstep", "free") for p in ("random", "sticky", "seeker")}
            self.assertEqual(names, expected | {f"exhaustive_{obs}"})
        self.assertIn("lockstep_seeker_partial_threadgroup", {r["name"] for r in runs})

    def test_an_exact_battery_is_reported_with_its_totals_and_sealed(self) -> None:
        self.battery()
        report = self.report()
        summary = report["summary"]
        self.assertTrue(summary["all_exact"])
        self.assertEqual(summary["runs"], 15)
        per_obs = 6 * 4096 * 256 + 121 * 120 * 34 * 5
        self.assertEqual(summary["transitions"], 2 * per_obs + 1000 * 64)
        self.assertEqual(summary["mismatched_transitions"], 0)
        self.assertEqual(report["status"]["cuda_parity"], "not applicable: PufferLib has no CUDA Squared")
        listed = {line.split("  ", 1)[1] for line in (self.out / "SHA256SUMS").read_text().splitlines()}
        self.assertEqual(listed, {p.name for p in self.out.iterdir()} - {"SHA256SUMS"})
        self.assertEqual(len(listed), 16)  # 15 runs and the report

    def test_a_mismatch_fails_the_battery_but_is_still_reported(self) -> None:
        os.environ["FAKE_MISMATCH"] = "free:sticky"
        with self.assertRaises(SystemExit) as stop:
            self.battery()
        self.assertIn("free_sticky_fp16", str(stop.exception))
        report = self.report()
        self.assertFalse(report["summary"]["all_exact"])
        failed = {r["name"]: r["reasons"] for r in report["runs"] if r["verdict"] == "fail"}
        self.assertEqual(set(failed), {"free_sticky_fp16", "free_sticky_fp32"})
        self.assertTrue(any("reward" in reason for reason in failed["free_sticky_fp16"]))
        self.assertTrue(any("diverged" in reason for reason in failed["free_sticky_fp16"]))

    def test_a_harness_that_cannot_start_stops_the_battery_without_a_report(self) -> None:
        os.environ["FAKE_SETUP_ERROR"] = "1"
        with self.assertRaises(SystemExit) as stop:
            self.battery()
        self.assertIn("cannot load plugin", str(stop.exception))
        self.assertFalse((self.out / "parity_report.json").exists())


if __name__ == "__main__":
    unittest.main()
