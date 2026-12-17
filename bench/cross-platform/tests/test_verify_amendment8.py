"""Tests for verify.py's reading under BENCHMARK_PLAN.md amendment 8. A CUDA session whose parity gate failed becomes
comparable when a separate parity-only session passed the amended battery: at the pinned PufferLib, on the same
machine configuration, from committed code whose parity sources are this checkout's.

Run from the repository root: python3 bench/cross-platform/tests/test_verify_amendment8.py
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

XP = Path(__file__).resolve().parents[1]
REPO = XP.parents[1]
sys.path.insert(0, str(XP))
sys.path.insert(0, str(XP / "parity"))

import run_breakout_parity as bp  # noqa: E402
import verify  # noqa: E402
from runner import session, upstream  # noqa: E402


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


HEAD = git("rev-parse", "HEAD")
FIRST_COMMIT = git("rev-list", "--max-parents=0", "HEAD").split("\n")[0]  # before the benchmark existed
REPORT = "parity/20261217T200000Z/parity_report.json"
MACHINE = {
    "nvidia_smi_csv": {"stdout": "name, driver_version, memory.total\nNVIDIA GeForce RTX 5090, 580.178.04, 32607 MiB"},
    "uname": {"stdout": "Linux 6.8.0-49-generic #49-Ubuntu SMP x86_64"},
    "os_release": {"stdout": 'PRETTY_NAME="Ubuntu 24.04.1 LTS"'},
    "nvcc": {"stdout": "Cuda compilation tools, release 12.8, V12.8.93"},
    "gcc": {"stdout": "gcc (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0"},
    "cpu": {"stdout": "Architecture: x86_64\nModel name: AMD Ryzen 7 7800X3D 8-Core Processor\n"
                      "CPU(s) scaling MHz: 47%"},
}


def measured_or_pass(expect: str) -> str:
    return "measured" if expect in ("measure", "equivalent") else "pass"


@unittest.skipUnless(HEAD, "needs the repository's git history")
class AmendmentFixture(unittest.TestCase):
    """A failed-gate CUDA session and a passing parity-only session of amendment 8's battery, on one machine."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.original, self.amended = Path(tmp.name) / "cuda-original", Path(tmp.name) / "cuda-amended"
        pin = upstream.pin()
        fetch = {**pin, "head": pin["commit"], "files_verified": len(upstream.read_manifest(upstream.MANIFEST)[1])}
        self.original_state = {"engine": "pufferlib", "stages": {
            "doctor": {"environment": MACHINE}, "fetch": fetch,
            "parity": {"passed": False, "summary": {"matched_all_exact": False}}}}
        self.state = {"engine": "pufferlib", "metalpuffer_git": {"commit": HEAD, "status_porcelain": ""}, "stages": {
            "doctor": {"environment": copy.deepcopy(MACHINE)}, "fetch": dict(fetch), "build": {},
            "parity": {"passed": True, "report": REPORT,
                       "summary": {"matched_all_exact": True, "matched_no_discrete": True}},
            "archive": {}}}
        self.runs = [{"name": r["name"], "expect": r["expect"], "verdict": measured_or_pass(r["expect"]),
                      "reasons": [], "command": "harness"} for r in bp.plan("cuda", False)]

    def write(self) -> None:
        for root, state in ((self.original, self.original_state), (self.amended, self.state)):
            root.mkdir(exist_ok=True)
            (root / "session.json").write_text(json.dumps(state))
        report = self.amended / REPORT
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps({"backend": "cuda", "quick": False, "runs": self.runs,
                                      "summary": self.state["stages"].get("parity", {}).get("summary")}))
        for root in (self.original, self.amended):
            session.write_sums(root)

    def check(self) -> list[str]:
        self.write()
        return verify.check_amended_parity(self.original, self.amended)


class AmendedParityTest(AmendmentFixture):
    def test_a_passing_parity_only_session_on_the_same_machine_passes(self) -> None:
        self.assertEqual(self.check(), [])

    def test_a_failed_or_unsaved_amended_gate_fails(self) -> None:
        self.state["stages"]["parity"]["passed"] = False
        self.assertEqual(self.check(), ["parity: the amended gate did not pass"])
        del self.state["stages"]["parity"]
        self.assertEqual(self.check(), ["parity: never ran (a failed gate is not saved)"])

    def test_a_battery_without_the_unfused_gate_is_not_the_amended_one(self) -> None:
        del self.state["stages"]["parity"]["summary"]["matched_no_discrete"]
        self.runs = [r for r in self.runs if "_unfused_" not in r["name"]]
        self.assertEqual(self.check(), ["parity: the amended gate did not pass",
                                        "parity: the battery is not the full CUDA battery the committed plan defines"])

    def test_a_gated_run_that_did_not_pass_is_named(self) -> None:
        run = next(r for r in self.runs if r["name"] == "free_matched_unfused_tracker")
        run["verdict"] = "fail"
        self.assertEqual(self.check(), ["parity: free_matched_unfused_tracker did not pass (fail)"])

    def test_a_record_changed_after_the_archive_fails(self) -> None:
        self.write()
        (self.amended / "extra.txt").write_text("x")
        self.assertEqual(verify.check_amended_parity(self.original, self.amended),
                         ["extra.txt: not in SHA256SUMS"])

    def test_a_directory_without_a_session_record_fails(self) -> None:
        self.write()
        (self.amended / "session.json").unlink()
        self.assertEqual(verify.check_amended_parity(self.original, self.amended),
                         [f"{self.amended}: no session.json"])

    def test_a_missing_parity_report_fails(self) -> None:
        self.write()
        (self.amended / REPORT).unlink()
        self.assertEqual(verify.check_amended_parity(self.original, self.amended),
                         [f"{REPORT}: missing", f"parity: its report {REPORT} is missing"])

    def test_a_session_that_also_trained_is_not_parity_only(self) -> None:
        self.state["stages"]["tuning"] = {}
        self.assertEqual(self.check(), ["not a parity-only session: it also ran tuning"])

    def test_a_cpu_clock_reading_is_not_a_machine_difference(self) -> None:
        cpu = self.state["stages"]["doctor"]["environment"]["cpu"]
        cpu["stdout"] = cpu["stdout"].replace("47%", "93%")
        self.assertEqual(self.check(), [])

    def test_another_machine_configuration_is_named_without_its_values(self) -> None:
        env = self.state["stages"]["doctor"]["environment"]
        env["nvidia_smi_csv"]["stdout"] = env["nvidia_smi_csv"]["stdout"].replace("580.178.04", "575.51.03")
        env["cpu"]["stdout"] = env["cpu"]["stdout"].replace("7800X3D", "9950X")
        problems = self.check()
        self.assertEqual(problems, ["machine: the two sessions' records differ in nvidia_smi_csv, cpu model"])

    def test_a_missing_machine_record_fails(self) -> None:
        del self.state["stages"]["doctor"]
        self.assertEqual(self.check(), ["machine: a session has no machine record (its doctor stage)"])

    def test_uncommitted_changes_fail(self) -> None:
        self.state["metalpuffer_git"]["status_porcelain"] = " M bench/cross-platform/parity/parity_core.hpp"
        self.assertEqual(self.check(), ["git: it ran from a tree with uncommitted changes"])

    def test_parity_code_other_than_this_checkouts_fails(self) -> None:
        self.state["metalpuffer_git"]["commit"] = FIRST_COMMIT
        problems = self.check()
        self.assertEqual(len(problems), 1)
        self.assertTrue(problems[0].startswith(f"git: the parity code at {FIRST_COMMIT[:12]} differs from this "
                                               "checkout's in bench/cross-platform/"), problems[0])
        self.assertRegex(problems[0], r" and \d+ more$")  # every benchmark file is new since then: a few are named

    def test_a_commit_this_repository_lacks_fails(self) -> None:
        self.state["metalpuffer_git"]["commit"] = "0" * 40
        self.assertEqual(self.check(), [f"git: its commit {'0' * 12} is not in this repository"])


class AmendedReadingTest(AmendmentFixture):
    """verify_session keeps the original reading and, given the amendment session, adds amendment 8's."""

    def test_without_the_amendment_session_the_failed_gate_is_a_problem(self) -> None:
        self.write()
        self.assertIn(verify.GATE_FAILED, verify.verify_session(self.original)["problems"])

    def test_a_passing_amendment_session_makes_the_results_comparable_under_it(self) -> None:
        self.write()
        report = verify.verify_session(self.original, amended=self.amended)
        self.assertEqual(report["amendment_8"], {"session": str(self.amended), "problems": [], "comparable": True})
        self.assertNotIn(verify.GATE_FAILED, report["problems"])
        self.assertIn(verify.GATE_FAILED, report["provenance"])  # the original reading stays on record

    def test_a_failing_amendment_session_keeps_the_failed_gate(self) -> None:
        self.state["stages"]["parity"]["passed"] = False
        self.write()
        report = verify.verify_session(self.original, amended=self.amended)
        self.assertFalse(report["amendment_8"]["comparable"])
        self.assertIn(verify.GATE_FAILED, report["problems"])
        self.assertIn("amendment 8: parity: the amended gate did not pass", report["problems"])


if __name__ == "__main__":
    unittest.main()
