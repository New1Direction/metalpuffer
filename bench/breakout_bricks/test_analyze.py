"""PLAN.md's rules on made-up runs: each rule must be able to pass and to fail."""
from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import PLANNED_SEEDS, Run, completeness, machine_label, read_machine, read_run, read_scores, verdicts  # noqa: E402


def runs(speedup: float = 1.05, score_change: float = 0.0, control: float = 1.0) -> list[Run]:
    out: list[Run] = []
    for seed in range(12):
        wobble = 1 + 0.001 * (seed % 3 - 1)
        for arm, factor, score in (("base", 1.0, 20.0), ("new", speedup, 20.0 + score_change), ("control", control, 20.0)):
            out.append(Run(seed, arm, int(50e6 * factor * (wobble if arm != "base" else 1.0)), 4.8, 1.0, score + 0.1 * (seed % 2), 1.0, 1))
    return out


def row(swap: str = "0.00", idle: str = "95.0") -> dict[str, str]:
    return {"swap_mb": swap, "cpu_idle": idle, "swap_pages": "10", "mem_free": "60", "thermal": "normal"}


class Rules(unittest.TestCase):
    def check(self, rule: str, expected: bool, **change: float) -> None:
        self.assertIs(verdicts(runs(**change))[rule][0], expected, verdicts(runs(**change))[rule][1])

    def test_real_speedup_passes(self) -> None:
        for rule in ("Speed", "Noise", "Score", "Target"):
            self.check(rule, True)

    def test_small_speedup_fails(self) -> None:
        self.check("Speed", False, speedup=1.015)

    def test_lower_score_fails(self) -> None:
        self.check("Score", False, score_change=-0.6)
        self.check("Target", False, score_change=-1.2)

    def test_drifting_control_fails(self) -> None:
        self.check("Noise", False, control=1.02)
        self.check("Noise", False, control=0.98)

    def test_label_needs_no_swap_and_an_idle_cpu(self) -> None:
        self.assertIn("**QUIET", machine_label([row(), row()]))
        self.assertIn("**EXPLORATORY", machine_label([row(), row(swap="747.00")]))
        self.assertIn("**EXPLORATORY", machine_label([row(idle="89.0"), row()]))

    def test_partial_study_says_so(self) -> None:
        self.assertIn("NOT THE PLANNED STUDY", completeness(PLANNED_SEEDS - 1))
        self.assertNotIn("NOT", completeness(PLANNED_SEEDS))


class BadRuns(unittest.TestCase):
    """A run that broke must stop the analysis, not slip into the counts."""

    def write(self, nans: str = "NO", finished: bool = True, scored: bool = True) -> tuple[Path, dict[str, float]]:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        out = Path(folder.name)
        (out / "logs").mkdir()
        final = f"[metalpuffer] Finished breakout (gpu): steps=1 | time=4.50s | Total SPS=50000000 | x=1 | NaNs={nans}"
        (out / "logs" / "new_s1_C_1.out").write_text(final if finished else "crashed")
        (out / "logs" / "new_s1_C_1.gpu").write_text("1.0 2.5 Terminal=0.4 3\n")
        with gzip.open(out / "logs" / "new_s1_C_1.jsonl.gz", "wt") as log:
            log.write(json.dumps({"steps": 5, "elapsed_s": 1.5, "ep_return": 19.5}) + "\n")
        return out, {"new_s1": 20.0} if scored else {}

    def test_good_run_is_read(self) -> None:
        run = read_run(*self.write()[:1], "new", 1, self.write()[1])
        self.assertEqual((run.sps, run.s_to_target, run.other_gpu, run.attempts), (50_000_000, 1.5, 2.5, 3))

    def test_broken_runs_raise(self) -> None:
        for change in ({"nans": "YES"}, {"finished": False}, {"scored": False}):
            out, scores = self.write(**change)
            with self.assertRaises(ValueError, msg=str(change)):
                read_run(out, "new", 1, scores)

    def test_repeated_seeds_raise(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "machine.tsv"
            path.write_text("seed\tcpu_idle\n1\t95\n1\t97\nend\t97\n")
            with self.assertRaises(ValueError):
                read_machine(path)

    def test_each_build_must_have_one_finite_score_per_seed(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scores.tsv"
            complete = "base_s1\t20\nnew_s1\t21\ncontrol_s1\t20\n"
            path.write_text(complete)
            self.assertEqual(read_scores(path, [1])["new_s1"], 21.0)
            for bad in (complete + "new_s1\t0\n", complete.replace("21", "nan"),
                        complete.replace("21", "inf"), complete.replace("new_s1", "new_s2"), ""):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    path.write_text(bad)
                    read_scores(path, [1])

    def test_interrupted_study_raises(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "machine.tsv"
            path.write_text("seed\tcpu_idle\n1\t95\n")
            with self.assertRaises(ValueError):
                read_machine(path)


if __name__ == "__main__":
    unittest.main()
