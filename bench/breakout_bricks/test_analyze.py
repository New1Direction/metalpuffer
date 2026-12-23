"""PLAN.md's rules on made-up runs: each rule must be able to pass and to fail."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import Run, machine_label, verdicts  # noqa: E402


def runs(speedup: float = 1.05, score_change: float = 0.0, control: float = 1.0) -> list[Run]:
    out: list[Run] = []
    for seed in range(12):
        wobble = 1 + 0.001 * (seed % 3 - 1)
        for arm, factor, score in (("base", 1.0, 20.0), ("new", speedup, 20.0 + score_change), ("control", control, 20.0)):
            out.append(Run(seed, arm, int(50e6 * factor * (wobble if arm != "base" else 1.0)), 4.8, 1.0, score + 0.1 * (seed % 2), 1.0))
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


if __name__ == "__main__":
    unittest.main()
