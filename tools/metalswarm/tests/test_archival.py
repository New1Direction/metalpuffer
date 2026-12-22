"""Negative cases for historical evidence. These fixtures never enter a study."""

import tempfile
import unittest
from pathlib import Path

from tools.metalswarm.common import Invalid, atomic
from tools.metalswarm.legacy_replay import verify_cohort
from tools.metalswarm.monitor import problems
from tools.metalswarm.queue_load import occupancy
from tools.metalswarm.score_audit import operating_conditions


class ArchiveGuardTests(unittest.TestCase):
    def test_live_width_counts_preserve_order_and_ties(self):
        row = occupancy([100, 20, 55, 20, 100, 100, 100, 100])
        self.assertEqual(
            row,
            dict(
                one_live=45,
                two_live=35,
                three_live=0,
                four_live=120,
                batch_calls=200,
                decisions=595,
                unused_slots=205,
            ),
        )
        self.assertEqual(occupancy([3, 3, 3, 3, 2, 2, 2, 2])["unused_slots"], 0)
        self.assertEqual(occupancy([3, 2, 3, 2, 3, 2, 3, 2])["unused_slots"], 4)
        self.assertEqual(occupancy([2, 2, 2, 36000])["one_live"], 35998)
        for values in ([], [1, 1, 1], [1, 2, 3, 36001], [1, 2, 3, False]):
            with self.assertRaises(Invalid):
                occupancy(values)

    def test_duplicate_launch_cannot_inflate_coverage(self):
        table = []
        for phase, first, n in (
            ("confirm", 266001, 30),
            ("baseline", 265001, 10),
            ("short", 265011, 30),
            ("development", 300001, 130),
        ):
            for seed in range(first, first + n):
                for arm in ["a", "b"] if phase == "development" else [""]:
                    table.append(
                        dict(
                            phase=phase,
                            position=len(table),
                            seed=seed,
                            original_arm=arm,
                            policy=str(seed),
                            games=str(seed),
                            decisions=12345,
                            score=100,
                        )
                    )
        self.assertEqual(len(verify_cohort(table)), 200)
        for replacement in (
            dict(original_arm="a"),
            dict(policy="other"),
            dict(games="other"),
            dict(score=99),
            dict(phase="confirm"),
            dict(position=100),
            dict(seed=266001),
        ):
            with self.assertRaises(Invalid):
                verify_cohort(table[:-1] + [table[-1] | replacement])
        with self.assertRaises(Invalid):
            verify_cohort(table[1:])

    def test_post_study_order_and_missing_wait(self):
        plan = [dict(seed=1, first="queue"), dict(seed=2, first="packed")]
        rows = [
            p | dict(paired_saving_ms=115, packed_ms=227, queue_ms=342, decisions=5000000) for p in plan
        ]
        good = dict(
            thermal="nominal",
            disk_gb=10,
            available_mb=3500,
            swapout_delta=0,
            cpu=4,
            gpu=0,
            gpu_before=0,
            issues=[],
        )
        busy = good | dict(cpu=75, gpu=42)
        busy["issues"] = problems(busy, timing=True)
        samples = [busy]
        for seed, arm in ((1, "queue"), (1, "packed"), (2, "packed"), (2, "queue")):
            samples.extend([good, good, good | dict(step=arm, seed=seed)])
        probes = [sample | dict(at=i + 1) for i, sample in enumerate(samples)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atomic(root / "plan.json", dict(order=plan))
            atomic(root / "resources.json", probes)
            report = operating_conditions(root, rows)
            self.assertEqual(report["flags_by_processor"], dict(both=1))
            self.assertEqual(report["ns_per_live_decision"]["packed"]["median"], 45.4)
            self.assertEqual(report["below_cpu_budget_230ms"], 2)
            self.assertFalse(report["eligible"])
            with self.assertRaisesRegex(Invalid, "order"):
                operating_conditions(root, rows[::-1])
            probes[0]["issues"] = []
            atomic(root / "resources.json", probes)
            with self.assertRaisesRegex(Invalid, "diagnosis"):
                operating_conditions(root, rows)
            probes[0]["at"] = probes[1]["at"]
            atomic(root / "resources.json", probes)
            with self.assertRaisesRegex(Invalid, "nonmonotone"):
                operating_conditions(root, rows)
