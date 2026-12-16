"""Tests for the learning-quality check's analysis (optimization/learning_compare.py).

Run from the repository root: python3 bench/cross-platform/tests/test_learning_compare.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.runs import Checkpoint, Run  # noqa: E402
from optimization import learning_compare as lc  # noqa: E402

FINISHED = "[metalpuffer] Finished puffer_breakout (gpu-fp16): steps=100 | NaNs=NO | perf=0.1\n"


def run(seed: int, final: float | None, curve: list[float | None], kind: str = "tuned", returncode: int = 0) -> Run:
    cks = tuple(Checkpoint(steps=100 * (i + 1), mtime=1000.0 + 10 * (i + 1), final=i == len(curve) - 1, score=s)
                for i, s in enumerate(curve))
    n = len(curve)
    return Run(job_id=f"{kind}-s{seed}", engine="metalpuffer", kind=kind, seed=seed, batch=100, budget_steps=100 * n,
               launch_wall=1000.0, exit_wall=1000.0 + 10 * n + 1, wall_s=10.0 * n + 1, returncode=returncode,
               killed_reason=None, user_cpu_s=0.0, sys_cpu_s=0.0, max_rss_bytes=0, peak_footprint_bytes=None,
               log_points=((0, 0.0), (100 * n, 10.0 * n)), engine_metrics={}, checkpoints=cks, final_score=final)


def pairs_with(differences: list[float], option_curve: list[float | None] | None = None) -> list[tuple[Run, Run]]:
    out = []
    for i, d in enumerate(differences):
        base = 140.0 + 3 * i
        out.append((run(101 + i, base, [10.0, 60.0, base]),
                    run(101 + i, base + d, option_curve or [10.0, 60.0, base + d])))
    return out


def stdouts(pairs: list[tuple[Run, Run]], text: str = FINISHED) -> dict[int, str]:
    return {o.seed: text for _, o in pairs}


class PairTest(unittest.TestCase):
    def test_runs_pair_by_seed_and_other_arms_are_left_out(self):
        base = [run(102, 1.0, [1.0]), run(101, 2.0, [2.0]), run(101, 9.0, [9.0], kind="defaults")]
        option = [run(101, 3.0, [3.0]), run(102, 4.0, [4.0])]
        self.assertEqual([(b.final_score, o.final_score) for b, o in lc.pair_runs(base, option)], [(2.0, 3.0), (1.0, 4.0)])

    def test_an_option_seed_without_a_baseline_run_is_refused(self):
        with self.assertRaisesRegex(ValueError, "103"):
            lc.pair_runs([run(101, 1.0, [1.0])], [run(101, 1.0, [1.0]), run(103, 1.0, [1.0])])


class VerdictTest(unittest.TestCase):
    def test_a_small_mean_difference_with_every_run_reaching_50_is_kept(self):
        pairs = pairs_with([-5.0, 3.0, -2.0, 4.0, -1.0, 2.0])
        v = lc.verdict(pairs, stdouts(pairs))
        self.assertTrue(v["keep"])
        self.assertAlmostEqual(v["mean_difference"], 1.0 / 6.0)
        self.assertLess(v["bca_ci95"][0], v["mean_difference"])
        self.assertGreater(v["signflip_p"], 0.5)

    def test_an_interval_reaching_below_the_margin_is_not_kept(self):
        pairs = pairs_with([-60.0, 20.0, -50.0, 10.0, -40.0, 0.0])
        v = lc.verdict(pairs, stdouts(pairs))
        self.assertFalse(v["keep"])
        self.assertLess(v["t"]["ci"][0], lc.MARGIN)
        self.assertGreater(v["t"]["ci"][1], lc.MARGIN)

    def test_a_run_that_never_reaches_50_is_not_kept(self):
        pairs = pairs_with([0.0, 0.0, 0.0])
        pairs = [(b, run(o.seed, b.final_score, [10.0, 40.0, b.final_score if o.seed != 102 else 45.0]))
                 for b, o in pairs]
        v = lc.verdict(pairs, stdouts(pairs))
        self.assertFalse(v["keep"])
        self.assertEqual(v["missed_50"], [102])

    def test_a_run_with_a_non_finite_value_or_an_unscored_checkpoint_is_not_kept(self):
        pairs = pairs_with([0.0, 1.0, -1.0])
        flagged = {**stdouts(pairs), 102: FINISHED.replace("NaNs=NO", "NaNs=YES")}
        self.assertEqual(lc.verdict(pairs, flagged)["unstable_seeds"], [102])
        unscored = [(b, run(o.seed, o.final_score, [10.0, None, o.final_score] if o.seed == 103 else
                            [10.0, 60.0, o.final_score])) for b, o in pairs]
        v = lc.verdict(unscored, stdouts(unscored))
        self.assertEqual((v["keep"], v["unstable_seeds"]), (False, [103]))


if __name__ == "__main__":
    unittest.main()
