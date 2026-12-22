"""Design properties only. These are fixtures, never evidence of a launch."""

import unittest
from collections import Counter
from itertools import pairwise, permutations
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.metalswarm.attribution import order_for
from tools.metalswarm.common import PIN, Invalid
from tools.metalswarm.contrast import (
    JOINT,
    STANDARD,
    STUDIES,
    VARIANTS,
    WIDTH,
    contrasts,
    precommit,
    study_name,
)
from tools.metalswarm.recipes import BASE, PACKED, crossed
from tools.metalswarm.report import export_table


class ContrastTests(unittest.TestCase):
    def test_cohort_and_order(self):
        archive = dict(
            release=PIN,
            kind="archive audit only",
            rows=[dict(seed=s, policy=str(s), games=str(s)) for s in range(263201, 263231)],
        )
        seen = set()
        for series in STUDIES:
            schedule = order_for(archive, 8, series)
            self.assertEqual(schedule, order_for(archive, 8, series))
            self.assertTrue(seen.isdisjoint(row["seed"] for row in schedule))
            seen.update(row["seed"] for row in schedule)
            arms = VARIANTS[series]
            example = {name + "_ms": 10 for name in arms}
            self.assertTrue(example.keys().isdisjoint(contrasts(example, series)))
            self.assertTrue(set(precommit(series, 8)["expected_ms"]).issubset(contrasts(example, series)))
            for config in arms.values():
                self.assertEqual(crossed(config, BASE), BASE)
                self.assertEqual(crossed(BASE, config), config)
                self.assertEqual(config["workers"], 10)
                self.assertEqual(config["optimization"], 2)
            for block in (schedule[:4], schedule[4:]):
                for pos in range(4):
                    self.assertEqual({r["arms"][pos] for r in block}, set(arms))
                pairs = Counter(p for r in block for p in pairwise(r["arms"]))
                self.assertEqual(pairs, Counter(permutations(arms, 2)))
        self.assertEqual(len(seen), 24)
        for name in (WIDTH, JOINT):
            with self.assertRaises(Invalid):
                order_for(archive, 12, name)

    def test_forecasts_locked(self):
        plan = dict(
            arms=VARIANTS[JOINT],
            design=precommit(JOINT, 8),
            schedule=[{}] * 8,
            builds=dict.fromkeys(VARIANTS[JOINT]),
        )
        self.assertEqual(study_name(plan), JOINT)
        self.assertEqual(plan["arms"]["base"], PACKED)
        for key, value in (("series", STANDARD), ("expected_ms", {}), ("order_rng", 3), ("start", 0)):
            with self.assertRaises(Invalid):
                study_name(plan | dict(design=plan["design"] | {key: value}))
        with self.assertRaises(Invalid):
            study_name(plan | dict(builds={}))
        with self.assertRaises(Invalid):
            study_name(plan | dict(arms=VARIANTS[WIDTH]))

    def test_effect_sign_and_interaction(self):
        row = dict(base_ms=300, wide_ms=277, fused_ms=291, combined_ms=269)
        effects = contrasts(row, JOINT)
        self.assertEqual(effects["width_effect_ms"], 22.5)
        self.assertEqual(effects["fusion_effect_ms"], 8.5)
        self.assertTrue(row.keys().isdisjoint(effects))
        self.assertEqual((row | effects)["combined_ms"], 269)
        self.assertEqual(effects["combined_saving_ms"], 31)
        self.assertEqual(effects["interaction_ms"], 1)
        w = contrasts(dict(width4_ms=300, width8_ms=277, width12_ms=310, width16_ms=344), WIDTH)
        self.assertEqual(w, dict(width8_saving_ms=23, width12_saving_ms=-10, width16_saving_ms=-44))

    def test_evidence_table_integrity(self):
        with TemporaryDirectory() as folder:
            target = Path(folder) / "out.csv"
            export_table(target, [dict(value="-formula", list=[2]), dict(value=-12), dict(value=None)])
            self.assertEqual(target.read_text(), "value,list\n'-formula,[2]\n-12,\n,\n")

    def test_instrumented_schedule(self):
        from tools.metalswarm.assignment import reconstruct

        lengths = [1] * 1024
        lengths[-1] = 5
        entries = [(0, i % 4, i // 4) for i in range(1024)]
        hist = [[0, 4, 0, 0, 256]] + [[0] * 5 for _ in range(9)]
        result = reconstruct(lengths, entries, hist, 4)
        self.assertEqual(result["calls"], 260)
        self.assertEqual(result["decisions"], 1028)
        self.assertEqual(result["unused"], 12)
        self.assertEqual(result["tail_calls"], 4)
        self.assertEqual(result["workers_active"], 1)
        with self.assertRaisesRegex(Invalid, "timeline"):
            reconstruct(lengths, entries, [[0, 0, 0, 0, 257]] + hist[1:], 4)
        for invalid in ((0, 3, 254), (0, 4, 255), (10, 0, 0), (0, 2, 255)):
            with self.assertRaises(Invalid):
                reconstruct(lengths, entries[:-1] + [invalid], hist, 4)
