"""Guard against a shared rounding bug and operator races, with no campaign credit."""

import gzip
import struct
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.metalswarm.collision import fields, game_differences
from tools.metalswarm.common import DAY, Invalid, seal
from tools.metalswarm.prior import install_lessons, previous_lessons
from tools.metalswarm.quarantine import RETIRED, admissible
from tools.metalswarm.store import Journal
from tools.metalswarm.trials import Interrupted, boundary
from tools.metalswarm.validate import audit_games, episodes


class RepairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_equal_points_still_fail(self):
        def table(location, ticks):
            header = "env,episode,score,frames,steps,truncated\n"
            rows = []
            for lane in range(1024):
                steps = ticks if lane == 365 else 5000
                rows.append(f"{lane},0,864,{steps * 3},{steps},0\n")
            seal(location, gzip.compress((header + "".join(rows)).encode()))
            return location

        old = table(self.root / "old.gz", 4835)
        original = table(self.root / "frozen.gz", 5031)
        self.assertEqual(episodes(old)["score"], episodes(original)["score"])
        with self.assertRaisesRegex(Invalid, "ordered reference"):
            audit_games(old, original)
        mismatches = game_differences(old, original)
        self.assertEqual(len(mismatches), 1)
        self.assertEqual(mismatches[0]["lane"], 365)
        self.assertEqual(mismatches[0]["frozen"]["frames"], 15093)
        self.assertEqual(mismatches[0]["archived"]["frames"], 14505)

    def test_first_mismatch_precedes_policy_effect(self):
        a = bytes(3 * 588)
        b = bytearray(a)
        struct.pack_into("<f", b, 588 + 488 + 8, 3.125)
        struct.pack_into("<f", b, 2 * 588 + 4 * 4, 0.25)
        struct.pack_into("<f", b, 2 * 588 + 472, 0.5)
        changes = fields(a, b)
        self.assertEqual([(p["step"], p["entry"]) for p in changes], [(1, "ball_x"), (2, 4), (2, 0)])
        self.assertFalse(fields(a, a))

    def test_all_old_scorers_blocked(self):
        self.assertEqual(len(set(RETIRED.values())), 8)
        for label, checksum in RETIRED.items():
            with self.subTest(label=label), patch("tools.metalswarm.quarantine.sha", return_value=checksum):
                with self.assertRaisesRegex(Invalid, "disqualified"):
                    admissible("renamed-file")

    def test_withdrawn_savings_do_not_influence_prior(self):
        with Journal(self.root, create=True) as j:
            j.register()
            j.set("initial_baseline", {"fixture": True})
            j.set("engine", "HEAD")
            install_lessons(j)
            examples = previous_lessons(j, j.one("SELECT * FROM agents WHERE id='cpu-01'"))
            self.assertEqual(len(examples), 3)
            self.assertIn("270 distinct archived", examples[0]["finding"])
            self.assertFalse(examples[0]["eligible"])
            sample = previous_lessons(j, {"family": "sample"})
            self.assertIn("4 of 170", sample[0]["finding"])
            self.assertNotIn("seed", str(j.get("diagnostic_notes")["notes"]))
            self.assertFalse(j.rows("SELECT * FROM launches"))
            self.assertFalse(j.rows("SELECT * FROM experiments"))
            self.assertFalse(j.rows("SELECT * FROM inference"))
            self.assertTrue(
                all(
                    r["outcome"] == "ineligible" and "prior_cpu_saving_ms" not in r
                    for r in j.get("prior_cpu")
                )
            )
            self.assertIsNone(j.get("start"))

    def test_stop_during_pause_consumes_no_slot(self):
        with Journal(self.root, create=True) as j:
            start = time.time()
            j.set("start", start)
            j.set("deadline", start + DAY)
            j.plan("waiting", [dict(seed=1, arm="test", revision="fixture")])
            j.request("pause")
            with patch("tools.metalswarm.trials.time.sleep", side_effect=lambda _: j.request("stop")):
                with self.assertRaisesRegex(Interrupted, "stop"):
                    boundary(j)
            self.assertEqual(j.get("requested"), "stop")
            self.assertEqual(j.get("deadline"), start + DAY)
            self.assertEqual(j.results("waiting")[0]["state"], "planned")
            self.assertFalse(j.one("SELECT id FROM inference"))
