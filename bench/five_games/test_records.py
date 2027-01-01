"""Rebuild verdicts from synthetic three-episode CSVs, without a trainer or checkout."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import records
from protocol import GAMES, PLAN, RECIPE, seeds, sha


class Records(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        size = patch.dict(PLAN, episodes=3)
        size.start()
        self.addCleanup(size.stop)

    def slot(self, root, game, arm, seed, score):
        folder = root / game / arm
        if arm != "random":
            folder /= str(seed)
        folder.mkdir(parents=True)
        row = dict(game=game, arm=arm, seed=seed, ok=score is not None)
        if score is None:
            row["error"] = "timeout"
        else:
            csv = folder / "episodes.csv"
            tasks = [0, 0, 1] if game == "drone" else [0, 0, 0]
            csv.write_text("seed,task,steps,score\n" + "".join(
                f"{PLAN['evaluation_seed'] + i},{task},1,{score}\n" for i, task in enumerate(tasks)))
            row.update(score=score, episodes_sha256=sha(csv))
            if arm in ("untrained", "main", "breakout"):
                policy = folder / "net.mpw"
                policy.write_text(f"synthetic {game} {arm} {seed}")
                row["policy_sha256"] = sha(policy)
        (folder / "result.json").write_text(json.dumps(row))
        return folder

    def test_report_keeps_failures_and_only_main_decides(self):
        calibration, results = self.root / "calibration", self.root / "results"
        parity = dict(steps=PLAN["parity_steps"], seed=PLAN["parity_seed"], episodes=1)
        meta = dict(recipe=sha(RECIPE), pufferlib=PLAN["pufferlib"], commit="test", sources="test",
                    games=dict.fromkeys(GAMES, parity))
        for game in GAMES:
            self.slot(calibration, game, "random", PLAN["evaluation_seed"], 0)
            for arm, value in (("untrained", 0), ("stock", 10), ("tuned", 10)):
                for seed in seeds(game, arm):
                    self.slot(calibration, game, arm, seed, value)
            misses = 2 if game in ("pong", "drone") else 1
            for i, seed in enumerate(seeds(game, "main")):
                self.slot(results, game, "main", seed, None if i < misses else 9)
            for seed in seeds(game, "breakout"):
                self.slot(results, game, "breakout", seed, 10)
        (calibration / "run.json").write_text(json.dumps(dict(meta, stage="calibrate")))
        targets = records.calibration(calibration)
        path = self.root / "targets.json"
        path.write_text(json.dumps(targets))
        (results / "run.json").write_text(json.dumps(dict(meta, stage="train", targets=sha(path))))
        with patch.object(records, "TARGETS", path):
            report = records.report(targets, results)
        self.assertEqual(report["learned"], 3)
        self.assertFalse(report["passed"])
        pong = report["games"]["pong"]
        self.assertEqual(pong["target"], 9)
        self.assertEqual(pong["arms"]["main"]["failures"], 2)
        self.assertEqual(pong["arms"]["main"]["passed"], 8)
        self.assertTrue(pong["arms"]["breakout"]["learned"])

    def test_missing_or_duplicated_seed_slot(self):
        for seed in seeds("pong", "main"):
            folder = self.slot(self.root, "pong", "main", seed, 1)
        extra = folder.parent / str(seed + 1)
        extra.mkdir()
        with self.assertRaises(ValueError):
            records.block(self.root, "pong", "main")
        extra.rmdir()
        row = folder / "result.json"
        row.write_text((folder.parent / str(seed - 1) / "result.json").read_text())
        with self.assertRaises(ValueError):
            records.block(self.root, "pong", "main")
        row.unlink()
        with self.assertRaises((OSError, ValueError)):
            records.block(self.root, "pong", "main")

    def test_altered_policy_is_rejected(self):
        seed = seeds("pong", "main")[0]
        folder = self.slot(self.root, "pong", "main", seed, 1)
        (folder / "net.mpw").write_text("different policy")
        with self.assertRaises(ValueError):
            records.score(folder, "pong", "main", seed)

    def test_altered_file_with_unchanged_mean_missing_or_duplicate_episode(self):
        seed = seeds("drone", "stock")[0]
        folder = self.slot(self.root, "drone", "stock", seed, 2)
        csv = folder / "episodes.csv"
        header, a, b, c = csv.read_text().splitlines(keepends=True)
        csv.write_text(header + a.replace(",1,2", ",2,2") + b + c)
        with self.assertRaises(ValueError):
            records.score(folder, "drone", "stock", seed)
        for rows in (a + b, a + a + c, a + b + c.replace(",1,1,2", ",0,1,2")):
            csv.write_text(header + rows)
            with self.assertRaises(ValueError):
                records.score_file(csv, "drone")
        csv.write_text(header + a + b + c.replace(",1,2", ",1,8"))
        self.assertEqual(records.score_file(csv, "drone"), 5)  # Equal weight per task.


if __name__ == "__main__":
    unittest.main()
