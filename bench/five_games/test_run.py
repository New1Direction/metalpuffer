"""Test the phase boundaries without starting a learner or using policy seeds."""
from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import protocol
import records
import run


class Runner(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def test_every_game_uses_the_registered_flags_and_whole_rollouts(self):
        protocol.check_recipe()
        for game, config in protocol.PLAN["games"].items():
            for arm, batch in (("main", 4096 * 64), ("breakout", 512 * 32), ("untrained", 4096 * 64)):
                with self.subTest(game=game, arm=arm):
                    cmd, size, steps = run.metal_command("game", game, arm, 17, self.root)
                    flags = protocol.PLAN["metal"]["main" if arm == "untrained" else arm]
                    self.assertEqual(cmd[3:cmd.index("--total-steps")], flags)
                    self.assertEqual(size, batch)
                    self.assertEqual(steps, 0 if arm == "untrained" else config["steps"] // batch * batch)
                    self.assertEqual(cmd[cmd.index("--total-steps") + 1], str(steps))
                    self.assertEqual(cmd[cmd.index("--seed") + 1], "17")

    def test_metal_export_requires_complete_finite_log(self):
        log = self.root / "train.jsonl"
        policy = self.root / "net.mpw"
        log.touch()
        with self.assertRaises(ValueError):
            run.validate_metal(self.root, 32, 0)
        policy.touch()
        self.assertEqual(run.validate_metal(self.root, 32, 0), policy)
        row = dict(iter=1, steps=32, pg_loss=1, vf_loss=2, grad_norm=3)
        log.write_text(json.dumps(row))
        self.assertEqual(run.validate_metal(self.root, 32, 32), policy)
        for entry in (row, dict(row, steps=64), dict(row, grad_norm=float("inf"))):
            log.write_text(json.dumps(entry) + "\n" + json.dumps(dict(row, iter=2, steps=64)))
            if entry == row:
                log.write_text(json.dumps(entry))
            with self.assertRaises(ValueError):
                run.validate_metal(self.root, 32, 64)

    @patch("run.train")
    def test_resume_preserves_interrupted_and_failed_seed(self, train):
        options = Namespace(stage="train", resume=True, out=self.root)
        folder = self.root / "pong/main/17"
        folder.mkdir(parents=True)
        log = folder / "train.log"
        log.write_text("partial training")
        args = options, None, "pong", "main", 17
        first = run.attempt(*args)
        self.assertFalse(first["ok"])
        self.assertIn("interrupted", first["error"])
        self.assertEqual(run.attempt(*args), first)
        train.assert_not_called()
        self.assertEqual(log.read_text(), "partial training")

    @patch("run.train")
    def test_resume_rechecks_completed_checkpoint(self, train):
        options = Namespace(stage="stock", resume=True, out=self.root)
        folder = self.root / "pong/stock/17"
        folder.mkdir(parents=True)
        model = folder / "final.bin"
        model.write_bytes(b"example")
        records.save(folder / "result.json", dict(game="pong", arm="stock", seed=17, ok=True,
                                                 policy=model.name, policy_sha256=protocol.sha(model)))
        args = options, None, "pong", "stock", 17
        self.assertTrue(run.attempt(*args)["ok"])
        model.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            run.attempt(*args)
        train.assert_not_called()

    @patch("records.calibration", return_value={"target": 9})
    def test_targets_must_match_episodes_and_commit(self, _):
        path = self.root / "targets.json"
        path.write_text('{"target": 9}')
        with patch.object(records, "ROOT", self.root), patch.object(records, "TARGETS", path), \
                patch("records.git") as git:
            git.return_value = '{"target": 8}'
            with self.assertRaises(ValueError):
                records.frozen(self.root)
            git.return_value = path.read_text()
            self.assertEqual(records.frozen(self.root), {"target": 9})
            path.write_text('{"target": 8}')
            with self.assertRaises(ValueError):
                records.frozen(self.root)

    @patch("run.shutil.which", return_value=None)
    @patch("run.platform.system", return_value="Linux")
    def test_unsupported_hosts_stop_before_creating_a_run(self, *_):
        for stage in ("stock", "calibrate", "train"):
            with self.assertRaises(SystemExit):
                run.run(Namespace(stage=stage, out=self.root / stage))
            self.assertFalse((self.root / stage).exists())
