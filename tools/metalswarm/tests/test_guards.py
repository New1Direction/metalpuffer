import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.metalswarm.common import Blocked, Invalid, atomic, digest, seal, sha
from tools.metalswarm.local.stage import cache_shard
from tools.metalswarm.score_audit import median_interval, resource_check
from tools.metalswarm.store import Journal
from tools.metalswarm.workspace import verify_engine


def quiet():
    return dict(
        thermal="nominal", disk_gb=9, available_mb=4500, swapout_delta=0, cpu=6, gpu_before=0, gpu=0
    )


class GuardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_engine_drift(self):
        with Journal(self.root, create=True) as j, patch("tools.metalswarm.workspace.REPO", self.root):
            name = "tools/metalswarm/timed.py"
            file = self.root / name
            file.parent.mkdir(parents=True)
            file.write_text("version_1\n")
            record = {name: sha(file)}
            j.set("engine_sources", digest(record))
            desc = self.root / "engine-sources.json"
            seal(desc, record)
            self.assertTrue(verify_engine(j))
            file.write_text("version_2\n")
            with self.assertRaises(Invalid):
                verify_engine(j)
            atomic(desc, {name: sha(file)}, mode=0o400)
            with self.assertRaises(Invalid):
                verify_engine(j)

    def test_score_gate(self):
        plan = [dict(seed=1, first="packed")]
        rows = [
            quiet(),
            quiet(),
            quiet() | dict(step="packed", seed=1),
            quiet(),
            quiet(),
            quiet() | dict(step="queue", seed=1, cpu=None),
        ]
        result = resource_check(rows, plan)
        self.assertEqual(result["preflight_quiet"], 2)
        self.assertEqual(result["postflight_warnings"][0]["arm"], "queue")
        with self.assertRaises(Invalid):
            resource_check(rows[1:], plan)
        with self.assertRaises(Invalid):
            resource_check(rows, [dict(seed=1, first="queue")])
        rows[4]["gpu"] = 60
        with self.assertRaises(Invalid):
            resource_check(rows, plan)

    def test_exact_descriptive_interval(self):
        stats = median_interval([2, 9])
        self.assertEqual(stats["resamples"], 4)
        self.assertEqual(stats["kind"], "exhaustive")
        self.assertAlmostEqual(stats["low"], 2.2625)
        self.assertAlmostEqual(stats["high"], 8.7375)

    def test_anonymous_staging(self):
        file = self.root / "model"
        file.write_text("example model" * 1024)
        meta = dict(
            file=str(file), size=file.stat().st_size, mtime=file.stat().st_mtime_ns, sha256=sha(file)
        )
        with (
            patch("tools.metalswarm.local.stage.free_gb", return_value=10),
            patch("tools.metalswarm.local.stage.sample", return_value=quiet()),
        ):
            temp, info = cache_shard(self.root, meta)
            with temp:
                self.assertEqual(os.fstat(temp.fileno()).st_nlink, 0)
                self.assertEqual(temp.read(), file.read_bytes())
                self.assertEqual(info["sha256"], meta["sha256"])
            self.assertTrue(temp.closed)
            with self.assertRaises(Invalid):
                cache_shard(self.root, meta | dict(sha256="0" * 64))
            with self.assertRaises(Blocked):
                cache_shard(self.root, meta, reserve=12)
            self.assertEqual(list(self.root.iterdir()), [file])
