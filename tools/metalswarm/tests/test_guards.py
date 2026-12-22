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

    def test_factor_balance(self):
        from tools.metalswarm.attribution import ARMS, contrasts, order_for
        from tools.metalswarm.common import PIN

        archive = dict(
            kind="archive audit only",
            release=PIN,
            rows=[dict(seed=k, policy=str(k), games=str(k)) for k in range(263201, 263231)],
        )
        plan = order_for(archive, 8)
        self.assertEqual(order_for(archive, 8), plan)
        for start in (0, 4):
            seq = [row["arms"] for row in plan[start : start + 4]]
            self.assertTrue(all(set(s) == set(ARMS) for s in seq))
            self.assertTrue(all(set(c) == set(ARMS) for c in zip(*seq, strict=True)))
            self.assertEqual(len({pair for row in seq for pair in zip(row, row[1:])}), 12)
        with self.assertRaises(Invalid):
            order_for(archive, 6)
        effects = contrasts(dict(packed_ms=10, dense_ms=13, generic_ms=15, both_ms=18))
        self.assertEqual(effects["mean_sparse_effect_ms"], 3)
        self.assertEqual(effects["mean_projection_effect_ms"], 5)
        self.assertEqual(effects["combined_ms"], 8)
        self.assertEqual(effects["interaction_ms"], 0)

    def test_shared_proof_uses_raw_files(self):
        from tools.metalswarm.common import inventory
        from tools.metalswarm.trials import verify_regression

        rev = "1" * 40
        folder = self.root / "regression" / rev
        sample = folder / "evidence/shipping/file"
        seal(sample, dict(run=1))
        log = folder.with_suffix(".log")
        seal(log, b"test")
        reports = {
            k: dict(
                pass_return=True,
                pass_sps=True,
                sps=dict(before=100, after=98),
                logged_return=dict(before=82, after=82),
            )
            for k in ("A", "B")
        }
        seal(folder / "summary.json", reports)
        data = dict(
            files=inventory(folder / "evidence"),
            log=sha(log),
            passed=True,
            results=reports,
            summary=sha(folder / "summary.json"),
            shared_changes=["src/ppo.mm"],
        )
        with (
            Journal(self.root, create=True) as j,
            patch("tools.metalswarm.trials.touched_shared_sources", return_value=["src/ppo.mm"]),
        ):
            j.set("regression:" + rev, data)
            self.assertEqual(verify_regression(j, {"revision": rev}), data)
            atomic(sample, dict(run=2))
            with self.assertRaises(Invalid):
                verify_regression(j, {"revision": rev})

    def test_lab_index_rejects_foreign_path(self):
        from tools.metalswarm.receipts import check_files

        seal(self.root / "proof", b"reference")
        evidence = {"proof": sha(self.root / "proof")}
        self.assertEqual(check_files(self.root, evidence), 1)
        sub = self.root / "sub"
        sub.mkdir()
        with self.assertRaises(Invalid):
            check_files(sub, {"../proof": evidence["proof"]})
        atomic(self.root / "proof", b"changed")
        with self.assertRaises(Invalid):
            check_files(self.root, evidence)

    def test_continuation_rejects_replacement(self):
        from tools.metalswarm.attribution import IDLE_EXPIRED, schedule_log

        plan = {"schedule": [{"seed": 5, "arms": ["packed", "dense", "generic", "both"]}]}
        seal(self.root / "plan.json", plan)

        def write(folder, name, err):
            seal(
                folder / "attempt.json",
                dict(eligible=False, issue=err, launches=[dict(variant=name, seed=5)]),
            )
            seal(folder / "resources.json", [quiet(), quiet(), quiet() | dict(step=name, seed=5)])

        write(self.root, "packed", IDLE_EXPIRED)
        segments, records, _ = schedule_log(self.root, plan)
        self.assertEqual(len(records), 1)
        follow = self.root / "segment-0001"
        seal(follow / "start.json", dict(parents=segments, offset=1, plan=sha(self.root / "plan.json")))
        write(follow, "dense", IDLE_EXPIRED)
        self.assertEqual(len(schedule_log(self.root, plan)[1]), 2)
        atomic(
            follow / "attempt.json",
            dict(eligible=False, issue=IDLE_EXPIRED, launches=[dict(variant="packed", seed=5)]),
        )
        with self.assertRaises(Invalid):
            schedule_log(self.root, plan)
