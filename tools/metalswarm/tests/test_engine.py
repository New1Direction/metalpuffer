import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.metalswarm.bench import factorial, original_command
from tools.metalswarm.clockwork import campaign_participation, readiness
from tools.metalswarm.common import PIN, REPO, Invalid, canonical, seal
from tools.metalswarm.engine import leased, next_action
from tools.metalswarm.faults import monitor_drill, verify_recovery
from tools.metalswarm.recipes import BASE, PACKED
from tools.metalswarm.research import (
    check_contribution,
    original_explanation,
    rerank,
    substantive,
    tool_sheet,
)
from tools.metalswarm.roles import PILOT
from tools.metalswarm.store import DetachedWorker, Journal
from tools.metalswarm.trials import Interrupted, queue_ablation, reduced_configs


class EngineTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name).resolve()
        self.j = Journal(self.root, create=True)
        self.addCleanup(self.j.close)
        self.j.register()

    def test_actual_killed_monitor(self):
        result = monitor_drill(self.root)
        verify_recovery(self.root / "monitor-journal", result, watchdog=True)
        with self.assertRaises(Invalid):
            verify_recovery(
                self.root / "monitor-journal",
                result | dict(replacement_pid=result["old_pid"]),
                watchdog=True,
            )
        self.assertNotEqual(result["old_pid"], result["replacement_pid"])
        self.assertTrue(result["deadline_unchanged"])
        self.assertEqual(result["launch_count"], 1)
        self.assertEqual(result["reserved_result"], "failed")

    def test_detached_worker_does_not_acknowledge(self):
        j = self.j
        j.owner_pid = 1
        with patch("tools.metalswarm.store.os.getppid", return_value=2):
            with self.assertRaises(DetachedWorker):
                j.beat()
        self.assertFalse(j.get("heartbeat"))

    def test_death_either_side_of_decision_commit(self):
        # A distinct process exits inside or immediately after the WAL transaction.
        # Only the second transaction may retain a note or resolve the lease.
        source = """
import os,sys
from tools.metalswarm.engine import leased
from tools.metalswarm.store import Journal
with Journal(sys.argv[1]) as j:
    def transaction(hb):
        with j.tx():
            j.remember("cpu-01", "transaction test", dict(value=19))
            j.finish_job(j.active_lease,19,agent="cpu-01")
            if sys.argv[2]=="inside":
                os._exit(77)
        os._exit(78)
    leased(j,"decision","cpu-01","test",transaction)
"""
        for stage, rc in (("inside", 77), ("committed", 78)):
            result = subprocess.run(
                [sys.executable, "-B", "-c", source, str(self.root), stage], cwd=REPO, timeout=15
            )
            self.assertEqual(result.returncode, rc)
            self.j.recover()
            self.j.chain()
            job = self.j.one("SELECT * FROM jobs WHERE name='decision'")
            self.assertEqual(job["state"], "ready" if stage == "inside" else "done")
            notes = self.j.rows("SELECT * FROM memory WHERE topic='transaction test'")
            self.assertEqual(len(notes), int(stage == "committed"))

        def unexpected(hb):
            self.fail("attempted to rerun a committed task")

        self.assertEqual(leased(self.j, "decision", "cpu-01", "test", unexpected), 19)
        self.assertEqual(self.j.one("SELECT COUNT(*) n FROM events WHERE kind='job_done'")["n"], 1)

    def test_atomic_job_owner_and_return(self):
        def task(hb):
            with self.j.tx():
                with self.assertRaisesRegex(Invalid, "different agent"):
                    self.j.finish_job(self.j.active_lease, False, agent="review-01")
                self.j.finish_job(self.j.active_lease, True, agent="cpu-01")
            return True

        self.assertTrue(leased(self.j, "one", "cpu-01", "test", task))
        self.assertEqual(len(self.j.rows("SELECT * FROM events WHERE kind='job_done'")), 1)

    def test_lease_failure_recovery_and_idempotence(self):
        count = []

        def action(hb):
            count.append(1)
            hb()
            if len(count) == 1:
                raise Interrupted("pause")
            return {"recovered": True}

        j = self.j
        with self.assertRaises(Interrupted):
            leased(j, "one", "cpu-01", "development", action)
        self.assertEqual(j.one("SELECT state FROM jobs")["state"], "ready")
        self.assertIsNone(j.active_lease)
        for _ in range(2):
            self.assertTrue(leased(j, "one", "cpu-01", "development", action)["recovered"])
        self.assertEqual(len(count), 2)
        with self.assertRaises(Invalid):
            leased(j, "one", "review-01", "review", action)

    def test_protect_plan_paths(self):
        for group, arm in (("../other", "candidate"), ("hold", "../../x"), ("", "candidate")):
            with self.assertRaises(Invalid):
                self.j.plan(group, [dict(seed=42, arm=arm, revision=PIN)])
        self.assertIsNone(self.j.one("SELECT id FROM launches"))

    def test_invalid_model_outputs(self):
        context = {"eval_ms": {"median": 489.6092}}
        entry = dict(
            observation="CPU evaluation took 489.61 ms on these examples.",
            hypothesis="Reuse the policy across consecutive groups in each worker.",
            risk="A stale state may change the game trajectory.",
            falsifier="Reject on any divergent ordered game field, even with similar scores.",
        )
        self.assertEqual(substantive(entry, "analysis", context), entry)
        for change in (
            {"hypothesis": entry["observation"]},
            {"observation": "Evaluation took 45 ms."},
            {"falsifier": "..."},
            {"risk": "literal JSON schema text"},
            {"saving_ms": 637.56},
        ):
            with self.assertRaises(Invalid):
                substantive(entry | change, "analysis", context)
        original_explanation("A new hypothesis about CPU evaluation.", "analysis", entry)
        for role, key in (("integration", "test"), ("review", "next_test")):
            prompt = "Reproduce independent controls, exact game fields and sampled actions."
            with self.assertRaises(Invalid):
                original_explanation(
                    prompt, role, {"reason": "These cases lack all ordered outputs.", key: prompt}
                )
        with self.assertRaises(Invalid):
            original_explanation(
                "Example. Reject if median frame time increases or pixel hashes differ.",
                "analysis",
                entry | {"falsifier": "Reject if median frame time increases or pixel hashes differ."},
            )
        with self.j.tx():
            self.j.remember(PILOT[0], "analysis", entry)
        with self.assertRaises(Invalid):
            check_contribution(self.j, PILOT[1], "analysis", entry)
        self.assertEqual(readiness(self.j, False)["credited"], 0)
        self.assertEqual(campaign_participation(self.j)["total"], 0)

    def test_ablation_is_independently_integrated(self):
        j = self.j
        origin = dict(
            id=41,
            owner="cpu-01",
            reviewer="review-01",
            area="cpu",
            risk="incorrect rows",
            falsifier="divergence in states",
            expected=1,
            kind="test-only",
            parents="[]",
            config=canonical(PACKED | dict(workers=9)),
        )
        for label, variant in reduced_configs(j, origin):
            child = queue_ablation(j, origin, label, variant)
            self.assertEqual(child, queue_ablation(j, origin, label, variant))
            self.assertEqual(child["state"], "proposed")
            self.assertNotEqual(child["owner"], child["reviewer"])
            with self.assertRaises(sqlite3.IntegrityError):
                j.db.execute("UPDATE experiments SET reviewer=owner")
        self.assertEqual(j.one("SELECT COUNT(*) n FROM experiments")["n"], 2)
        task = next_action(j, "integration")
        self.assertEqual(task["action"], "integration")
        self.assertEqual(task, next_action(j, "integration"))
        self.assertEqual(task["agent"], "coord-01")

    def test_no_credits_from_reranking_or_setup(self):
        self.j.set("bottlenecks", dict(eval_ms={"median": 480}, train_ms={"median": 200}))
        rerank(self.j)
        self.assertEqual(readiness(self.j, False)["credited"], 0)
        self.assertIsNone(self.j.get("start"))
        self.assertFalse(tool_sheet(dict(id="review-01", family="review"), 0)["scope"])
        self.assertTrue(tool_sheet(dict(id="ppo-01", family="ppo"), 0)["algebra"])

    def test_four_way_uses_new_arms_and_disjoint_edits(self):
        probe = self.root / "probe.txt"
        seal(probe, b"test artifact")
        reference = dict(root="frozen", digest="ref")
        cfg = PACKED | dict(rollouts=169, workers=7)
        build = dict(
            root="new", revision="revision", digest="build", scorer="file", probe=str(probe), config=cfg
        )
        order = factorial([1, 2, 3, 4], reference, probe, build)
        self.assertEqual(len(order), 16)
        self.assertEqual({x["arm"] for x in order[::4]}, {"BB", "BC", "CB", "CC"})
        for s in order:
            self.assertEqual(s["config"]["rollouts"], 169 if s["arm"][0] == "C" else 172)
            self.assertEqual(s["config"]["workers"], 7 if s["arm"][1] == "C" else 10)
            self.assertEqual(s["trainer"], "new" if s["arm"][0] == "C" else "frozen")

    def test_isolated_timed_child_imports(self):
        code = """from tools.metalswarm.common import REPO
from tools.metalswarm.timed import configure
from tools.metalswarm.recipes import BASE
launch, evaluator = configure(REPO, REPO, None, BASE)
launch.select(10, True)
assert evaluator.WORKERS == 10 and evaluator.sharded.__name__ == 'scheduled'
assert launch.command("gpu-short",42,REPO)[-1] == 2818048
"""
        subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO, check=True, timeout=20)

    def test_pinned_command_template(self):
        cmd = original_command(REPO, REPO, 42, self.root, BASE)
        self.assertEqual(cmd["eval_seed"], 7000042)
        self.assertEqual(cmd["MP_NO_PSO_CACHE"], 1)
        self.assertEqual(cmd["MP_CPU_SHARE"], "0")
        args = cmd["argv"]
        for flag, expected in (
            ("--total-steps", "2818048"),
            ("--num-envs", "512"),
            ("--bptt", "32"),
            ("--seed", "42"),
            ("--hidden", "32"),
            ("--layers", "1"),
            ("--minibatches", "4"),
        ):
            self.assertEqual(args[args.index(flag) + 1], expected)
        self.assertIn("--fp16", args)
        self.assertFalse(set(["--load", "--resume"]) & set(args))
        self.assertFalse((self.root / "net.mpw").exists())
