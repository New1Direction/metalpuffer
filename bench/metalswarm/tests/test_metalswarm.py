"""python3 -m unittest discover -s bench/metalswarm/tests

The machine in these tests is fake and its numbers are drawn from a random
generator. test_simulated_is_never_verified checks that such a campaign cannot
produce a verified result.
"""

import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import campaign  # noqa: E402
import dashboard  # noqa: E402
import judge  # noqa: E402
import ledger  # noqa: E402
import trial  # noqa: E402

MAC = {"system": "Darwin", "chip": "Apple M4", "gpu_cores": 10}
FAKE = {"system": "simulated", "chip": "none"}


class Machine:
    """Pretends to launch. `gain` seconds faster, `loss` points worse, or a crash at some launch."""

    def __init__(self, folder, gain=0.0, loss=0.0, crash=None, stop=None, audit=True, noise=0.004, dirty=0.0):
        self.folder, self.gain, self.loss, self.crash, self.stop, self.ok, self.noise = folder, gain, loss, crash, stop, audit, noise
        self.count, self.candidates, self.dirty = 0, 0, dirty

    def state(self):
        return {"thermal": 0.0, "memory_pressure": 1.0, "swap_mb": 0.0}

    def tree(self, name, experiment, scorer):
        path = self.folder / "trees" / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def drop(self, name):
        pass

    def gates(self, *args):
        pass

    def audit(self, out, seed):
        return self.ok

    def sustained(self, tree, experiment, seconds, out):
        out.mkdir(parents=True)
        (out / "sustained.json").write_text('{"windows": [], "samples": []}')
        return {"ended_early": None, "files": {"sustained.json": campaign.sha(out / "sustained.json")}}

    def launch(self, tree, scorer, seed, experiment, out):
        self.count += 1
        if self.stop and self.count == self.stop:
            raise KeyboardInterrupt
        out.mkdir(parents=True)
        quiet = {"contaminated": random.Random(f"d{seed}").random() < self.dirty, "before": self.state(), "after": self.state(), "foreign_gpu": {"percent": 0.0, "top": ""}}
        rng = random.Random(f"{seed}{bool(experiment)}")
        if experiment:
            self.candidates += 1
            if self.candidates == self.crash:
                return {**campaign.read_row(out, 1), **quiet}
        changed = experiment and (self.gain or self.loss)
        score = 853 - (self.loss if experiment else 0) + random.Random(seed).gauss(0, 4)
        train = 0.4 - (self.gain if experiment else 0) + rng.gauss(0, self.noise)
        ticks = [0, int(train * 1e9), int((train + 0.28) * 1e9)]
        weights = f"{seed}{'x' if changed else ''}"
        (out / "net.mpw").write_text(weights)
        (out / "result.json").write_text(json.dumps(dict(ticks=ticks, score=score, engine_s=train - 0.04, sps=7.9e6,
                                                         mpw_sha256=weights, episode_sha256=weights)))
        log = [dict(iter=i, steps=i * trial.BATCH, elapsed_s=i * 0.002, ep_return=float(i), rollout_ms=0.7, gae_ms=0.0,
                    train_ms=1.3, sync_ms=0.03) for i in range(1, 173)]
        (out / "train.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
        return {**campaign.read_row(out, 0), **quiet}


def plan(host=FAKE, **options):
    short = dict(cooldown_s=0, rest_s=0, aa_pairs=8, screen_pairs=6, confirm_pairs=24, cold_pairs=4, min_free_gb=0, **options)
    return campaign.make_plan(host, ["fixed-budget-140-rollouts"], **short)


class Case(unittest.TestCase):
    slug = "fixed-budget-140-rollouts"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "c"
        # Fake trees hold no files to hash.
        self.addCleanup(setattr, campaign.Campaign, "lock", campaign.Campaign.lock)
        campaign.Campaign.lock = lambda *a, **k: None

    def go(self, host=FAKE, options=None, **machine):
        if not self.folder.exists():
            campaign.create(self.folder, plan(host, **(options or {})))
        c = campaign.Campaign(self.folder, Machine(self.folder, **machine))
        c.run()
        return c


class CampaignTest(Case):
    def test_real_gain_passes_every_stage(self):
        c = self.go(MAC, gain=0.06)
        self.assertEqual(campaign.verified_by(c.log, self.slug), "verified")
        self.assertEqual(campaign.verify(self.folder), [])

    def test_the_baseline_can_be_measured_alone(self):
        campaign.create(self.folder, {**plan(MAC), **{k: v for k, v in campaign.make_plan(MAC, []).items() if k in ("order", "hypotheses", "experiments")}})
        c = campaign.Campaign(self.folder, Machine(self.folder))
        c.run()
        self.assertEqual(c.log.events[-1]["event"], "finished")
        self.assertEqual({e["slug"] for e in c.log.of("launch")}, {"baseline"})
        self.assertEqual(len(c.log.of("sustained")), 1)
        self.assertEqual(campaign.verify(self.folder), [])

    def test_simulated_is_never_verified(self):
        c = self.go(FAKE, gain=0.06)
        self.assertEqual(campaign.verified_by(c.log, self.slug), "simulated")

    def test_no_gain_is_rejected(self):
        self.assertEqual(campaign.verified_by(self.go(MAC).log, self.slug), "rejected")

    def test_learning_loss_is_rejected_despite_speed(self):
        c = self.go(MAC, gain=0.1, loss=30)
        self.assertEqual(campaign.verified_by(c.log, self.slug), "rejected")

    def test_crash_rejects_at_once_and_is_kept(self):
        c = self.go(MAC, gain=0.06, crash=2)
        self.assertEqual(campaign.verified_by(c.log, self.slug), "rejected")
        self.assertEqual(sum(not e["row"]["ok"] for e in c.log.of("launch")), 1)
        self.assertEqual(len(c.rows(self.slug, "screen")), 4)

    def test_evaluator_disagreement_rejects(self):
        c = self.go(MAC, gain=0.06, audit=False)
        self.assertEqual(campaign.verified_by(c.log, self.slug), "rejected")

    def test_resume_after_a_crash_never_reuses_a_seed(self):
        with self.assertRaises(KeyboardInterrupt):
            self.go(MAC, gain=0.06, stop=31)
        first = [e["seed"] for e in campaign.Log(self.folder / "events.jsonl").of("pair")]
        c = self.go(MAC, gain=0.06)
        seeds = [e["seed"] for e in c.log.of("pair")]
        self.assertEqual(seeds[: len(first)], first)
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertEqual(campaign.verified_by(c.log, self.slug), "verified")
        self.assertEqual(campaign.verify(self.folder), [])

    def test_deadline_stops_before_the_next_launch(self):
        c = self.go(MAC, {"hours": 0.0})
        self.assertEqual(c.log.of("launch"), [])
        self.assertEqual(c.log.of("stopped")[0]["reason"], "the time budget is spent")

    def test_edited_log_and_changed_raw_file_are_found(self):
        self.go(MAC, gain=0.06)
        raw = next((self.folder / "raw").rglob("result.json"))
        raw.write_text(raw.read_text().replace("7900000.0", "9900000.0"))
        self.assertTrue(any("result.json" in x for x in campaign.verify(self.folder)))
        path = self.folder / "events.jsonl"
        path.write_text(path.read_text().replace('"verdict": "advance"', '"verdict": "passed"', 1))
        with self.assertRaises(SystemExit):
            campaign.Log(path)

    def test_a_line_torn_by_a_power_cut_is_set_aside(self):
        self.go(MAC, options={"hours": 0.0})
        path = self.folder / "events.jsonl"
        whole = path.read_text()
        path.write_text(whole + '{"n": 99, "ev')
        self.assertEqual(len(campaign.Log(path).events), len(whole.splitlines()))
        self.assertEqual(path.read_text(), whole)

    def test_noise_buys_more_pairs_and_too_much_noise_decides_nothing(self):
        c = self.go(MAC, gain=0.06, dirty=0.1)
        self.assertEqual(campaign.verified_by(c.log, self.slug), "verified")
        self.assertGreater(len(c.rows(self.slug, "confirm")), 48)

    def test_a_baseline_drowned_in_noise_stops_and_can_resume(self):
        c = self.go(MAC, gain=0.06, dirty=0.9)
        self.assertIn("too noisy", c.log.of("stopped")[0]["reason"])
        self.assertEqual(c.log.of("verdict", stage="aa"), [])
        c = self.go(MAC, gain=0.06)
        self.assertEqual(campaign.verified_by(c.log, self.slug), "verified")

    def test_a_running_campaign_keeps_its_order_and_control(self):
        c = self.go(MAC, gain=0.06)
        orders = [e["order"][0] for e in c.log.of("pair")]
        self.assertGreater(orders.count("control"), 5)
        self.assertGreater(orders.count("candidate"), 5)


class WorktreeTest(unittest.TestCase):
    """The real worktree code, with only the compiler replaced."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.mac = campaign.Mac(Path(temp.name), {"commit": campaign.git("rev-parse", "HEAD")})
        self.mac._run = lambda *a, **k: None
        self.addCleanup(self.mac.drop, "t")

    def test_patch_lands_only_in_its_own_tree(self):
        before = campaign.git("status", "--porcelain")
        e = {**json.loads(campaign.EXPERIMENTS.read_text())["cut-dead-cosine-tail"], "phase": "train"}
        e["patch_sha256"] = campaign.sha(campaign.HERE / e["patch"])
        tree = self.mac.tree("t", e, scorer=False)
        self.assertIn("lr_iters", (tree / "src/ppo.mm").read_text())
        self.assertEqual(campaign.locked_hash(tree), campaign.locked_hash(campaign.ROOT))
        self.assertEqual(campaign.git("status", "--porcelain"), before)
        with self.assertRaisesRegex(campaign.Stop, "changed since the plan"):
            self.mac.tree("t", {**e, "patch_sha256": "0"}, scorer=False)

    def test_patch_to_the_environment_or_evaluator_is_refused(self):
        plain = self.mac.tree("t", None, scorer=False)
        for name in ("examples/puffer_breakout.metal", "bench/head_to_head/evaluate.py"):
            (plain / name).write_text((plain / name).read_text() + "\n")
            self.assertNotEqual(campaign.locked_hash(plain), campaign.locked_hash(campaign.ROOT))
            patch = self.mac.folder / "bad.patch"
            patch.write_text(campaign.git("diff", cwd=plain) + "\n")
            campaign.git("checkout", "--", name, cwd=plain)
            with self.assertRaisesRegex(ValueError, "locked files"):
                self.mac.tree("t", {"patch": str(patch), "phase": "train", "patch_sha256": campaign.sha(patch)}, scorer=False)
            plain = self.mac.tree("t", None, scorer=False)

    def test_a_machine_that_is_not_a_mac_cannot_start(self):
        import host

        if sys.platform != "darwin":
            self.assertTrue(host.preflight()[0])


class ProcessTest(unittest.TestCase):
    """The real audit and sustained-run code, driving stand-in programs."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.mac = campaign.Mac(self.folder, {"commit": "x"})

    def test_audit_tells_a_difference_from_a_breakdown(self):
        home = self.folder / "trees/control/bench/verification"
        home.mkdir(parents=True)
        out = self.folder / "raw/1-candidate"
        out.mkdir(parents=True)
        for body, want in (("pass", True), ("raise ValueError('original evaluator bytes differ')", False),
                           ("raise ValueError('disk full')", None), ("raise OSError('no evaluator')", None)):
            (home / "oracle.py").write_text(f"OFFSET = 7\ndef reference(*a, **k):\n    {body}\n")
            if want is None:
                with self.assertRaises(campaign.Stop):
                    self.mac.audit(out, 1)
            else:
                self.assertIs(self.mac.audit(out, 1), want)

    def sustain(self, body):
        tree = self.folder / "tree"
        tree.mkdir()
        engine = tree / "metalpuffer"
        engine.write_text(f"#!{sys.executable}\nimport sys, json, time\na = sys.argv\nassert '--lr-total-steps' not in a\n"
                          "f = open(a[a.index('--log') + 1], 'w')\n" + body)
        engine.chmod(0o755)
        e = json.loads(campaign.EXPERIMENTS.read_text())["cut-dead-cosine-tail"]
        return self.mac.sustained(tree, e, 1.5, self.folder / "s")

    def test_sustained_run_is_stopped_and_sampled(self):
        got = self.sustain("for i in range(1, 9):\n    f.write(json.dumps(dict(elapsed_s=i, steps=i * 5000000)) + '\\n')\n"
                           "f.write('{\"elapsed')\nf.flush()\ntime.sleep(60)\n")
        self.assertIsNone(got["ended_early"])
        d = json.loads((self.folder / "s/sustained.json").read_text())
        self.assertEqual([w["sps"] for w in d["windows"]], [5e6] * 8)
        self.assertTrue(d["samples"])

    def test_sustained_run_that_dies_is_recorded(self):
        self.assertEqual(self.sustain("sys.exit(3)\n")["ended_early"], 3)


class DashboardTest(Case):
    def test_same_files_same_bytes_and_no_outside_links(self):
        self.go(FAKE, gain=0.06, crash=2)
        a, b = (dashboard.Page(self.folder).html() for _ in range(2))
        self.assertEqual(a, b)
        self.assertIn("Simulated campaign", a)
        self.assertIn("launch failed", a)
        self.assertNotIn("http", a.replace("http-equiv", ""))

    def test_empty_sections_say_so(self):
        page = dashboard.Page(None).html()
        self.assertIn("No campaign has run on an M4 yet", page)
        self.assertGreaterEqual(page.count("Not measured."), 3)

    def test_every_mark_is_a_recorded_run(self):
        runs = dashboard.cohort.load("validate")
        page = dashboard.Page(None).html()
        for r in runs:
            self.assertIn(f", seed {r['seed']}: {r['score']:.1f}<", page)


class JudgeTest(unittest.TestCase):
    h = {"objective": "time_to_700", "semantics": "exact", "saving_ms": [5, 10, 20]}

    def rows(self, n, gain=0.02, score=lambda i: (853, 853), sha=lambda i: "a", dirty=lambda i: False):
        out = []
        for i in range(n):
            for k, arm in enumerate(("control", "candidate")):
                out.append(dict(arm=arm, seed=i, ok=True, score=score(i)[k], total_s=0.66 - gain * k + 0.001 * (i % 5),
                                sps=8e6, contaminated=dirty(i), mpw_sha256=sha(i) if k else "a", episode_sha256="a"))
        return out

    def test_exact_claim_dies_on_one_different_hash(self):
        got = judge.confirm(self.rows(40, sha=lambda i: "b" if i == 30 else "a"), self.h, 0.005, 0.01, 30)
        self.assertEqual(got[0], "rejected")
        self.assertIn("differs", got[1])

    def test_no_loss_of_score_is_accepted(self):
        """The owner's rule. A 3-point loss hidden in ordinary seed noise is not detected, and not accepted either."""
        learning, rng = {**self.h, "semantics": "learning"}, random.Random(2)
        verdict = lambda f: judge.confirm(self.rows(160, score=f), learning, 0.005, 0.01, 120)[:2]  # noqa: E731
        self.assertEqual(verdict(lambda i: (853, 850 + rng.gauss(0, 14))), ("rejected", "cannot rule out a loss of score"))
        self.assertEqual(verdict(lambda i: (rng.gauss(850, 45), rng.gauss(847, 45))), ("rejected", "cannot rule out a loss of score"))
        self.assertEqual(verdict(lambda i: (853, 853))[0], "passed")
        self.assertEqual(verdict(lambda i: (853, 870 + rng.gauss(0, 14)))[0], "passed")

    def test_noisy_pairs_leave_timing_but_not_scores(self):
        d = judge.describe(self.rows(20, dirty=lambda i: i < 5, score=lambda i: (853, 100 if i < 5 else 853)))
        self.assertEqual((d["pairs"], d["timed_pairs"]), (20, 15))
        self.assertEqual(d["misses"]["700"], [0, 5])

    def test_too_few_clean_pairs_is_not_a_pass(self):
        self.assertEqual(judge.confirm(self.rows(20), self.h, 0.005, 0.01, 30)[0], "inconclusive")

    def test_no_stage_is_decided_by_one_clean_pair(self):
        rows = self.rows(30, gain=0.0, dirty=lambda i: i > 0)
        self.assertEqual(judge.aa(rows, 0.005, 23)[0], "inconclusive")
        self.assertEqual(judge.cold(rows, "time_to_700", 4)[0], "inconclusive")
        self.assertEqual(judge.screen(rows, self.h, 0.005, 9)[0], "inconclusive")

    def test_excess_limit_holds_its_error_rate(self):
        for n, rate in ((12, 4 / 247), (60, 4 / 247), (160, 22 / 247)):
            k, rng = judge.excess_limit(n, rate), random.Random(1)
            hits = sum(sum(rng.random() < rate for _ in range(n)) - sum(rng.random() < rate for _ in range(n)) >= k for _ in range(4000))
            self.assertLess(hits / 4000, 0.06)

    def test_the_unchanged_recipe_is_not_rejected_for_its_own_misses(self):
        got = judge.screen(self.rows(12, score=lambda i: (853, 650 if i == 3 else 853)), {**self.h, "semantics": "learning"}, 0.005, 9)
        self.assertEqual(got[0], "advance")


class TrialTest(unittest.TestCase):
    base = ["trainer", "--num-envs", "512", "--bptt", "32", "--total-steps", "2818048", "--seed", "1"]

    def test_only_declared_training_flags(self):
        for flags in ({"--env-metal": "x"}, {"--seed": 2}, {"--load": "x"}, {"--clamp-rewards": 1}):
            with self.assertRaises(ValueError):
                trial.override(self.base, {}, flags, {})
        with self.assertRaises(ValueError):
            trial.override(self.base, {}, {}, {"MP_NO_PSO_CACHE": "0"})

    def test_shape_and_env(self):
        args, env, steps = trial.override(self.base, {"MP_CPU_SHARE": "0"}, {"--num-envs": 1024, "--bptt": 16}, {"MP_CPU_SHARE": None})
        self.assertEqual((args[2], args[4], env, steps), ("1024", "16", {}, 2818048))
        with self.assertRaises(ValueError):
            trial.override(self.base, {}, {"--num-envs": 1024}, {})

    def test_every_experiment_is_launchable(self):
        for slug, e in json.loads(campaign.EXPERIMENTS.read_text()).items():
            if slug != "_":
                trial.override(self.base, {}, e.get("flags", {}), e.get("env", {}))
                if e.get("patch"):
                    subprocess.run(["git", "apply", "--check", str(campaign.HERE / e["patch"])], cwd=campaign.ROOT, check=True)


class LedgerTest(unittest.TestCase):
    def setUp(self):
        self.items = ledger.load(ledger.MERGED)

    def test_every_hypothesis_and_quote_checks_out(self):
        self.assertEqual(ledger.check_all(self.items), [])

    def test_invented_quote_and_impossible_saving_are_refused(self):
        h = json.loads(json.dumps(next(x for x in self.items if any(e["kind"] == "code" for e in x["evidence"]))))
        next(e for e in h["evidence"] if e["kind"] == "code")["quote"] = "this text is not in the file"
        self.assertTrue(any("quote not found" in x for x in ledger.check(h)))
        h["saving_ms"] = [1, 2, 900]
        self.assertTrue(any("whole" in x for x in ledger.check(h)))

    def test_rank_ignores_input_order_and_sinks_rulings(self):
        a = ledger.ranked(self.items)
        self.assertEqual([h["slug"] for h in a], [h["slug"] for h in ledger.ranked(self.items[::-1])])
        flags = [h["runnable"] for h in a]
        self.assertEqual(flags, sorted(flags, reverse=True))
        self.assertTrue(all(h["note"] for h in a if not h["runnable"]))


if __name__ == "__main__":
    unittest.main()
