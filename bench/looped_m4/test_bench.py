"""Small deterministic tests for parsing, scheduling and validation. No Metal device required."""
import csv
import json
import re
import shlex
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import episodes
import run_bench as bench
import verify_t700 as verify


class ProtocolTests(unittest.TestCase):
    def test_gate_screen_only_changes_initial_gate(self):
        source = (bench.REPO / "src/network.mm").read_text()
        original = source.splitlines()
        for gate in (0, 0.25, 1):
            changed = bench.gate_source(source, gate).splitlines()
            self.assertEqual(len(original), len(changed))
            self.assertEqual([b.strip() for a, b in zip(original, changed) if a != b],
                             [f"const float g_init = {float(gate)}f;"])
        for text, value in [("", 1), (source + source, 1), (source, float("inf")), (source, "x")]:
            with self.assertRaises(ValueError):
                bench.gate_source(text, value)
        invalid = {"arms": [dict(name="bad", flags=["--m4-maxout"], loop_gate_init=0)], "order_seed": 1}
        with self.assertRaisesRegex(ValueError, "looped MLP"):
            bench.run_plan(invalid, [1])

    def test_first_fresh_trial_misses_the_timing_target(self):
        control, candidate = (verify.read_arm(bench.HERE, name) for name in ("fresh_main", "fresh_mingru_m4"))
        result = verify.validate_fresh(control, candidate)
        self.assertTrue(result["learning_kept"] and result["noninferior"])
        self.assertAlmostEqual(result["median_s"], 4.0723)
        self.assertGreater(result["median_ci"][0], 4)
        self.assertLess(result["median_diff_ci"][1], 0)
        with self.assertRaisesRegex(ValueError, "changed hyperparameters"):
            altered = candidate["flags"] + ["--difficulty", "0.1"]
            verify.validate_fresh(control, dict(candidate, flags=altered))

    def test_first_crossing_uses_engine_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "train.jsonl"
            def row(i, score):
                return json.dumps(dict(iter=i, steps=i * 20, elapsed_s=i * 0.25, ep_return=score, sps=80))
            log.write_text("\n".join([row(1, 699), row(2, 700), row(3, 695), row(4, 810)]))
            r = bench.parse_train_jsonl(log, "NaNs=NO")
            self.assertEqual((r["train_700_s"], r["train_700_steps"], r["train_700_warm_s"]), (0.5, 40, 0.25))
            self.assertEqual((r["warm_sps"], r["peak_return"], r["train_return"]), (80, 810, 810))
            self.assertTrue(bench.parse_train_jsonl(log, "NaNs=YES")["nonfinite"])
            log.write_text(row(1, 0) + "\n" + row(3, 710))
            with self.assertRaisesRegex(ValueError, "missing"):
                bench.parse_train_jsonl(log, "NaNs=NO")

    def test_incomplete_runs_stay_in_denominator(self):
        data = bench.load_arm("c12_mlp_d1_E1M4")
        s = bench.summarize_arm(data)
        self.assertEqual((s["n"], s["reached_700_count"]), (12, 4))
        self.assertIsNone(s["median_t700_s"])
        self.assertIsNone(s["p90_t700_s"])
        self.assertAlmostEqual(s["hit_median_s"], 2.8133)
        self.assertAlmostEqual(s["mean_eval_score"], 662.31266, places=4)
        data["runs"].append({"seed": 999, "exit_code": 124, "error": "timeout"})
        s = bench.summarize_arm(data)
        self.assertEqual((s["n"], s["reached_700_count"]), (13, 4))
        self.assertIsNone(s["mean_eval_score"])

    def test_preserve_partial_training_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "train.jsonl"
            log.write_text('{"iter":1,"steps":20,"elapsed_s":0.25,"ep_return":325,"sps":80,"kl":nan}\n')
            output = "GPU: Apple M4 | Env 'puffer_breakout' NaNs=YES"
            run = bench.attach_training({"exit_code": 1, "seed": 302}, log, output)
            self.assertEqual(run["error"], "nonfinite training metrics")
            self.assertEqual((run["iters"], run["steps"], run["nonfinite"]), (1, 20, True))
            self.assertFalse(bench.reached(run))
        data = verify.read_arm(bench.HERE, "s5d_L1_B2048")
        failed = [r for r in data["runs"] if r.get("error")]
        self.assertEqual([(r["seed"], r["iters"], r["nonfinite"]) for r in failed], [(302, 446, True)])
        summary = bench.summarize_arm(data)
        self.assertEqual((summary["n"], summary["reached_700_count"]), (12, 11))
        self.assertIsNone(summary["median_t700_s"])
        self.assertIsNone(summary["mean_eval_score"])

    def test_selection_and_independent_final_plan(self):
        selection = verify.select_finalist()
        archived = json.loads((bench.HERE / "profiles/m4_validation/selection.json").read_text())
        self.assertEqual(selection["selected_arm"], archived["selected_arm"])
        self.assertEqual([o["eligible"] for o in selection["options"]], [False, False, True, True])
        self.assertEqual(selection["selected_arm"], "s5d_L2_B4096")
        spec = json.loads((bench.HERE / "specs/final.json").read_text())
        self.assertEqual(spec["selected_arm"], selection["selected_arm"])
        seeds = bench.parse_seeds(spec["seeds"])
        self.assertEqual(seeds, verify.FINAL_SEEDS)
        self.assertTrue(set(seeds).isdisjoint(verify.FRESH + list(range(301, 313))))
        arms, plan = bench.run_plan(spec, seeds)
        self.assertEqual([a["revision"] for a in arms.values()], [verify.MAIN, verify.CANDIDATE])
        self.assertEqual(arms["final_main"]["flags"], bench.load_arm("orig_mingru")["flags"])
        self.assertEqual(arms["final_candidate"]["flags"], bench.load_arm(spec["selected_arm"])["flags"])
        self.assertEqual(len(set(plan)), 24)
        self.assertEqual(Counter(name for seed, name in plan[::2]), dict.fromkeys(arms, 6))

    def test_final_trial_checks_evidence_and_flags(self):
        control, candidate = (verify.read_arm(bench.HERE, name) for name in ("final_main", "final_candidate"))
        result = verify.validate_fresh(control, candidate, final=True)
        self.assertTrue(result["learning_kept"] and result["noninferior"])
        self.assertAlmostEqual(result["median_s"], 2.7495)
        self.assertLess(result["median_ci"][1], 3.50)
        self.assertLess(result["median_diff_ci"][1], 0)
        self.assertGreater(min(r["sps"] for r in candidate["runs"]), 13e6)
        with patch.object(verify, "select_finalist", return_value={"selected_arm": "s5d_L1_B2560"}):
            with self.assertRaisesRegex(ValueError, "development winner"):
                verify.validate_fresh(control, candidate, final=True)
        with patch.dict(candidate["runs"][0], {"export_revision": verify.MAIN}):
            with self.assertRaisesRegex(ValueError, "external checkpoint exporter"):
                verify.validate_fresh(control, candidate, final=True)

    def test_episode_audit_rejects_duplicate_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "episodes.csv"
            record = {("arm", 1): {"eval": {"envs": 2, "episodes": 2}}}
            with file.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["arm", "seed", *episodes.FIELDS])
                writer.writerows([["arm", 1, 0, 0, 700, 7200, 2400, 0]] * 2)
            with self.assertRaisesRegex(ValueError, "one episode per environment"):
                episodes.audit(file, record)

    def test_stock_depth_controls(self):
        for stem, count in [("stock_screen", 3), ("stock_paired", 12)]:
            spec = json.loads((bench.HERE / f"specs/{stem}.json").read_text())
            seeds = bench.parse_seeds(spec["seeds"])
            self.assertEqual(len(seeds), count)
            self.assertTrue(set(seeds).isdisjoint(verify.FRESH + verify.FINAL_SEEDS))
            self.assertEqual(spec["export_revision"], verify.CANDIDATE)
            arms, plan = bench.run_plan(spec, seeds)
            self.assertEqual(len(set(plan)), 9 if count == 3 else 72)
            for column in zip(*bench.orders(spec, seeds)):
                self.assertEqual(Counter(column), dict.fromkeys(arms, count // len(arms)))
            for name, arm in arms.items():
                depth = name[-1]
                flags = bench.load_arm(f"main_d{depth}")["flags"].copy()
                if "stock" in name:
                    self.assertEqual(arm["revision"], verify.MAIN)
                    flags[flags.index("--m4-maxout")] = "--fused-env-rollout"
                else:
                    self.assertEqual(arm["revision"], verify.CANDIDATE)
                    flags[flags.index("--minibatches") + 1] = "4"
                self.assertEqual(arm["flags"], flags)

    def test_balanced_order_and_builds(self):
        spec = json.loads((bench.HERE / "specs/holdout.json").read_text())
        self.assertEqual(bench.parse_seeds(spec["seeds"]), verify.FRESH)
        self.assertEqual(bench.FINAL, dict(envs=1024, seed=900002, max_steps=36000, episodes_per_env=1))
        arms, plan = bench.run_plan(spec, verify.FRESH)
        self.assertEqual([a["revision"] for a in arms.values()], [verify.MAIN, verify.CANDIDATE])
        self.assertEqual(arms["fresh_main"]["flags"], bench.load_arm("orig_mingru")["flags"])
        self.assertEqual(arms["fresh_mingru_m4"]["flags"], bench.load_arm("c12_mingru_M4")["flags"])
        self.assertEqual(len(set(plan)), 24)
        self.assertEqual(Counter(name for seed, name in plan[::2]), dict.fromkeys(arms, 6))
        self.assertEqual(plan, bench.run_plan(spec, verify.FRESH)[1])
        for k in (3, 4, 6):
            spec["arms"] = [{"name": str(i)} for i in range(k)]
            order = bench.orders(spec, verify.FRESH)
            for column in zip(*order):
                self.assertEqual(set(Counter(column).values()), {12 // k})

    def test_reject_duplicate_seeds_and_unsafe_names(self):
        for s in ("1,1", "2-4,4", "3-2", ""):
            with self.assertRaises(ValueError):
                bench.parse_seeds(s)
        for names in (["a", "a"], ["../a"], [], ["/tmp/file"]):
            with self.assertRaises(ValueError):
                bench.orders({"order_seed": 0, "arms": [{"name": a} for a in names]}, [1])

    def test_do_not_overwrite_data(self):
        args = type("Args", (), dict(spec=bench.HERE / "specs/phase1_baseline.json", seeds=None,
                                     save=False, eval=False, dry_run=False, output=None))
        with patch.object(bench, "build_snapshot") as build:
            with self.assertRaisesRegex(SystemExit, "already has records"):
                bench.cmd_interleaved(args)
            build.assert_not_called()

    def test_report_reproduces_candidate(self):
        report = (bench.HERE / "README.md").read_text().replace("\\\n", " ")
        launch = next(line for line in report.splitlines() if line.startswith("caffeinate "))
        args = shlex.split(launch)
        self.assertEqual(args[args.index("./metalpuffer") + 1:args.index("--seed")],
                         bench.load_arm("final_candidate")["flags"])
        self.assertEqual(args[-7:], ["--seed", "601", "--no-tui", "--log", "$out/train.jsonl", "--save", "$out/ck"])
        for link in re.findall(r"\]\(([^)]+)\)", report):
            self.assertTrue((bench.HERE / link).exists(), link)

    def test_profile_rejects_generic_dispatch(self):
        def mock_profile(cmd, **kwargs):
            depth = cmd[cmd.index("--loop-depth") + 1] if "--loop-depth" in cmd else None
            self.assertEqual(kwargs["env"]["MP_PROFILE_KERNELS"], "1")
            self.assertEqual(cmd[cmd.index("--total-steps") + 1], "4194304")
            stream = kwargs["stdout"]
            print("GPU: Apple M4 | Env 'puffer_breakout' NaNs=NO", file=stream)
            print("[profile] GPU time per iteration over 29 iterations", file=stream)
            print("[profile] host encode + submit 0.5 ms/iter", file=stream)
            if depth:
                kernel = "gen" if depth == fallback else "1tg"
                print(f"[profile] dispatch flash_ppo_train_h64_k128_{kernel}_f16 depth={depth} "
                      "obs_pad=120 threads=256 simd_width=32", file=stream)
                print("[profile]   flash_ppo   4.0 ms/iter", file=stream)
            else:
                print("arch=mingru(L=4,H=32) CPU+SME2 share: bwd_fused", file=stream)
            return bench.subprocess.CompletedProcess(cmd, 0)

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            for fallback in (None, "1", "2", "4"):
                args = type("Args", (), dict(output=Path(tmp) / str(fallback), dry_run=False, selected=False))
                with self.subTest(fallback=fallback), patch.object(bench.subprocess, "run", side_effect=mock_profile):
                    if fallback:
                        with self.assertRaisesRegex(SystemExit, f"depth {fallback}"):
                            bench.cmd_profile(args)
                    else:
                        self.assertEqual(bench.cmd_profile(args), 0)
                        self.assertEqual(len(list(args.output.glob("*.txt"))), 5)

    def test_reject_development_and_incomplete_pairs(self):
        a, b = bench.load_arm("orig_mingru"), bench.load_arm("c12_mingru_M4")
        with self.assertRaisesRegex(ValueError, "wrong workload"):
            verify.validate_fresh(a, b)
        b["runs"].pop()
        with self.assertRaisesRegex(ValueError, "unpaired"):
            verify.paired_results(a, b)

    def test_fresh_gate_requires_each_seed_and_the_full_protocol(self):
        # Synthetic in-memory input only. No benchmark result is written by this test.
        spec = json.loads((bench.HERE / "specs/holdout.json").read_text())
        arms, plan = bench.run_plan(spec, verify.FRESH)
        rows = []
        for name, a in arms.items():
            d = dict(row=name, flags=a["flags"], runs=[])
            for seed in verify.FRESH:
                d["runs"].append(dict(
                    seed=seed, commit=a["revision"], dirty=False, order=plan.index((seed, name)),
                    exit_code=0, stalled=False, nonfinite=False, reached_700=True, asleep_s=0,
                    steps=54919168, iters=419, train_700_steps=45088768, engine_wall_s=4.5,
                    train_700_s=3.9, peak_return=801, binary_sha16="0"*16,
                    dispatch=["GPU: Apple M4 |", "Env 'puffer_breakout': arch=mingru(L=4,H=32)", "CPU+SME2 share:"],
                    eval_episodes=1024, eval_score=800, mpw_sha256="0"*64, checkpoint_sha256="1"*64,
                    eval=dict(bench.FINAL, policy_kind="metalpuffer", protocol="fixed", score_mean=800, episodes=1024)))
            rows.append(d)
        with patch.object(verify, "paired_results", return_value=True):
            self.assertTrue(verify.validate_fresh(*rows))
            for key, invalid in [("seed", 301), ("dirty", True), ("exit_code", 1), ("reached_700", False),
                                 ("asleep_s", 3), ("train_700_s", 0), ("order", -1), ("eval_episodes", 512)]:
                with self.subTest(key=key), patch.dict(rows[1]["runs"][3], {key: invalid}):
                    with self.assertRaises(ValueError):
                        verify.validate_fresh(*rows)
            rows[0]["runs"][0]["eval"]["max_steps"] = 2000
            with self.assertRaisesRegex(ValueError, "evaluation"):
                verify.validate_fresh(*rows)

    def test_timing_and_learning_uncertainty(self):
        result = verify.paired_results(bench.load_arm("orig_mingru"), bench.load_arm("c12_mingru_M4"))
        self.assertTrue(result["noninferior"] and result["learning_kept"])
        self.assertAlmostEqual(result["median_s"], 3.99685)
        self.assertLess(result["median_ci"][0], 4)
        self.assertGreater(result["median_ci"][1], 4)
        self.assertGreater(result["train_700_s"]["bootstrap_ci"][1], 0)
        self.assertGreater(result["eval_score"]["bootstrap_ci"][0], 0)

    def test_csv_keeps_late_metrics_even_after_a_failure(self):
        rows = {"row": "fixture", "runs": [{"seed": 1, "exit_code": 1},
                                          {"seed": 2, "eval_score": 800, "eval": {"episodes": 1024}}]}
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "RESULTS_DIR", Path(tmp) / "results"):
            bench.save_arm(rows)
            self.assertEqual(verify.read_arm(Path(tmp), "fixture"), rows)


if __name__ == "__main__":
    unittest.main()
