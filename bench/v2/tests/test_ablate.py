"""Tests of the v2 ablation's run script: how a run is summarised, how rows are stored and how the gate decides."""
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ablate  # noqa: E402


def line(it: int, ret: float, sps: float = 5.0e6, elapsed: float = 1.0, extra: str = "") -> str:
    return (f'{{"iter":{it},"steps":{it * 131072},"elapsed_s":{elapsed},"sps":{sps},"ep_return":{ret},'
            f'"vf_loss":0.01{extra}}}')


class SummariseTest(unittest.TestCase):
    def test_the_training_return_is_the_last_lines_ep_return(self) -> None:
        out = ablate.summarise([line(1, 0.0), line(2, 750.5), line(3, 712.25, sps=5.5e6, elapsed=9.5)], "NaNs=NO")
        self.assertEqual(out["train_return"], 712.25)
        self.assertEqual(out["peak_return"], 750.5)
        self.assertEqual(out["steps"], 3 * 131072)
        self.assertEqual(out["sps"], 5.5e6)
        self.assertEqual(out["wall_s"], 9.5)
        self.assertFalse(out["nonfinite"])
        self.assertFalse(out["stalled"])

    def test_a_non_finite_value_in_any_line_marks_the_run(self) -> None:
        out = ablate.summarise([line(1, 30.0, extra=',"pg_loss":nan'), line(2, 40.0)], "NaNs=NO")
        self.assertTrue(out["nonfinite"])

    def test_the_engines_own_nan_report_marks_the_run(self) -> None:
        self.assertTrue(ablate.summarise([line(1, 30.0)], "x | NaNs=YES | y")["nonfinite"])

    def test_a_run_that_ends_below_20_has_stalled(self) -> None:
        self.assertTrue(ablate.summarise([line(1, 6.4)], "NaNs=NO")["stalled"])
        self.assertFalse(ablate.summarise([line(1, 20.0)], "NaNs=NO")["stalled"])

    def test_the_first_time_the_training_return_reaches_700_is_recorded(self) -> None:
        out = ablate.summarise([line(1, 100.0, elapsed=1.0), line(2, 701.0, elapsed=2.5), line(3, 650.0, elapsed=4.0)],
                               "NaNs=NO")
        self.assertEqual(out["train_700_s"], 2.5)
        self.assertEqual(out["train_700_steps"], 2 * 131072)
        self.assertIsNone(ablate.summarise([line(1, 100.0)], "NaNs=NO")["train_700_s"])

    def test_a_run_with_no_log_lines_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            ablate.summarise([], "NaNs=NO")


class CommandTest(unittest.TestCase):
    def test_the_engine_runs_the_matched_workload_with_the_rows_flags_and_the_mac_kept_awake(self) -> None:
        cmd = ablate.engine_command("A1", 301, ["--clamp-rewards"], save=False)
        self.assertEqual(cmd[:3], ["caffeinate", "-ims", str(ablate.ENGINE)])
        self.assertEqual(cmd[3:3 + len(ablate.MATCHED)], list(ablate.MATCHED))
        self.assertEqual(cmd[3 + len(ablate.MATCHED):],
                         ["--clamp-rewards", "--seed", "301", "--no-tui", "--log", "bench/v2/runs/A1/s301/train.jsonl"])

    def test_saving_adds_the_final_checkpoint_beside_the_log(self) -> None:
        cmd = ablate.engine_command("A1", 301, [], save=True)
        self.assertEqual(cmd[-2:], ["--save", "bench/v2/runs/A1/s301/ck"])


class AsleepTest(unittest.TestCase):
    """A Mac that sleeps mid-run adds the sleep to the engine's wall time, so the run's speed is not a speed."""

    def test_time_the_wall_clock_ran_and_the_awake_clock_did_not_is_sleep(self) -> None:
        self.assertEqual(ablate.asleep_seconds(wall_s=792.4, awake_s=26.2), 766.2)

    def test_clock_jitter_under_a_second_is_not_sleep(self) -> None:
        self.assertEqual(ablate.asleep_seconds(wall_s=10.31, awake_s=10.02), 0.0)
        self.assertEqual(ablate.asleep_seconds(wall_s=10.0, awake_s=10.2), 0.0)


class ProtocolTest(unittest.TestCase):
    def test_scoring_uses_the_benchmarks_final_protocol(self) -> None:
        protocol = ablate.final_protocol()

        self.assertEqual({"envs": 1024, "episodes_per_env": 1, "seed": 900002, "max_steps": 36000}, protocol)


class RecordTest(unittest.TestCase):
    def test_a_run_the_engine_stopped_early_is_kept_as_a_failed_run(self) -> None:
        lines = [line(1, 30.0), line(2, 19.1, extra=',"pg_loss":nan')]
        record = ablate.record_of(301, 12.5, False, 1, lines, "ERROR: NaN detected | NaNs=YES")
        self.assertEqual(record["exit_code"], 1)
        self.assertTrue(record["nonfinite"])
        self.assertEqual(record["steps"], 2 * 131072)
        self.assertEqual((record["seed"], record["swap_used_mb"], record["saved"]), (301, 12.5, False))

    def test_a_run_that_left_no_log_is_a_fault_of_the_harness(self) -> None:
        with self.assertRaises(RuntimeError):
            ablate.record_of(301, 0.0, False, 1, [], "")


def scored(row: str, speed: float, **changes: object) -> dict:
    runs = [{"seed": s, "nonfinite": False, "stalled": False, "exit_code": 0, "asleep_s": 0.0,
             "sps": speed * (1 + s % 7 / 1000), "checkpoint_sha256": f"{s:064x}", "eval_score": 700.0 + s}
            for s in range(301, 307)]
    return {"row": row, "flags": [], "runs": [*runs[:-1], {**runs[-1], **changes}]}


class AcceptanceTest(unittest.TestCase):
    BASE = scored("base", 5.0e6)

    def test_a_faster_row_with_the_same_checkpoints_and_scores_is_accepted(self) -> None:
        self.assertTrue(ablate.acceptance(self.BASE, scored("option", 6.0e6))[0])

    def test_speed_alone_is_never_accepted(self) -> None:
        for change, reason in ((dict(checkpoint_sha256="0" * 64), "checkpoints"), (dict(eval_score=1.0), "scores"),
                               (dict(checkpoint_sha256=None), "lacks"), (dict(eval_score=None), "lacks"),
                               (dict(nonfinite=True), "clean"), (dict(asleep_s=9.0), "clean"),
                               (dict(seed=399), "same seeds")):
            with self.subTest(change=change):
                ok, why = ablate.acceptance(self.BASE, scored("option", 9.0e9, **change))
                self.assertFalse(ok)
                self.assertIn(reason, why)

    def test_a_speedup_within_the_noise_is_refused(self) -> None:
        self.assertFalse(ablate.acceptance(self.BASE, self.BASE)[0])
        self.assertFalse(ablate.acceptance(self.BASE, scored("option", 6.0e6, sps=4.0e6))[0])  # one seed slower
        two = [{**row, "runs": row["runs"][:2]} for row in (self.BASE, scored("option", 6.0e6))]
        self.assertFalse(ablate.acceptance(*two)[0])  # both seeds faster, but 2 seeds cannot show it

    def test_a_learning_check_on_speed_is_refused(self) -> None:
        args = Namespace(base="A0-baseline", option="A1a-clamp", metric="sps", learning_check=True)
        self.assertEqual(ablate.cmd_compare(args), 2)


class SeedsTest(unittest.TestCase):
    def test_a_range_and_a_list_are_both_read(self) -> None:
        self.assertEqual(ablate.parse_seeds("301-305"), [301, 302, 303, 304, 305])
        self.assertEqual(ablate.parse_seeds("301,305,401-402"), [301, 305, 401, 402])

    def test_an_empty_or_backwards_range_is_refused(self) -> None:
        for text in ("", "305-301", "abc"):
            with self.assertRaises(ValueError):
                ablate.parse_seeds(text)


class StoreTest(unittest.TestCase):
    def test_a_rows_records_are_kept_by_seed_and_its_flags_must_not_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            ablate.store(results, "A1", ["--clamp-rewards"], {"seed": 302, "train_return": 5.0})
            ablate.store(results, "A1", ["--clamp-rewards"], {"seed": 301, "train_return": 7.0})
            saved = json.loads((results / "A1.json").read_text())
            self.assertEqual(saved["flags"], ["--clamp-rewards"])
            self.assertEqual([r["seed"] for r in saved["runs"]], [301, 302])
            with self.assertRaises(ValueError):
                ablate.store(results, "A1", ["--lr", "0.01"], {"seed": 303, "train_return": 1.0})

    def test_a_seed_already_recorded_is_refused_so_that_no_run_is_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ablate.store(Path(tmp), "A1", [], {"seed": 301, "train_return": 5.0})
            with self.assertRaises(ValueError):
                ablate.store(Path(tmp), "A1", [], {"seed": 301, "train_return": 9.0})


def gate_row(scores: list[float | None], **changes: object) -> dict:
    runs = [{"seed": 401 + i, "eval_score": s, "nonfinite": False, "stalled": False, "train_return": 700.0}
            for i, s in enumerate(scores)]
    return {"row": "W", "flags": [], "runs": [{**r, **changes} if i == 0 else r for i, r in enumerate(runs)]}


class GateTest(unittest.TestCase):
    def test_thirty_clean_runs_with_a_mean_of_700_pass(self) -> None:
        ok, why = ablate.gate_phase1(gate_row([700.0] * 30))
        self.assertTrue(ok, why)

    def test_a_mean_below_700_fails(self) -> None:
        ok, why = ablate.gate_phase1(gate_row([699.0] * 30))
        self.assertFalse(ok)
        self.assertIn("699", why)

    def test_fewer_than_thirty_gate_seeds_fail(self) -> None:
        self.assertFalse(ablate.gate_phase1(gate_row([800.0] * 29))[0])

    def test_a_non_finite_or_stalled_or_unscored_run_fails_whatever_the_mean(self) -> None:
        self.assertFalse(ablate.gate_phase1(gate_row([800.0] * 30, exit_code=1))[0])
        self.assertFalse(ablate.gate_phase1(gate_row([800.0] * 30, nonfinite=True))[0])
        self.assertFalse(ablate.gate_phase1(gate_row([800.0] * 30, stalled=True))[0])
        self.assertFalse(ablate.gate_phase1(gate_row([None] + [800.0] * 29))[0])

    def test_only_the_gate_seeds_count(self) -> None:
        row = gate_row([800.0] * 30)
        dev = {"seed": 301, "eval_score": 0.0, "nonfinite": True, "stalled": True, "train_return": 0.0}
        ok, why = ablate.gate_phase1({**row, "runs": [dev, *row["runs"]]})
        self.assertTrue(ok, why)


class TableTest(unittest.TestCase):
    def test_a_row_shows_its_mean_range_failures_and_scored_count(self) -> None:
        row = {"row": "A0", "flags": [], "runs": [
            {"seed": 301, "train_return": 6.0, "sps": 5.0e6, "nonfinite": False, "stalled": True, "commit": "abc1234",
             "swap_used_mb": 10.0},
            {"seed": 302, "train_return": 8.0, "sps": 6.0e6, "nonfinite": False, "stalled": True, "commit": "abc1234",
             "swap_used_mb": 30.0, "eval_score": 9.0}]}
        text = ablate.table_line(row)
        self.assertIn("| A0 |", text)
        self.assertIn("7.0 (6.0–8.0)", text)
        self.assertIn("9.0 (1 of 2)", text)
        self.assertIn("2 stalled", text)
        self.assertNotIn("stopped", text)
        stopped = {**row, "runs": [{**row["runs"][0], "exit_code": 1}, row["runs"][1]]}
        self.assertIn("1 stopped early", ablate.table_line(stopped))
        self.assertIn("abc1234", text)

    def test_a_run_the_mac_slept_through_is_left_out_of_the_speed_and_counted(self) -> None:
        run = {"seed": 301, "train_return": 700.0, "sps": 5.0e6, "nonfinite": False, "stalled": False,
               "commit": "abc1234", "swap_used_mb": 0.0, "asleep_s": 0.0}
        row = {"row": "V1", "flags": [], "runs": [run, {**run, "seed": 302, "sps": 0.07e6, "asleep_s": 766.2},
                                                  {**run, "seed": 303, "sps": 5.2e6}]}

        text = ablate.table_line(row)

        self.assertIn("| 5.10M (1 slept, left out) |", text)
        self.assertIn("700.0 (700.0–700.0)", text)  # the slept run's return still counts

    def test_a_row_whose_every_run_slept_has_no_speed(self) -> None:
        run = {"seed": 301, "train_return": 700.0, "sps": 0.07e6, "nonfinite": False, "stalled": False,
               "commit": "abc1234", "swap_used_mb": 0.0, "asleep_s": 766.2}

        self.assertIn("| n/a (1 slept, left out) |", ablate.table_line({"row": "V1", "flags": [], "runs": [run]}))

    def test_the_generated_region_is_replaced_and_the_rest_kept(self) -> None:
        doc = "intro\n<!-- table:begin -->\nold\n<!-- table:end -->\noutro\n"
        self.assertEqual(ablate.replace_table(doc, "new"), "intro\n<!-- table:begin -->\nnew\n<!-- table:end -->\noutro\n")
        with self.assertRaises(ValueError):
            ablate.replace_table("no markers", "new")


if __name__ == "__main__":
    unittest.main()
