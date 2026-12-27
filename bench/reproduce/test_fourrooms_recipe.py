"""Check budget selection without launching a trainer or consuming any seeds."""
import json
from pathlib import Path
from subprocess import CompletedProcess
import unittest
from unittest.mock import patch

import fourrooms
import run


def response(*rows):
    return CompletedProcess([], 0, "\n".join(map(json.dumps, rows)), "")


class FourRoomsRecipe(unittest.TestCase):
    def test_optional_recipe_matches_the_registered_command(self):
        plan = fourrooms.BENCH / "fewer_decisions/results/tail/final/plan.json"
        study = json.loads(plan.read_text())
        flags, marks = fourrooms.recipe("fourrooms-400k", study["first"], study["batch"])
        self.assertEqual(flags, study["commands"]["fixed"])
        self.assertEqual(marks, ["--eval-at", 400_000])
        self.assertEqual(flags[flags.index("--action-bias") + 1], "0,0,1.5,0,0,0,0")

    def test_stock_retains_its_original_schedule(self):
        flags, marks = fourrooms.recipe("fourrooms", 7, 2)
        self.assertNotIn("--action-bias", flags)
        self.assertEqual(flags[flags.index("--steps-per-learner") + 1], 1_000_000)
        self.assertEqual(marks, ["--eval-at", "24576,49152,100000,249504,500000,749856,1000000"])
        with self.assertRaises(ValueError):
            fourrooms.recipe("unknown", 7, 2)

    @patch("run.FOURROOMS_POLICIES", 1)
    @patch("run.subprocess.run")
    def test_initial_and_trained_commands_agree_and_wrong_budget_is_rejected(self, execute):
        before = response(dict(type="summary", success=0.06, faults=0))
        policy = dict(type="policy", seed=17, learner=0, steps=400_000, eval_success=0.99,
                      eval_episodes=100, eval_digest="digest", faults=0)
        total = dict(type="summary", training_decisions=400_000, success=0.99, train_s=1, sps=400_000, faults=0)
        execute.side_effect = [before, response(policy, total)]
        row = run.fourrooms_launch(17, Path("weights"), "fourrooms-400k")
        self.assertTrue(row["ok"])
        self.assertEqual(row["untrained"], 0.06)
        flags, marks = fourrooms.recipe("fourrooms-400k", 17, 1)
        prefix = ["./metalpuffer", *map(str, flags)]
        initial, trained = (call.args[0] for call in execute.call_args_list)
        self.assertEqual(initial, prefix + ["--mode", "eval", "--jsonl", "-"])
        self.assertEqual(trained, prefix + list(map(str, marks)) + ["--jsonl", "-", "--save-dir", "weights"])
        for bad in (response(dict(policy, steps=1_000_000), total),
                    response(policy, dict(total, training_decisions=1_000_000))):
            execute.side_effect = [before, bad]
            self.assertFalse(run.fourrooms_launch(17, None, "fourrooms-400k")["ok"])


if __name__ == "__main__":
    unittest.main()
