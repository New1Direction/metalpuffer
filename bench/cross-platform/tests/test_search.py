"""Tests for the Track B random-search sampler (runner/search.py).

Run from the repository root: python3 bench/cross-platform/tests/test_search.py
"""

from __future__ import annotations

import copy
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner import search  # noqa: E402

SPACE = search.load_space()
MANY_TRIALS = 2000


class UnitDrawTest(unittest.TestCase):
    def test_a_draw_is_a_pure_function_of_seed_trial_and_name(self) -> None:
        self.assertEqual(search.unit_draw(1, 2, "gamma"), search.unit_draw(1, 2, "gamma"))
        self.assertNotEqual(search.unit_draw(1, 2, "gamma"), search.unit_draw(1, 3, "gamma"))
        self.assertNotEqual(search.unit_draw(1, 2, "gamma"), search.unit_draw(1, 2, "gae_lambda"))
        self.assertNotEqual(search.unit_draw(1, 2, "gamma"), search.unit_draw(2, 2, "gamma"))

    def test_draws_lie_in_the_unit_interval_and_spread_across_it(self) -> None:
        draws = [search.unit_draw(7, t, "x") for t in range(MANY_TRIALS)]
        self.assertTrue(all(0.0 <= u < 1.0 for u in draws))
        tenths = {math.floor(u * 10) for u in draws}
        self.assertEqual(tenths, set(range(10)))


class TransformTest(unittest.TestCase):
    def test_pow2_gives_every_power_in_range_with_equal_share(self) -> None:
        spec = {"dist": "pow2", "min": 32, "max": 1024}
        self.assertEqual(search.transform(spec, 0.0), 32)
        self.assertEqual(search.transform(spec, 0.999999), 1024)
        values = [search.transform(spec, (k + 0.5) / 600) for k in range(600)]
        self.assertEqual(sorted(set(values)), [32, 64, 128, 256, 512, 1024])
        self.assertTrue(all(values.count(v) == 100 for v in set(values)))

    def test_int_uniform_includes_both_ends(self) -> None:
        spec = {"dist": "int_uniform", "min": 1, "max": 8}
        self.assertEqual(search.transform(spec, 0.0), 1)
        self.assertEqual(search.transform(spec, 0.999999), 8)

    def test_log_uniform_puts_the_midpoint_at_the_geometric_mean(self) -> None:
        spec = {"dist": "log_uniform", "min": 1e-4, "max": 1.0}
        self.assertAlmostEqual(search.transform(spec, 0.5), 1e-2, places=8)
        self.assertAlmostEqual(search.transform(spec, 0.0), 1e-4, places=12)

    def test_logit_uniform_stays_inside_its_range_and_is_monotone(self) -> None:
        spec = {"dist": "logit_uniform", "min": 0.8, "max": 0.9999}
        values = [search.transform(spec, k / 100) for k in range(100)]
        self.assertTrue(all(0.8 <= v <= 0.9999 for v in values))
        self.assertEqual(values, sorted(values))
        self.assertAlmostEqual(values[0], 0.8, places=9)

    def test_uniform_and_choice(self) -> None:
        self.assertAlmostEqual(search.transform({"dist": "uniform", "min": 0.1, "max": 0.9}, 0.5), 0.5)
        spec = {"dist": "choice", "options": ["mingru", "mlp"]}
        self.assertEqual(search.transform(spec, 0.2), "mingru")
        self.assertEqual(search.transform(spec, 0.7), "mlp")

    def test_an_unknown_distribution_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            search.transform({"dist": "normal", "min": 0, "max": 1}, 0.5)


class TrialTest(unittest.TestCase):
    def test_a_trial_is_reproducible(self) -> None:
        for engine in search.ENGINES:
            self.assertEqual(search.sample_trial(SPACE, engine, 5), search.sample_trial(SPACE, engine, 5))

    def test_both_engines_test_the_same_point_wherever_their_spaces_overlap(self) -> None:
        for trial in range(1, SPACE["trials"] + 1):
            mp = search.sample_trial(SPACE, "metalpuffer", trial)
            pl = search.sample_trial(SPACE, "pufferlib", trial)
            for name in SPACE["shared"]:
                self.assertEqual(mp[name], pl[name], f"trial {trial} {name}")

    def test_the_learning_rate_sits_at_the_same_quantile_of_each_engines_range(self) -> None:
        for trial in range(1, SPACE["trials"] + 1):
            quantiles = []
            for engine in search.ENGINES:
                spec = SPACE["per_engine"]["learning_rate"][engine]
                lr = search.sample_trial(SPACE, engine, trial)["learning_rate"]
                quantiles.append(math.log(lr / spec["min"]) / math.log(spec["max"] / spec["min"]))
            self.assertAlmostEqual(quantiles[0], quantiles[1], places=4)

    def test_each_engine_gets_only_its_own_parameters(self) -> None:
        mp = search.sample_trial(SPACE, "metalpuffer", 1)
        pl = search.sample_trial(SPACE, "pufferlib", 1)
        self.assertIn("arch", mp)
        self.assertIn("epochs", mp)
        self.assertNotIn("momentum", mp)
        self.assertIn("momentum", pl)
        self.assertIn("replay_ratio", pl)
        self.assertNotIn("arch", pl)

    def test_changing_one_parameter_leaves_every_other_draw_unchanged(self) -> None:
        altered = copy.deepcopy(SPACE)
        altered["shared"]["gamma"]["min"] = 0.9
        for trial in (1, 2, 3):
            before = search.sample_trial(SPACE, "pufferlib", trial)
            after = search.sample_trial(altered, "pufferlib", trial)
            for name in before:
                if name != "gamma":
                    self.assertEqual(before[name], after[name])

    def test_the_minibatch_never_exceeds_one_rollout(self) -> None:
        capped = 0
        for trial in range(1, MANY_TRIALS + 1):
            params = search.sample_trial(SPACE, "pufferlib", trial)
            batch = params["total_agents"] * params["horizon"]
            self.assertLessEqual(params["minibatch_size"], batch)
            self.assertEqual(batch % params["minibatch_size"], 0)
            capped += search.raw_minibatch(SPACE, trial) > batch
        self.assertGreater(capped, 0, "the cap must be exercised")


class ArgumentTest(unittest.TestCase):
    def test_metalpuffer_minibatches_split_one_rollout_into_minibatch_sized_pieces(self) -> None:
        for trial in range(1, 200):
            params = search.sample_trial(SPACE, "metalpuffer", trial)
            args = search.engine_args(SPACE, "metalpuffer", params)
            count = int(args[args.index("--minibatches") + 1])
            self.assertGreaterEqual(count, 1)
            self.assertEqual(params["total_agents"] % count, 0)
            self.assertEqual(params["total_agents"] * params["horizon"] // count, params["minibatch_size"])

    def test_metalpuffer_arguments_name_every_sampled_flag_once(self) -> None:
        params = search.sample_trial(SPACE, "metalpuffer", 3)
        args = search.engine_args(SPACE, "metalpuffer", params)
        flags = [a for a in args if a.startswith("--")]
        self.assertEqual(len(flags), len(set(flags)))
        for flag in ("--hidden", "--layers", "--num-envs", "--bptt", "--minibatches", "--lr", "--epochs", "--arch",
                     "--gamma", "--gae-lambda", "--clip-coef", "--vf-coef", "--ent-coef", "--max-grad-norm"):
            self.assertIn(flag, flags)

    def test_pufferlib_arguments_use_its_section_key_syntax(self) -> None:
        params = search.sample_trial(SPACE, "pufferlib", 3)
        args = search.engine_args(SPACE, "pufferlib", params)
        self.assertTrue(all(a.startswith("--") and "=" in a for a in args))
        keys = [a[2:].split("=", 1)[0] for a in args]
        for key in ("policy.hidden_size", "vec.total_agents", "train.horizon", "train.minibatch_size",
                    "train.learning_rate", "train.replay_ratio", "train.momentum", "train.vf_clip_coef"):
            self.assertIn(key, keys)
        value = dict(a[2:].split("=", 1) for a in args)["train.minibatch_size"]
        self.assertEqual(int(value), params["minibatch_size"])

    def test_floats_are_written_so_they_read_back_within_a_millionth(self) -> None:
        params = search.sample_trial(SPACE, "pufferlib", 9)
        args = dict(a[2:].split("=", 1) for a in search.engine_args(SPACE, "pufferlib", params))
        self.assertAlmostEqual(float(args["train.gamma"]), params["gamma"], delta=1e-6 * params["gamma"])

    def test_an_unknown_engine_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            search.sample_trial(SPACE, "jax", 1)


if __name__ == "__main__":
    unittest.main()
