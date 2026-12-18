"""Tests for the job lists and commands the runners execute (runner/jobs.py).

Run from the repository root: python3 bench/cross-platform/tests/test_jobs.py
"""

from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner import jobs, search  # noqa: E402

TRACKS = jobs.load_tracks()
SPACE = search.load_space()
RUN = Path("/runs/x")
INI_DIR = Path(__file__).resolve().parents[1] / "reference" / "pufferlib" / "config"
TUNED = {"engine": "metalpuffer", "trial": 3, "args": ["--arch", "mlp", "--num-envs", "1024", "--bptt", "32"],
         "total_agents": 1024, "horizon": 32}


def value_after(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def overrides(cmd: list[str]) -> dict[str, str]:
    return dict(a[2:].split("=", 1) for a in cmd if a.startswith("--") and "=" in a)


class BudgetTest(unittest.TestCase):
    def test_the_budget_is_the_largest_whole_number_of_rollouts_within_55m_steps(self) -> None:
        self.assertEqual(jobs.budget_steps(TRACKS, 131072), 54_919_168)
        self.assertEqual(jobs.budget_steps(TRACKS, 65536), 54_984_704)  # 839 rollouts
        self.assertEqual(jobs.budget_steps(TRACKS, 16384 * 512), 50_331_648)

    def test_a_rollout_larger_than_the_budget_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            jobs.budget_steps(TRACKS, 60_000_000)

    def test_checkpoints_come_every_whole_number_of_rollouts_covering_about_1m_steps(self) -> None:
        self.assertEqual(jobs.checkpoint_every(TRACKS, 65536), 16)
        self.assertEqual(jobs.checkpoint_every(TRACKS, 131072), 8)
        self.assertEqual(jobs.checkpoint_every(TRACKS, 16384 * 512), 1)
        self.assertEqual(jobs.checkpoint_every(TRACKS, 3 * 65536), 6)


class JobListTest(unittest.TestCase):
    def test_tuning_has_one_trial_per_development_seed(self) -> None:
        for engine in search.ENGINES:
            trials = jobs.tuning_jobs(TRACKS, SPACE, engine)
            self.assertEqual(sorted(j.seed for j in trials), list(range(1, 25)))
            self.assertTrue(all(j.kind == "trial" and j.checkpoints for j in trials))
            self.assertTrue(all(j.wall_limit_s == SPACE["trial_wall_limit_s"] for j in trials))

    def test_a_trials_batch_comes_from_its_sampled_agents_and_horizon(self) -> None:
        for job in jobs.tuning_jobs(TRACKS, SPACE, "metalpuffer"):
            params = search.sample_trial(SPACE, "metalpuffer", job.seed)
            self.assertEqual(job.batch, params["total_agents"] * params["horizon"])

    def test_confirmatory_runs_use_each_confirmatory_seed_once_per_arm(self) -> None:
        confirmatory = jobs.confirmatory_jobs(TRACKS, "metalpuffer", TUNED)
        counts = Counter(j.kind for j in confirmatory)
        self.assertEqual(counts, {"track_a": 30, "defaults": 30, "tuned": 30, "sustained": 10})
        for kind in ("track_a", "defaults", "tuned"):
            self.assertEqual(sorted(j.seed for j in confirmatory if j.kind == kind), list(range(101, 131)))
        self.assertEqual(len({j.job_id for j in confirmatory}), len(confirmatory))

    def test_sustained_runs_come_last_back_to_back_in_seed_order(self) -> None:
        confirmatory = jobs.confirmatory_jobs(TRACKS, "pufferlib", None, include_tuned=False)
        tail = confirmatory[-10:]
        self.assertTrue(all(j.kind == "sustained" for j in tail))
        self.assertEqual([j.seed for j in tail], list(range(201, 211)))

    def test_the_order_is_shuffled_reproducibly_and_mixes_the_arms(self) -> None:
        first = jobs.confirmatory_jobs(TRACKS, "metalpuffer", TUNED)
        self.assertEqual(first, jobs.confirmatory_jobs(TRACKS, "metalpuffer", TUNED))
        kinds = [j.kind for j in first[:90]]
        self.assertNotEqual(kinds, sorted(kinds))
        self.assertGreater(len({tuple(kinds[i:i + 10]) for i in range(0, 90, 10)}), 1)
        other = dict(TRACKS, order_seed=TRACKS["order_seed"] + 1)
        self.assertNotEqual(first, jobs.confirmatory_jobs(other, "metalpuffer", TUNED))

    def test_the_tuned_arm_needs_a_tuned_configuration(self) -> None:
        with self.assertRaises(ValueError):
            jobs.confirmatory_jobs(TRACKS, "metalpuffer", None)
        with self.assertRaises(ValueError):
            jobs.confirmatory_jobs(TRACKS, "pufferlib", TUNED)


class MetalPufferCommandTest(unittest.TestCase):
    def job(self, kind: str) -> jobs.Job:
        return next(j for j in jobs.confirmatory_jobs(TRACKS, "metalpuffer", TUNED) if j.kind == kind)

    def test_defaults_train_the_full_budget_with_checkpoints_every_16_iterations(self) -> None:
        job = self.job("defaults")
        cmd = jobs.command(TRACKS, job, "./metalpuffer", RUN)
        self.assertEqual(cmd[:3], ["./metalpuffer", "--env-metal", "examples/puffer_breakout.metal"])
        self.assertEqual(value_after(cmd, "--total-steps"), "54984704")
        self.assertEqual(value_after(cmd, "--save-every"), "16")
        self.assertEqual(value_after(cmd, "--save"), str(RUN / "ck"))
        self.assertEqual(value_after(cmd, "--seed"), str(job.seed))
        self.assertNotIn("--hidden", cmd)

    def test_track_a_uses_the_matched_workload_and_saves_nothing(self) -> None:
        cmd = jobs.command(TRACKS, self.job("track_a"), "./metalpuffer", RUN)
        self.assertEqual(value_after(cmd, "--bptt"), "32")
        self.assertEqual(value_after(cmd, "--total-steps"), "54919168")
        self.assertNotIn("--save", cmd)

    def test_the_tuned_arm_uses_the_selected_configuration(self) -> None:
        cmd = jobs.command(TRACKS, self.job("tuned"), "./metalpuffer", RUN)
        self.assertEqual(value_after(cmd, "--arch"), "mlp")
        self.assertEqual(value_after(cmd, "--total-steps"), str(jobs.budget_steps(TRACKS, 1024 * 32)))
        self.assertEqual(value_after(cmd, "--save-every"), "32")

    def test_no_flag_appears_twice(self) -> None:
        for job in jobs.tuning_jobs(TRACKS, SPACE, "metalpuffer"):
            flags = [a for a in jobs.command(TRACKS, job, "./metalpuffer", RUN) if a.startswith("--")]
            self.assertEqual(len(flags), len(set(flags)), job.job_id)


class PufferLibCommandTest(unittest.TestCase):
    def test_track_a_runs_synchronously_with_one_pass_and_the_full_budget(self) -> None:
        job = next(j for j in jobs.confirmatory_jobs(TRACKS, "pufferlib", None, include_tuned=False)
                   if j.kind == "track_a")
        cmd = jobs.command(TRACKS, job, "./puffer", RUN)
        self.assertEqual(cmd[:3], ["./puffer", "train", "--headless"])
        args = overrides(cmd)
        self.assertEqual(args["base.async"], "0")
        self.assertEqual(args["train.replay_ratio"], "1")
        self.assertEqual(args["train.total_timesteps"], "55000000")
        self.assertEqual(args["base.seed"], str(job.seed))
        self.assertEqual(args["base.checkpoint_dir"], str(RUN / "checkpoints"))
        self.assertEqual(args["base.log_dir"], str(RUN / "logs"))

    def test_trials_checkpoint_about_every_1m_steps(self) -> None:
        for job in jobs.tuning_jobs(TRACKS, SPACE, "pufferlib"):
            args = overrides(jobs.command(TRACKS, job, "./puffer", RUN))
            self.assertEqual(int(args["base.checkpoint_interval"]), jobs.checkpoint_every(TRACKS, job.batch))

    def test_every_override_names_a_key_pufferlib_declares(self) -> None:
        all_jobs = jobs.tuning_jobs(TRACKS, SPACE, "pufferlib") + jobs.confirmatory_jobs(
            TRACKS, "pufferlib", None, include_tuned=False)
        for job in all_jobs:
            jobs.check_pufferlib_overrides(jobs.command(TRACKS, job, "./puffer", RUN), INI_DIR)

    def test_a_misspelled_override_is_caught(self) -> None:
        with self.assertRaises(ValueError):
            jobs.check_pufferlib_overrides(["./puffer", "train", "--train.horizn=64"], INI_DIR)


class SizesTest(unittest.TestCase):
    """Amendment 4's exploratory block: Track A at four hidden sizes, three seeds each, nothing else changed."""

    def test_each_size_runs_three_seeds_of_track_a(self) -> None:
        for engine in ("metalpuffer", "pufferlib"):
            with self.subTest(engine=engine):
                block = jobs.sizes_jobs(TRACKS, engine)
                self.assertEqual(Counter(jobs.hidden_size(j.config_args) for j in block),
                                 {32: 3, 64: 3, 128: 3, 256: 3})
                self.assertEqual({j.seed for j in block}, {301, 302, 303})
                self.assertEqual(len({j.job_id for j in block}), 12)
                entry = TRACKS[engine]["track_a"]
                for j in block:
                    self.assertEqual((j.kind, j.checkpoints, j.batch), ("size", False,
                                                                        entry["total_agents"] * entry["horizon"]))

    def test_metal_sizes_change_only_the_hidden_size(self) -> None:
        track_a = list(TRACKS["metalpuffer"]["track_a"]["args"])
        at = track_a.index("--hidden") + 1
        for job in jobs.sizes_jobs(TRACKS, "metalpuffer"):
            cmd = jobs.command(TRACKS, job, "./metalpuffer", RUN)
            self.assertEqual(value_after(cmd, "--hidden"), str(jobs.hidden_size(job.config_args)))
            self.assertEqual(list(job.config_args[:at]) + list(job.config_args[at + 1:]), track_a[:at] + track_a[at + 1:])
            flags = [a for a in cmd if a.startswith("--")]
            self.assertEqual(len(flags), len(set(flags)))
            self.assertNotIn("--save", cmd)

    def test_pufferlib_sizes_set_its_own_hidden_size_key(self) -> None:
        for job in jobs.sizes_jobs(TRACKS, "pufferlib"):
            cmd = jobs.command(TRACKS, job, "./puffer", RUN)
            args = overrides(cmd)
            self.assertEqual(args["policy.hidden_size"], str(jobs.hidden_size(job.config_args)))
            self.assertEqual((args["base.async"], args["train.replay_ratio"]), ("0", "1"))
            self.assertEqual(int(args["base.checkpoint_interval"]), jobs.NO_PERIODIC_CHECKPOINTS)
            jobs.check_pufferlib_overrides(cmd, INI_DIR)

    def test_the_sizes_are_shuffled_reproducibly(self) -> None:
        first = [j.job_id for j in jobs.sizes_jobs(TRACKS, "metalpuffer")]
        self.assertEqual(first, [j.job_id for j in jobs.sizes_jobs(TRACKS, "metalpuffer")])
        self.assertNotEqual(first, sorted(first))

    def test_the_hidden_size_settings_are_the_ones_tuning_uses(self) -> None:
        mapping = SPACE["shared"]["hidden_size"]
        self.assertEqual((mapping["metalpuffer"], mapping["pufferlib"]),
                         (jobs.METAL_HIDDEN_FLAG, jobs.PUFFERLIB_HIDDEN_KEY))

    def test_hidden_size_is_read_from_either_engines_arguments(self) -> None:
        self.assertEqual(jobs.hidden_size(["--arch", "mingru", "--hidden", "64"]), 64)
        self.assertEqual(jobs.hidden_size(["--base.async=0", "--policy.hidden_size=128"]), 128)
        self.assertIsNone(jobs.hidden_size(["--arch", "mlp"]))


if __name__ == "__main__":
    unittest.main()
