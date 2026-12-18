"""The Admiral reference run (build/admiral_ref_run): deterministic, complete, and what it shows about the curriculum.

admiral_ref_run drives PufferLib's admiral.cu (compiled verbatim under the host CUDA emulation) with one action
policy and reports whether upstream's device-wide curriculum changed during the run. These tests pin down, at a
small size, the facts a comparison with a fixed-level port relies on:
  - runs are deterministic, and every agent step and finished episode is accounted for;
  - under random and sticky play the curriculum never moves, so a port that holds the level fixed can be compared
    with upstream like for like;
  - under purposeful play upstream masters level 1 within a few steps and re-levels envs, so it cannot.

Run from anywhere: python3 bench/cross-platform/tests/test_admiral_ref_run.py (after make -C bench/cross-platform admiral)
"""
from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

XP = Path(__file__).resolve().parents[1]
REPO = XP.parents[1]
BINARY = XP / "build" / "admiral_ref_run"
AGENTS = 512
STEPS = 64


def run(policy: str, agents: int = AGENTS, steps: int = STEPS, seed: int = 1) -> dict:
    done = subprocess.run(
        [str(BINARY), "--policy", policy, "--agents", str(agents), "--steps", str(steps), "--seed", str(seed)],
        cwd=REPO, capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


class AdmiralReferenceRun(unittest.TestCase):
    def test_runs_are_deterministic(self) -> None:
        for policy in ("random", "purposeful"):
            with self.subTest(policy=policy):
                self.assertEqual(run(policy), run(policy))

    def test_every_episode_is_counted_once(self) -> None:
        for policy in ("random", "sticky", "purposeful"):
            with self.subTest(policy=policy):
                doc = run(policy)
                self.assertEqual(doc["agent_transitions"], AGENTS * STEPS)
                self.assertEqual(doc["games"], AGENTS // 2)
                self.assertEqual(sum(t["episodes"] for t in doc["by_level"].values()), doc["episodes"])
                self.assertEqual(doc["team0_wins"] + doc["team1_wins"] + doc["draws"], doc["episodes"])
                # The curriculum kernel counts every finished game, in every env.
                self.assertEqual(doc["curriculum"]["total_games_end"], doc["episodes"])

    def test_random_and_sticky_play_leave_the_curriculum_fixed(self) -> None:
        for policy in ("random", "sticky"):
            with self.subTest(policy=policy):
                curriculum = run(policy)["curriculum"]
                self.assertFalse(curriculum["changed"])
                self.assertEqual(curriculum["mastered_level_end"], 0)
                self.assertEqual(curriculum["envs_level_changed"], 0)

    def test_purposeful_play_advances_the_curriculum(self) -> None:
        curriculum = run("purposeful")["curriculum"]
        self.assertTrue(curriculum["changed"])
        self.assertGreaterEqual(curriculum["mastered_level_end"], 1)
        self.assertGreater(curriculum["envs_level_changed"], 0)


if __name__ == "__main__":
    unittest.main()
