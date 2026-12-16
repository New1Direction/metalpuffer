#!/usr/bin/env python3
"""Tests for the pipelined GPU self-play loop (config B's shape at a short step count).

Run from the repo root after `make`:  python3 -m unittest bench/test_selfplay_pipeline.py -v
Each test runs a short self-play training (about 1 s) on the GPU.
"""
import re
import statistics
import unittest

from bench.test_instrumentation import final_line, run

ITERS = 80
SELF_PLAY_B = ["--env-metal", "examples/gpu_duel_arena.metal", "--self-play", "--arch", "mlp", "--layers", "1",
               "--hidden", "64", "--num-envs", "8192", "--bptt", "16", "--epochs", "1", "--minibatches", "2",
               "--total-steps", str(ITERS * 8192 * 16), "--no-tui"]
WARMUP_ITERS = 8
MAX_MEDIAN_SYNC_MS = 0.1


class SelfPlayPipelineTests(unittest.TestCase):
    def test_self_play_hides_cpu_sync_behind_gpu_work(self) -> None:
        _, recs = run(SELF_PLAY_B)
        sync = [r["sync_ms"] for r in recs if r["iter"] > WARMUP_ITERS]
        self.assertGreater(len(sync), ITERS // 2)
        self.assertLess(statistics.median(sync), MAX_MEDIAN_SYNC_MS,
                        "the CPU should prepare the next iteration while the GPU runs this one")

    def test_self_play_league_still_rates_and_grows(self) -> None:
        out, recs = run(SELF_PLAY_B)
        line = final_line(out)
        m = re.search(r"Elo=(\d+) \(pool=(\d+)\)", line)
        if m is None:
            self.fail(f"no Elo/pool in: {line}")
        self.assertGreater(int(m.group(2)), 1, "snapshots should join the pool")
        self.assertNotEqual(int(m.group(1)), 1000, "batch results should move the learner's Elo")
        self.assertTrue(all("elo" in r and "win_rate" in r for r in recs))
        wins = [r["win_rate"] for r in recs if r["iter"] > WARMUP_ITERS]
        self.assertTrue(all(0.0 <= w <= 1.0 for w in wins))


if __name__ == "__main__":
    unittest.main()
