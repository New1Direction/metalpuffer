"""Exercise both policy readers through the compiled five-game scorers."""
import csv
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest


SHAPES = {"pong": (8, 3), "space_invaders": (73, 4), "drone": (23, 4),
          "enduro": (68, 9), "asteroids": (134, 4)}
HIDDEN = 8


def zero_policies(game):
    """One MinGRU layer. Zero heads give action zero or four zero means."""
    obs, outputs = SHAPES[game]
    h = HIDDEN
    logstd = outputs if game == "drone" else 0
    header = [0] * 32  # MPW v5
    header[:8] = [0x3157504D, 5, obs, h, 1, 2 if logstd else 0, logstd or 1, outputs]
    header[15] = outputs
    mpw = (obs + 1) * h + (h + 1) * (3 * h + outputs + 1) + logstd
    # Stock has bias-free matrices and a point encoder for Asteroids.
    encoder = 16 * (9 + h) if game == "asteroids" else obs * h
    stock = encoder + h * (outputs + 1) + logstd + 3 * h * h
    return {"mpw": struct.pack("<32I", *header) + bytes(4 * mpw), "stock": bytes(4 * stock)}


@unittest.skipUnless(os.environ.get("FIVE_GAME_BUILD"), "set FIVE_GAME_BUILD to the scorer build directory")
class Scoring(unittest.TestCase):
    def score(self, game, kind, data):
        binary = Path(os.environ["FIVE_GAME_BUILD"]) / game / "score"
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "policy"
            model.write_bytes(data)
            return subprocess.run([binary, "10", "4", "250000", kind, model, str(HIDDEN), "1"],
                                  capture_output=True, text=True, timeout=30)

    def test_zero_policies_play_identical_episodes(self):
        for game in SHAPES:
            with self.subTest(game=game):
                outputs = {}
                for kind, data in zero_policies(game).items():
                    result = self.score(game, kind, data)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    outputs[kind] = result.stdout
                self.assertEqual(outputs["mpw"], outputs["stock"])
                header, *rows = csv.reader(outputs["mpw"].splitlines())
                self.assertEqual(header, ["seed", "task", "steps", "score"])
                self.assertEqual([int(row[0]) for row in rows], [10, 11, 12, 13])
                for _, task, steps, value in rows:
                    self.assertIn(int(task), (0, 1) if game == "drone" else (0,))
                    self.assertTrue(1 <= int(steps) <= 250000)
                    self.assertTrue(math.isfinite(float(value)))

    def test_missing_last_weight_fails_before_scoring(self):
        for game in SHAPES:
            for kind, data in zero_policies(game).items():
                with self.subTest(game=game, kind=kind):
                    result = self.score(game, kind, data[:-4])
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
