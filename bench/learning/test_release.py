"""Exercise the source-only reproduction and checks without running Metal."""

import csv
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from check_results import HERE, validate
from run_one import ROLLOUTS, command, run


class PublicResults(unittest.TestCase):
    def setUp(self):
        with (
            (HERE / "heldout.csv").open() as src,
            (HERE / "first_launch/observations.csv").open() as builds,
        ):
            self.rows, self.fresh = list(csv.DictReader(src)), list(csv.DictReader(builds))

    def check_tables(self):
        with redirect_stdout(io.StringIO()):
            validate(self.rows, self.fresh)

    def test_recorded_coverage(self):
        self.check_tables()

    def test_drop_pair(self):
        self.rows.pop(0)
        with self.assertRaisesRegex(ValueError, "number of launches"):
            self.check_tables()

    def test_misaligned_build_repetition(self):
        self.fresh[1]["score"] = "0"
        with self.assertRaisesRegex(ValueError, "mismatched build"):
            self.check_tables()

    def test_masked_failure(self):
        self.rows[-1]["nonfinite"] = "1"
        with self.assertRaisesRegex(ValueError, "invalid launch"):
            self.check_tables()

    def test_preset_training_only_from_scratch(self):
        for name, duration in ROLLOUTS.items():
            args, env, steps = command(name, 7, Path("out"))
            self.assertEqual(steps, duration * 512 * 32)
            self.assertEqual(args[args.index("--seed") + 1], "7")
            self.assertTrue(
                args[args.index("--env-metal") + 1].endswith("/examples/puffer_breakout.metal")
            )
            self.assertTrue({"--bc", "--load", "--kl-ref", "--save-best"}.isdisjoint(args))
            self.assertEqual(
                env, {} if name == "hybrid" else {"MP_CPU_SHARE": "0", "MP_ROLLOUT_PATH": "mega"}
            )

    def test_existing_output_is_never_replaced(self):
        with TemporaryDirectory() as folder, self.assertRaises(FileExistsError):
            run(7, Path(folder))


if __name__ == "__main__":
    unittest.main()
