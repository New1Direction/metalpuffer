"""Synthetic PufferLib checkpoints only. Point PUFFERLIB at the pinned checkout."""
from array import array
from ctypes import CDLL, POINTER, c_char_p, c_float, c_int, c_void_p
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


class StockPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get("PUFFERLIB"):
            raise unittest.SkipTest("set PUFFERLIB to test the pinned CPU network")
        source = Path(os.environ["PUFFERLIB"])
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.model = Path(temp.name) / "synthetic.bin"
        library = Path(temp.name) / "stock.so"
        subprocess.run([*shlex.split(os.environ.get("CC", "cc")), "-std=c11", "-shared", "-fPIC",
                        "-I", source / "src", "-I", source / "ocean/asteroids",
                        Path(__file__).with_name("stock.c"), "-lm", "-o", library], check=True)
        cls.lib = CDLL(str(library))
        cls.lib.stock_load.argtypes = [c_char_p] + [c_int] * 6
        cls.lib.stock_load.restype = c_void_p
        cls.lib.stock_step.argtypes = [c_void_p, POINTER(c_float), POINTER(c_float)]
        cls.lib.stock_step.restype = c_int
        for function in (cls.lib.stock_reset, cls.lib.stock_free):
            function.argtypes = [c_void_p]
            function.restype = None

    def load(self, weights, *shape):
        self.model.write_bytes(weights.tobytes())
        policy = self.lib.stock_load(bytes(self.model), *shape)
        self.assertTrue(policy)
        self.addCleanup(self.lib.stock_free, policy)
        return policy

    def step(self, policy, obs, count=1):
        out = (c_float * count)()
        self.assertEqual(self.lib.stock_step(policy, (c_float * len(obs))(*obs), out), 1)
        return list(out)

    def test_discrete_argmax_excludes_the_value_head(self):
        h, layers = 128, 4
        for obs, actions in [(8, 3), (73, 4), (68, 9)]:
            with self.subTest(obs=obs):
                weights = array("f", [0]) * ((obs + actions + 1) * h + layers * 3 * h * h)
                # Zero projections still yield positive hidden states.
                weights[(obs + actions - 1) * h] = 1
                weights[(obs + actions) * h] = 2
                policy = self.load(weights, obs, actions, 0, 0, h, layers)
                self.assertEqual(self.step(policy, [0] * obs), [actions - 1])

    def test_drone_means_use_aligned_recurrent_weights_and_reset(self):
        h = 8
        decoder = 23 * h
        logstd = decoder + 5 * h
        weights = array("f", [0]) * (logstd + 4 + 3 * h * h)
        weights[0] = 1
        for row, scale in enumerate([1, -1, 2, 0.5]):
            weights[decoder + row * h] = scale
        weights[logstd + 8] = 1
        policy = self.load(weights, 23, 4, 1, 0, h, 1)
        obs = [2] + [0] * 22
        # Gate and highway are both 0.5. The candidate is 2.5, giving
        # first state 1.25 and first hidden output (2 + 1.25) / 2.
        first = self.step(policy, obs, 4)
        self.assertEqual(first, [1.625, -1.625, 3.25, 0.8125])
        self.assertEqual(self.step(policy, obs, 4)[0], 1.9375)
        self.lib.stock_reset(policy)
        self.assertEqual(self.step(policy, obs, 4), first)

    def test_asteroids_max_pools_all_points(self):
        h = 8
        decoder = 16 * 9 + h * 16
        weights = array("f", [0]) * (decoder + 5 * h + 3 * h * h)
        weights[4] = 1  # first point feature after the four ship features
        weights[16 * 9] = 1
        weights[decoder + h + 1] = 2
        weights[decoder + 2 * h] = 1
        policy = self.load(weights, 134, 4, 0, 1, h, 1)
        obs = [0] * 134
        self.assertEqual(self.step(policy, obs), [1])
        for point in (0, 25):
            self.lib.stock_reset(policy)
            obs[4 + 5 * point] = 4
            self.assertEqual(self.step(policy, obs), [2])
            obs[4 + 5 * point] = 0

    def test_invalid_weights_and_observations(self):
        shape = (8, 3, 0, 0, 8, 1)
        weights = array("f", [0]) * (8 * 8 + 4 * 8 + 3 * 8 * 8)
        policy = self.load(weights, *shape)
        self.assertEqual(self.lib.stock_step(policy, (c_float * 8)(float("inf")), (c_float * 1)()), 0)
        raw = weights.tobytes()
        weights[-1] = float("nan")
        for invalid in (raw[:-4], raw + b"x", weights.tobytes()):
            self.model.write_bytes(invalid)
            self.assertFalse(self.lib.stock_load(bytes(self.model), *shape))


if __name__ == "__main__":
    unittest.main()
