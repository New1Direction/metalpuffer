"""Test the independent reader against pinned historical data, never as a fresh gate."""

import copy
import subprocess
import unittest

from tools.metalswarm.archive import STUDY, from_git
from tools.metalswarm.common import REPO, Invalid, strict_loads
from tools.metalswarm.release_audit import numerical, path_check, protocol


class ReleaseReaders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if subprocess.run(
            ["git", "cat-file", "-e", STUDY + "^{commit}"], cwd=REPO, capture_output=True
        ).returncode:
            raise unittest.SkipTest("historical MetalPuffer research object is unavailable")
        cls.plan = protocol()
        cls.result = strict_loads(from_git("raw/release_parity/plugin.json"))

    def test_changed_path_or_observation(self):
        good = path_check("plugin", self.result, self.plan)
        self.assertEqual(good["cases"], 11)
        self.assertEqual(good["transitions"], 30035968)
        self.assertEqual(good["discrete_mismatches"], 0)
        self.assertGreater(good["observation_differences"], 0)
        self.assertEqual(good["observation_violations"], 0)
        self.assertEqual(good["max_observation_error"], self.plan["observation"])
        with self.assertRaisesRegex(Invalid, "different parity"):
            path_check("inline", self.result, self.plan)
        bad = copy.deepcopy(self.result)
        bad["runs"]["long"]["observations"]["max_abs"] += 1e-15
        with self.assertRaisesRegex(Invalid, "numerical parity"):
            path_check("plugin", bad, self.plan)
        bad = copy.deepcopy(self.result)
        bad["runs"]["free"]["native_episodes"] += 1
        with self.assertRaisesRegex(Invalid, "discrete gate"):
            path_check("plugin", bad, self.plan)
        bad["runs"].pop("free")
        with self.assertRaisesRegex(Invalid, "incomplete"):
            path_check("plugin", bad, self.plan)

    def test_sin_cos_and_activation(self):
        a = strict_loads(from_git("raw/engine/activation.json"))
        m = strict_loads(from_git("raw/engine/math.json"))
        plugin = self.plan["plugin"]
        self.assertEqual(numerical(a, m, plugin)["signed_arguments"], 234881024)
        for fault in (
            {"nan_masked": 1},
            {"max_abs_error": 0.0000010001},
            {"inner_changes": 1},
            {"half_finite": 63487},
        ):
            with self.assertRaisesRegex(Invalid, "activation mismatch"):
                numerical(a | fault, m, plugin)
        with self.assertRaisesRegex(Invalid, "signed math"):
            numerical(a, m | dict(checks=m["checks"][:1]), plugin)
        m["checks"][1]["sin_ulp_corrections"]["-1"] = 1
        with self.assertRaisesRegex(Invalid, "rounding"):
            numerical(a, m, plugin)
