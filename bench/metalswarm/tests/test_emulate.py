"""python3 -m unittest discover -s bench/metalswarm/tests -p test_emulate.py

The emulator must agree that the unchanged kernel equals itself in any order of threads, and must notice
bugs planted in it. Takes about a minute and needs clang.
"""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "emulate"))
import emulate  # noqa: E402

CASE = [(72, 4, 1, "00100", 5)]
# In the kernel as this checkout has it: what to break, and how.
BUGS = {
    "no barrier between staging and the matrix product": ("k0 + c4, B, mp.obs_dim, mp.lrn_use_rms);\n        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);", "k0 + c4, B, mp.obs_dim, mp.lrn_use_rms);\n        }"),
    "no barrier between the environment and the next step": ("m0 + lid\n                );\n            }\n        }\n\n        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);", "m0 + lid\n                );\n            }\n        }\n"),
    "half of the environments not stepped": ("if (lid < 64u && (m0 + lid) < B) {\n            if (mp.zc_next", "if (lid < 32u && (m0 + lid) < B) {\n            if (mp.zc_next"),
    "wrong stride of the encoder's weights": ("k0 + kk, MP_JIT_K_STRIDE, ulong2(0), true)", "k0 + kk, MP_JIT_K_OBS, ulong2(0), true)"),
    "one rounding in another order": ("        my_val += simd_shuffle_xor(my_val, 1u);\n        my_val += simd_shuffle_xor(my_val, 2u);\n        my_val += bc;\n#endif\n        float lg", "        my_val += bc;\n        my_val += simd_shuffle_xor(my_val, 1u) - bc;\n        my_val += simd_shuffle_xor(my_val, 2u);\n#endif\n        float lg"),
}


@unittest.skipUnless(shutil.which("clang++") and sys.platform == "linux", "needs clang on Linux")
class EmulateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.work = Path(cls.temp.name)
        cls.text = emulate.generator(emulate.ROOT, 1, 64, cls.work)

    def run_against(self, text, name):
        work = self.work / name.replace(" ", "-").replace("'", "")
        work.mkdir()
        return emulate.compare(self.text, text, CASE, (64, 64), work)[0]

    def test_the_kernel_equals_itself(self):
        said, same = self.run_against(self.text, "same")
        self.assertTrue(same, said)
        self.assertIn("identical", said)

    def test_planted_bugs_are_found(self):
        for name, (old, new) in BUGS.items():
            with self.subTest(name):
                self.assertGreaterEqual(self.text.count(old), 1)
                said, same = self.run_against(self.text.replace(old, new, 1), name)
                self.assertFalse(same, said)
                self.assertRegex(said, "differs first|games differ|not a valid|stopped by")

    def test_the_shipped_patch_is_exact_and_its_own_path_is_watched(self):
        tree = self.work / "patched"
        for name in ("src/jit_megakernel.hpp", "src/metal_ctx.hpp", "src/ppo.mm", "src/tests_fused.mm", "shaders/common.h", "examples/puffer_breakout.metal"):
            (tree / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(emulate.ROOT / name, tree / name)
        subprocess.run(["git", "apply", str(HERE.parent / "patches/simd-local-rollout-groups.patch")], cwd=tree, check=True)
        text = emulate.generator(tree, 1, 8, self.work)
        for name, old, new in (("exact", "", ""), ("no local barrier", "#define MP_JIT_BARRIER     simdgroup_barrier", "#define MP_JIT_BARRIER(flags)"),
                               ("padded stride for unpadded weights", "#define MP_JIT_ENC_STRIDE  MP_JIT_K_OBS", "#define MP_JIT_ENC_STRIDE  MP_JIT_K_STRIDE"),
                               ("groups that overlap", "tgid * MP_JIT_ROWS", "tgid * 7u")):
            with self.subTest(name):
                self.assertIn(old, text)
                work = self.work / name.replace(" ", "-")
                work.mkdir()
                said, same = emulate.compare(self.text, text.replace(old, new, 1), CASE, (64, 8), work)[0]
                self.assertEqual(same, name == "exact", said)


if __name__ == "__main__":
    unittest.main()
