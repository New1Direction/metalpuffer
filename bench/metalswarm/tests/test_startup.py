"""LIBOBJC2=... python3 -m unittest discover -s bench/metalswarm/tests -p test_startup.py

Runs the engine's real training path on a stand-in for Metal, with and without the startup patch. Both must send the
GPU the same work, and mistakes planted in the patch must be noticed. Needs clang and libobjc2, see the README.
"""

import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "emulate"))
import startup  # noqa: E402

PATCH = HERE.parent / "patches/lazy-pruned-shader-startup.patch"
CTX = "src/metal_ctx.hpp"
# What to break in the patched engine: (file, text, replacement, the case that must notice, what it must say)
BUGS = {
    "another math mode": (CTX, "if (which == ENV || which == OPT) {\n            use_precise_math", "if (which == ENV) {\n            use_precise_math", "published", "not in the old engine"),
    "an older Metal version": (CTX, "if (which == OPT || which == BF16) {", "if (which == BF16) {", "published", "not in the old engine"),
    "half of a library's text": (CTX, '{"puffernet.metal", "matmul.metal", "ppo.metal"}', '{"puffernet.metal", "matmul.metal"}', "published", "stopped with|not in the old engine"),
    "the wrong kernel": ("src/network.mm", 'ctx.kernel("mingru_heads_ppo_finalize");', 'ctx.kernel("mingru_heads_ppo_finalize_hl");', "published", "not in the old engine|differs"),
    "two kernels swapped": ("src/ppo.mm", 'ctx.kernel("gather_minibatch_scalars")', 'ctx.kernel("grad_norm_sq_p1")', "published", "differs"),
    "no waiting for the background": (CTX, "if (building[which].valid()) building[which].get();", "", "published", "stopped with"),
    "a pipeline that does not exist yet counts as missing": (CTX, "{ return ctx == nullptr; }", "{ return made == nil; }", "squared", "differs"),
    "checks that no longer check": ("src/main.mm", "!(compile_only || ", "!(", "check every shader", "should make everything"),
}


@unittest.skipUnless(startup.runtime() and sys.platform == "linux", "needs clang and LIBOBJC2 on Linux")
class StartupTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.work = Path(temp.name)
        cls.old = cls.tree("old", None)
        cls.new = cls.tree("new", PATCH)
        cls.engines = {"old": startup.build(cls.old, cls.work / "engine-old", "-O0")}

    @classmethod
    def tree(cls, name, patch):
        to = cls.work / name
        for part in ("src", "shaders", "envs", "examples"):
            shutil.copytree(startup.ROOT / part, to / part, ignore=shutil.ignore_patterns("*.o"))
        if patch:
            subprocess.run(["git", "apply", str(patch)], cwd=to, check=True)
        return to

    def test_the_patch_sends_the_gpu_the_same_work(self):
        engines = {**self.engines, "new": startup.build(self.new, self.work / "engine-new", "-O0")}
        for name, same, said in startup.sweep(engines, {"old": self.old, "new": self.new}, self.work / "sweep"):
            with self.subTest(name):
                self.assertTrue(same, said)
        # and it does what it is for
        args, env = startup.case("published")
        keep = self.work / "count"
        _, code, log, said = startup.run(engines["new"], self.new, [a.replace("WORK", str(keep)) for a in args], env, keep / "run")
        self.assertEqual(code, 0, said)
        self.assertLess(len(startup.made(log, "P")), 25)
        self.assertEqual(len(startup.made(log, "L")), 5)

    def test_planted_mistakes_are_found(self):
        def plant(bug):
            name, (file, old, new, case, _) = bug
            tree = self.work / ("bug " + name).replace(" ", "-")
            shutil.copytree(self.new, tree)
            text = (tree / file).read_text()
            assert text.count(old) == 1, (name, text.count(old))
            (tree / file).write_text(text.replace(old, new))
            engine = startup.build(tree, tree / "build", "-O0")
            return startup.compare(case, {**self.engines, "new": engine}, {"old": self.old, "new": tree}, tree / "runs")
        with ThreadPoolExecutor(2) as pool:
            for (name, bug), (same, said) in zip(BUGS.items(), pool.map(plant, BUGS.items())):
                with self.subTest(name):
                    self.assertFalse(same, said)
                    self.assertRegex(said, bug[4])


if __name__ == "__main__":
    unittest.main()
