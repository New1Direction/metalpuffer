import shutil
import tempfile
import unittest
from pathlib import Path

from tools.metalswarm.algebra import catalog, parse_line, rewrite
from tools.metalswarm.common import REPO, Invalid, read
from tools.metalswarm.recipes import BASE, PACKED, crossed, edit, merge, prepare_sources


class Algebra(unittest.TestCase):
    def setUp(self):
        self.key = "shaders/opt.metal:95"
        self.site = catalog()[self.key]

    def test_synthesized_rhs(self):
        self.assertGreater(len(catalog()), 20)
        self.assertEqual(self.site["lhs"], "mom")
        self.assertEqual(rewrite(self.site, "fma(s1,s0,s2)"), "fma(momentum[idx], mom_coef, g)")
        sign = catalog()["shaders/opt.metal:214"]
        self.assertEqual(rewrite(sign, "fma(-s1, s2, s0)"), "fma((-lr), weight_decay, 1.0f)")
        self.assertIsNone(parse_line("    float action = a * b + c;"))
        self.assertIsNone(parse_line("float output = rng(seed) + 1.0f;"))

    def test_only_equivalent_arithmetic(self):
        for text in (
            "s0*s1+s2",
            "s0+s1*s2",
            "s0*s1-s2",
            "fma(s1,s0,-s2)",
            "fma(s0,s1)",
            "s0 * s3 + s1",
            "s0 ** s1",
            "fma(s0,s1,s2);",
            "fma(0,s1,s2)",
            "fma(s0,s1,s2) + s0 - s0",
            "s0*s1+s2\n",
            "import os",
            "fma(s0,s1,s2)[0]",
            "-s0*s1+s2",
            "s0*s1+s2 // foo",
            "s0*s1+s2\n#note",
            "s1" * 200,
            None,
        ):
            with self.subTest(text=text), self.assertRaises(Invalid):
                rewrite(self.site, text)

    def test_patch_only_the_permitted_source(self):
        cfg = edit(BASE, dict(rewrite=[[self.key, "fma(s1,s0,s2)"]]))
        self.assertEqual(crossed(cfg, PACKED), merge(PACKED, cfg))
        self.assertEqual(crossed(BASE, cfg), BASE)
        with tempfile.TemporaryDirectory() as d:
            tree = Path(d).resolve()
            source = Path("shaders/opt.metal")
            (tree / "shaders").mkdir()
            shutil.copyfile(REPO / source, tree / source)
            touched = prepare_sources(tree, cfg)
            self.assertEqual(touched, ["bench/metalswarm/candidate.json", str(source)])
            before = (REPO / source).read_text().splitlines()
            after = (tree / source).read_text().splitlines()
            self.assertEqual(
                [i for i, (a, b) in enumerate(zip(before, after, strict=True), 1) if a != b], [95]
            )
            self.assertIn("fma(momentum[idx], mom_coef, g)", after[94])
            self.assertEqual(read(tree / touched[0]), cfg)
        with self.assertRaises(Invalid):
            merge(cfg, edit(BASE, dict(rewrite=[[self.key, "fma(s0,s1,s2)"]])))
        for target in (
            "../shaders/opt.metal:95",
            "runtime/puffernet.h:95",
            "examples/puffer_breakout.metal:95",
        ):
            with self.assertRaises(Invalid):
                edit(BASE, dict(rewrite=[[target, "fma(s0,s1,s2)"]]))
