import shutil
import tempfile
import unittest
from pathlib import Path

from tools.metalswarm.common import REPO, Invalid, read
from tools.metalswarm.fusion import emit, parse
from tools.metalswarm.fusion_check import recipes
from tools.metalswarm.recipes import (
    BASE,
    PACKED,
    SCORER,
    crossed,
    edit,
    prepare_sources,
)
from tools.metalswarm.rounding import recover_x


class DependencyChecks(unittest.TestCase):
    def test_invalid_schedules(self):
        for program in (
            "fuse4 qhzg z h state g mix",
            "fuse4 qhzg z h state g mix head head",
            "fuse4 qhzg z state h g mix head",
            "fuse4 qhz z h state g mix head",
            "fuse4 qhzg z h g mix state head",
            "fuse4 qhzgg z h g state mix head",
            "fuse4 qzh z h qg qh state mix head",
            "fuse3 qhzg z h state g mix head",
            "fuse4 qhzg z h state g mix head\n",
            "fuse4 qhzg z h state g mix head;return",
            "fuse4 qz z qg g state mix head",
            "fuse4 qzh z h qg g state mix actions",
            None,
        ):
            with self.subTest(program=program), self.assertRaises(Invalid):
                parse(program)
            with self.assertRaises(Invalid):
                edit(PACKED, dict(projection=program))

    def test_generation_changes_only_policy(self):
        for recipe in recipes():
            source = emit(recipe["projection"])
            self.assertEqual(source.count("fused projection bits differ"), 3)
            self.assertNotIn("eval_unit_draw", source)
            self.assertIn("first[i+base+r]", source)
            self.assertEqual(crossed(BASE, recipe), recipe)
            self.assertEqual(crossed(recipe, BASE), BASE)
            with tempfile.TemporaryDirectory() as temp:
                tree = Path(temp).resolve()
                shutil.copytree(REPO / SCORER, tree / SCORER)
                paths = prepare_sources(tree, recipe)
                self.assertEqual(paths, ["bench/metalswarm/candidate.json", str(SCORER / "policy.h")])
                self.assertEqual(read(tree / paths[0]), recipe)
                self.assertIn(source, (tree / paths[1]).read_text())
                self.assertEqual(
                    (REPO / SCORER / "frozen.c").read_bytes(), (tree / SCORER / "frozen.c").read_bytes()
                )

    def test_two_roundings(self):
        record = recover_x(-2.548804521560669, 448)
        self.assertEqual(record["ulp_separation"], 2)
        self.assertEqual(record["frozen"], 3.11572527885437)
        self.assertEqual(record["direct"], 3.115724802017212)
        with self.assertRaises(Invalid):
            recover_x(0, 448)
