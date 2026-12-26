import shutil
import tempfile
import unittest
from pathlib import Path

from tools.metalswarm.bench import attribution
from tools.metalswarm.common import REPO, Invalid, read
from tools.metalswarm.recipes import (
    BASE,
    PACKED,
    SCORER,
    crossed,
    edit,
    loop_catalog,
    merge,
    prepare_sources,
)
from tools.metalswarm.research import object_only, record, select_agent
from tools.metalswarm.roles import PILOT
from tools.metalswarm.store import Journal


class Decisions(unittest.TestCase):
    def test_typed_edits(self):
        self.assertEqual(crossed(BASE, PACKED), PACKED)
        self.assertEqual(crossed(PACKED, BASE), BASE)
        for k in ("seed", "reward", "pretrained", "cpu_command", "shell", "path", "cache", "observation"):
            with self.assertRaises(Invalid):
                edit(BASE, {k: 1})
        for patch in (
            {"workers": True},
            {"rollouts": 0},
            {"minibatches": 3},
            {"gamma": float("nan")},
            {"loop": [["../../oops:5", 2]]},
            {"gains": []},
            {"encoder": "dense"},
            {"skip_unused_jit": True},
        ):
            with self.assertRaises(Invalid):
                edit(BASE, patch)

    def test_patch_and_conflict(self):
        cfg = merge(PACKED, edit(BASE, {"rollouts": 169}))
        self.assertEqual(cfg["scorer"], "packed")
        self.assertEqual(cfg["rollouts"], 169)
        with self.assertRaises(Invalid):
            merge(edit(BASE, {"workers": 4}), edit(BASE, {"workers": 6}))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            shutil.copytree(REPO / SCORER, root / SCORER)
            changes = edit(PACKED, {"projection": "runtime", "encoder": "dense"})
            touched = prepare_sources(root, changes)
            self.assertEqual(len(touched), 2)
            self.assertIn("mp_infer_gemm4_neon", (root / SCORER / "policy.h").read_text())
            self.assertEqual(read(root / "bench/metalswarm/candidate.json"), changes)
            self.assertFalse((root / "runtime").exists())

    def test_read_only_loop_selection(self):
        sites = loop_catalog()
        self.assertGreater(len(sites), 50)
        self.assertFalse(any(x.startswith(("bench/", "runtime/", "examples/", "envs/")) for x in sites))
        valid = edit(BASE, {"loop": [[next(iter(sites)), 4]]})
        self.assertEqual(len(valid["loop"]), 1)

    def test_no_scripted_credit(self):
        with tempfile.TemporaryDirectory() as root, Journal(root, create=True) as j:
            j.register()
            with self.assertRaises(Invalid):
                with j.tx():
                    record(j, PILOT[0], 123, "analysis", {})
            spent = []
            for _ in range(4):
                a = select_agent(j)
                self.assertNotIn(a["id"], spent)
                spent.append(a["id"])
                j.set("round_members", spent)
            self.assertEqual(set(spent), set(PILOT))

    def test_invalid_generation(self):
        for text in ('{"score":NaN}', "not a decision", "{}{}", '{"k":1,"k":2}', "[]"):
            with self.assertRaises(Invalid):
                object_only(text)

    def test_attribution(self):
        trials = [
            dict(
                seed=1,
                arm=k,
                state="verified",
                policy=k[0],
                games=k[0],
                wall_ms=900 - i * 10,
                exit_ms=390,
                eval_ms=510 - i * 10,
                score=820,
                decisions=6000000,
            )
            for i, k in enumerate(("BB", "BC", "CB", "CC"))
        ]
        self.assertEqual(attribution(trials)[0]["baseline_scorer_saving_ms"], 10)
        trials[-1]["games"] = "wrong"
        with self.assertRaises(Invalid):
            attribution(trials)
