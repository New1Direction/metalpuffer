"""Check that a small local decoder sees a complete task when prior research notes are long."""

import unittest

from tools.metalswarm.common import CONTRACT, Invalid, canonical, strict_loads
from tools.metalswarm.context_window import fit
from tools.metalswarm.research import completion_prompt
from tools.metalswarm.roles import BRIEF


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.context = dict(
            id="cpu-01",
            job="Test cost of recurrent state traffic.",
            policy=BRIEF,
            contract=CONTRACT["trial"],
            measurements=dict(eval_ms=301.6758),
            memory=[dict(topic="lesson", observation="detail " * 40)] * 4,
            historical_only=[dict(observation="historical " * 20)] * 5,
            correction=dict(error="Use the observed score."),
            newest=[
                dict(
                    id=k,
                    hypothesis="future idea " * 40,
                    falsifier="abort if " * 60,
                    risk="cost " * 90,
                    owner="cpu-02",
                    result=dict(
                        lower95_saving_ms=k - 8, saving_ms=k, quality=False, reason="rejected " * 60
                    ),
                )
                for k in (3, 2, 1)
            ],
        )

    @staticmethod
    def build(ctx, data):
        return canonical([ctx, data]), ""

    def test_contract_recent_evidence_and_reviewer(self):
        observations = dict(
            proposal=dict(id=81, hypothesis="redesign the queue"),
            results=dict(
                quality=True,
                saving_ms=4.51,
                lower95_saving_ms=-2.742,
                reproduced=True,
                audit=True,
                paired_seeds=10,
                attribution=[dict(seed=i, same_weights=i != 0, trainer_saving_ms=i) for i in range(10)],
            ),
        )
        original = canonical([self.context, observations])
        prompt, _ = fit(self.context, observations, self.build, 4800)
        ctx, record = strict_loads(prompt)
        self.assertEqual(len(ctx["newest"]), 3)
        self.assertEqual([x["id"] for x in ctx["newest"]], [3, 2, 1])
        self.assertEqual(ctx["contract"], CONTRACT["trial"])
        self.assertEqual(ctx["correction"], self.context["correction"])
        self.assertEqual(record["results"]["lower95_saving_ms"], -2.742)
        self.assertEqual(
            record["results"]["crossed_summary"],
            dict(seeds=10, same_weights=False, medians=dict(trainer_saving_ms=4.5)),
        )
        self.assertEqual(canonical([self.context, observations]), original)
        with self.assertRaisesRegex(Invalid, "no decision"):
            fit(self.context, observations, self.build, 100)
        prompt, prefix = fit(
            self.context, observations, lambda ctx, data: completion_prompt(ctx, "review", data), 7800
        )
        self.assertTrue(len((prompt + prefix).encode()) <= 7800)
        self.assertIn(canonical(CONTRACT["trial"]), prompt)
        self.assertIn("-2.742", prompt)
        self.assertNotIn("Schema decoding", prompt)

    def test_only_visible_source_locations_can_be_changed(self):
        sheet = dict(
            loop_sites={str(n): "line " * 200 for n in range(4)},
            algebra={str(n): "code " * 200 for n in range(4)},
            scope=["loop", "rewrite"],
        )
        data = dict(tools=sheet, designs=["long " * 100])
        prompt, _ = fit(self.context, data, self.build, 6200)
        ctx, actual = strict_loads(prompt)
        self.assertEqual(actual["tools"], data["tools"])
        self.assertEqual(list(sheet["loop_sites"]), ["0"])
        self.assertEqual(list(sheet["algebra"]), ["0"])
        self.assertEqual(sheet["scope"], ["loop", "rewrite"])
        self.assertEqual(len(ctx["newest"]), 3)
