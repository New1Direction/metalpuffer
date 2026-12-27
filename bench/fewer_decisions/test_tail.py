"""Cheap negative controls for the two-arm quality gate. No real seeds are consumed."""
from unittest import TestCase, main
from unittest.mock import patch

import locked
import paired_tail as study
import repaired


class Recipe(TestCase):
    def test_single_change(self):
        for first, n in [(1, 1), (201, 512)]:
            short = locked.arguments("shorter", first, n)
            fixed = repaired.arguments(first, n)
            self.assertEqual(fixed, short + ["--action-bias", "0,0,1.5,0,0,0,0"])
            self.assertEqual(study.arguments("fixed", first, n), fixed)
            self.assertEqual(study.arguments("stock", first, n), locked.arguments("control", first, n))
            self.assertEqual(fixed[fixed.index("--steps-per-learner")+1], 400_000)
            self.assertEqual(fixed[fixed.index("--eval-episodes")+1], 100)


class Decision(TestCase):
    def setUp(self):
        self.n = 100
        self.rows = {a: [dict(seed=i, wins=100, mean_return=0.82, eval_steps=2000)
                         for i in range(self.n)] for a in study.ARMS}
        self.verified = dict.fromkeys(study.ARMS, self.n)
        self.intervals = self.enterContext(patch.object(locked.confirm, "intervals",
                                                        return_value=([0.98, 1.01], [-2, 1])))

    def passes(self):
        return study.judge(self.rows, self.verified, self.n)["passed"]

    def test_ties_and_exact_boundaries_pass(self):
        for arm in study.ARMS:
            self.rows[arm][0]["wins"] = 90
            self.rows[arm][1]["wins"] = 95
        self.assertTrue(self.passes())

    def test_one_extra_miss_fails_despite_high_average(self):
        self.rows["fixed"][0]["wins"] = 94
        self.assertFalse(self.passes())

    def test_floor_applies_to_both_arms(self):
        for arm in study.ARMS:
            with self.subTest(arm=arm):
                self.rows["stock"][0]["wins"] = self.rows["fixed"][0]["wins"] = 94
                self.rows[arm][0]["wins"] = 89
                self.assertFalse(self.passes())

    def test_either_replay_can_veto(self):
        for arm in study.ARMS:
            with patch.dict(self.verified, {arm: self.n-1}):
                self.assertFalse(self.passes())

    def test_old_rules_still_apply(self):
        for lower in [([0.979, 1.0], [0, 0]), ([1, 1], [-2.001, 0])]:
            self.intervals.return_value = lower
            self.assertFalse(self.passes())
        self.intervals.return_value = ([1, 1], [0, 0])
        for arm in study.ARMS:
            for row in self.rows[arm][:2]:
                row["wins"] = 94
        self.assertFalse(self.passes())

    def test_mismatched_seed_fails(self):
        self.rows["fixed"][1]["seed"] += 1
        self.assertFalse(self.passes())


class Eligibility(TestCase):
    def setUp(self):
        stock = dict(minimum=0, under90=5, under95=8, policies=10000, verified_games=1000000)
        fixed = dict(stock, minimum=90, under90=0, under95=1)
        self.record = dict(passed=False, problems=["stock had a policy below 90"],
                           stats=dict(stock=stock, fixed=fixed),
                           ranges=dict(return_ratio=[.98, 1], win_points=[-2, 0]))

    def test_development_only_and_only_when_declared(self):
        self.assertFalse(study.development_eligible(self.record, None))
        self.assertTrue(study.development_eligible(self.record, "candidate"))
        self.assertFalse(self.record["passed"])
        self.record["problems"].append("other failure")
        self.assertFalse(study.development_eligible(self.record, "candidate"))

    def test_candidate_weakness_or_incomplete_evidence_vetoes(self):
        for arm, changes in (("fixed", dict(minimum=89)), ("fixed", dict(under95=9)),
                             ("stock", dict(under95=101)), ("stock", dict(verified_games=999999))):
            with patch.dict(self.record["stats"][arm], changes):
                self.assertFalse(study.development_eligible(self.record, "candidate"))
        with patch.dict(self.record["ranges"], dict(return_ratio=[.979, 1])):
            self.assertFalse(study.development_eligible(self.record, "candidate"))


class Registration(TestCase):
    def setUp(self):
        self.spec = dict(study="fixture", phase="development", first=101, pairs=100, files={"worker": "one"})
        self.history = [dict(kind="seeds", data=dict(first=101, count=100))]

    def test_no_repeat_after_an_interruption(self):
        study.guard(self.history, self.spec, False)
        self.history.append(dict(kind="plan", data=self.spec))
        study.guard(self.history, self.spec, True)
        self.history.append(dict(kind="attempt", data=dict(study="fixture")))
        with self.assertRaisesRegex(ValueError, "consumed"):
            study.guard(self.history, self.spec, True)

    def test_changed_plan_or_missing_claim(self):
        with self.assertRaisesRegex(ValueError, "claim"):
            study.guard([], self.spec, False)
        self.history.append(dict(kind="plan", data=self.spec))
        with self.assertRaisesRegex(ValueError, "changed"):
            study.guard(self.history, dict(self.spec, files={"worker": "other"}), True)

    def test_final_requires_qualified_development(self):
        info = dict(self.spec, phase="final", rules=dict(development_study="prior"))
        with self.assertRaisesRegex(ValueError, "passing development"):
            study.guard(self.history, info, False)

    def test_qualified_candidate_is_locked(self):
        prior = dict(self.spec, study="old", environment={})
        self.history.extend([dict(kind="plan", data=prior), dict(kind="result", data=dict(study="old", passed=True)),
                             dict(kind="seeds", data=dict(first=301, count=100))])
        final = dict(self.spec, phase="final", first=301, rules=dict(development_study="old"), environment={})
        study.guard(self.history, final, False)
        with self.assertRaisesRegex(ValueError, "changed program"):
            study.guard(self.history, dict(final, files={"worker": "new"}), False)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            study.guard(self.history, dict(final, first=101), False)


if __name__ == "__main__":
    main()
