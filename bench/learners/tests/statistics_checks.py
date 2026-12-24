"""Negative controls for the learning and timing audit, using the recorded primary cohort and a synthetic negative control."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit import account
from validate import io_check
from campaign import read
from quality import FILE, HERE, TASKS


class Audit(unittest.TestCase):
    task = 1

    def setUp(self):
        self.archive = HERE/"raw/confirm"/(TASKS[self.task]+".jsonl.gz")
        self.rows = list(read(self.archive))
        self.run = next(x for x in self.rows if x.get("arm")=="population")
        self.policies = [x for x in self.run["rows"] if x["type"]=="policy"]

    def inspect(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"evidence.jsonl"
            p.write_text("".join(json.dumps(r)+"\n" for r in self.rows))
            return account(p,self.task,"confirm",FILE)

    def reject(self):
        with self.assertRaises((ValueError,StopIteration)):
            self.inspect()

    def test_control(self):
        r = self.inspect()
        self.assertEqual(r["comparisons"],512*7)
        self.assertEqual(r["divergences"],0)
        self.assertEqual(r["checkpoints"][1]["ci"]["return_ratio"],[1.,1.])

    def test_absolute_miss(self):
        # Both policies have positive returns and are identical, but rarely win.
        from learner_stats import compare
        from quality import POINTS
        step = POINTS[0]
        rows = {}
        for arm in ("single","population","uniform","initial"):
            learned = arm in ("single","population")
            item = dict(eval_return=.01 if learned else 0.,eval_success=.02 if learned else 0.,
                        entropy=0.,grad_norm=0.,clip_fraction=0.,train_return=0.)
            rows[arm] = {(i,step if learned else 0):item for i in range(3)}
        verdict = compare(rows,range(3),14,step)
        self.assertTrue(verdict["noninferior"])
        self.assertFalse(verdict["absolute"])
        self.assertFalse(verdict["passes"])

    def test_gate(self):
        self.rows[1]["gate"] = 0.
        self.reject()

    def test_two_clocks(self):
        r = self.run
        r["uptime_clock"] = "mach_absolute_time()"
        r["uptime_launch_ns"] = 10_000
        r["uptime_exit_ns"] = r["uptime_launch_ns"]+r["exit_ns"]-r["launch_ns"]
        io_check(r,dual_clock=True)
        r["uptime_exit_ns"] = r["uptime_launch_ns"]+1
        with self.assertRaisesRegex(ValueError,"time accounting"):
            io_check(r,dual_clock=True)
        # The locked quality audit always uses the original strict timing bound.
        r["rows"][-1]["wall_s"] = r["process_s"]+1
        r["uptime_exit_ns"] = 10**15
        self.reject()

    def test_extra_clock_on_old_process(self):
        self.run["uptime_clock"] = "mach_absolute_time()"
        with self.assertRaisesRegex(ValueError,"process clock schema"):
            self.inspect()

    def test_extra_clock_on_old_interval(self):
        first = next(r for r in self.run["rows"] if r["type"]=="interval")
        first["uptime_done_ns"] = 0
        with self.assertRaisesRegex(ValueError,"interval clock schema"):
            self.inspect()

    def test_old_wall_without_second_clock(self):
        self.run["rows"][-1]["wall_s"] = self.run["process_s"]+1
        with self.assertRaisesRegex(ValueError,"time accounting"):
            self.inspect()

    def test_missing_clock_on_replication(self):
        from validate import validate
        from quality import trials
        task = self.task
        source = HERE/"raw/replication"/(TASKS[task]+".jsonl.gz")
        runs = read(source)
        next(runs)
        plan = next(runs)
        sample = next(runs)
        runs.close()
        spec = next(trials(plan["recipes"],task,"confirm"))
        validate(sample,task,0,spec)
        for key in ("uptime_clock","uptime_launch_ns","uptime_exit_ns",
                    "uptime_from_ns","uptime_done_ns"):
            with self.subTest(key=key):
                changed = deepcopy(sample)
                if key in changed:
                    del changed[key]
                else:
                    del next(r for r in changed["rows"] if r["type"]=="interval")[key]
                with self.assertRaisesRegex(ValueError,"clock schema"):
                    validate(changed,task,0,spec)
        stripped = deepcopy(sample)
        for row in [stripped,*stripped["rows"]]:
            for key in list(row):
                if key.startswith("uptime_"):
                    del row[key]
        with self.assertRaisesRegex(ValueError,"clock schema"):
            validate(stripped,task,0,spec)

    def test_missing(self):
        self.rows.remove(self.run)
        self.reject()

    def test_duplicate(self):
        self.rows.insert(self.rows.index(self.run),deepcopy(self.run))
        self.reject()

    def test_interval(self):
        next(r for r in self.run["rows"] if r["type"]=="interval")["done_ns"] = 1
        self.reject()

    def test_decision_count(self):
        self.run["rows"][-1]["training_decisions"] *= 16
        self.reject()

    def test_eval(self):
        self.policies[-1]["eval_episodes"] -= 1
        self.reject()

    def test_nan(self):
        self.policies[-1]["entropy"] = float("nan")
        self.reject()

    def test_init(self):
        next(r for r in self.run["rows"] if r["type"]=="initial")["weight_digest"] += "1"
        self.reject()

    def test_seed(self):
        self.policies[-1]["seed"] += 1
        self.reject()

    def test_identity(self):
        self.policies[-1]["eval_digest"] += "1"
        r = self.inspect()
        self.assertEqual(r["divergences"],1)
        self.assertEqual(r["first_divergence"][-1],["eval_digest"])


if __name__=="__main__":
    unittest.main()
