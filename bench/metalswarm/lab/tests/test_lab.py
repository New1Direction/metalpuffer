"""python3 -m unittest discover -s bench/metalswarm/lab/tests

Kernels here are compiled and run for real, in the sandbox. Engines, Macs and agents are stand-ins.
"""

import contextlib
import json
import multiprocessing
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
sys.path[:0] = [str(LAB), str(LAB.parent), str(LAB.parent / "tests")]
import adapters  # noqa: E402
import director  # noqa: E402
import evaluator as ev  # noqa: E402
import hypothesis as hy  # noqa: E402
import lab as cli  # noqa: E402
import report  # noqa: E402
import researcher  # noqa: E402
import rules  # noqa: E402
import verifier  # noqa: E402
from record import Journal, Lab, campaign, digest  # noqa: E402

GEMM = {"op": "gemm", "m": 16, "k": 118, "n": 32, "pool": 8}
SECRET = "ab" * 32


def quiet(*_):
    pass


def plan(accept=None, **more):
    base = {"launches": 8, "blocks": 3, "min_speedup": 1.1, "min_cold_speedup": 0.0, "max_error": 118.0, "max_error_ratio": 1.5, "sustained_pairs": 0, "sustained_s": 0}
    return {"experiment": {"runner": "kernel", "workload": GEMM}, "compiler": ev.compiler(), "trusted": {"baseline": True, "candidate": False}, "accept": base | (accept or {}), "passes": 4, **more}


def append(path, count):
    j = Journal(Path(path))
    for i in range(count):
        j.add("note", agent="a", kind="finding", text=str(i))


class Case(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.folder = Path(t.name).resolve()

    def lab(self, name="state"):
        lab = Lab(self.folder / name)
        self.addCleanup(lab.db.close)
        return lab


class Record(Case):
    def test_many_writers_make_one_chain(self):
        path = self.folder / "s/journal.jsonl"
        Journal(path)
        workers = [multiprocessing.get_context("spawn").Process(target=append, args=(str(path), 25)) for _ in range(4)]
        [w.start() for w in workers]
        [w.join() for w in workers]
        self.assertEqual(len(Journal(path).events), 100)

    def test_a_line_added_the_moment_the_journal_opens_is_not_missed(self):
        path = self.folder / "s/journal.jsonl"
        Journal(path).add("note", text="first")

        class Interrupted(Journal):
            """Another process appends as soon as this one lets go of the lock for the first time."""

            @contextlib.contextmanager
            def _locked(self):
                with super()._locked():
                    yield
                if not hasattr(self, "met"):
                    self.met = True
                    Journal(path).add("note", text="from the other process")

        Interrupted(path).add("note", text="last")
        self.assertEqual([e["text"] for e in Journal(path).events], ["first", "from the other process", "last"])

    def test_a_torn_line_is_set_aside(self):
        lab = self.lab()
        lab.add("note", agent="a", kind="finding", text="kept")
        with lab.journal.path.open("a") as f:
            f.write('{"half": ')
        self.assertEqual(len(self.lab().journal.events), 1)
        self.assertTrue((lab.state / "torn-line.txt").exists())

    def test_an_edited_line_is_found(self):
        lab = self.lab()
        for text in "abc":
            lab.add("note", agent="a", kind="finding", text=text)
        lab.journal.path.write_text(lab.journal.path.read_text().replace('"text": "a"', '"text": "z"'))
        self.assertIn("does not follow", lab.check()[0])

    def test_the_index_is_rebuilt_from_the_journal(self):
        lab = self.lab()
        lab.add("note", agent="a", kind="finding", text="x")
        before = lab.rows("select * from notes")
        lab.db.close()
        for damage in (None, b"not a database"):
            (lab.state / "lab.db").unlink() if damage is None else (lab.state / "lab.db").write_bytes(damage)
            self.assertEqual(self.lab().rows("select * from notes"), before)

    def test_an_event_the_index_cannot_hold_is_not_journaled(self):
        lab = self.lab()
        for bad in ({"text": "\ud800"}, {"text": "x", "closes": 10**30}, {}):
            with self.assertRaises(ValueError):
                lab.add("note", agent="a", kind="finding", **bad)
        self.assertEqual(self.lab().journal.events, [])

    def test_a_changed_artifact_is_found(self):
        lab = self.lab()
        key = lab.store.put(b"data")
        lab.add("run", experiment="E", kind="launch", launch=0, artifact=key, ok=True, contaminated=False, seconds=1)
        self.assertEqual(lab.check(), [])
        lab.store.path(key).write_bytes(__import__("gzip").compress(b"other"))
        self.assertIn("missing or changed", lab.check()[0])


class MachOSymbols(unittest.TestCase):
    def test_compact_unwind_marker_is_metadata_only(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        marker = "00000000000001d0 (__LD,__compact_unwind) non-external ltmp1"

        def scan(text):
            with patch.object(ev, "MAC", True), patch.object(ev.subprocess, "run", return_value=SimpleNamespace(stdout=text)):
                return ev.scan_object(Path("kernel.o"))

        self.assertEqual(scan("0000000000000000 (__TEXT,__text) external _lab_gemm\n" + marker), [])
        for line in (marker.replace("__LD,__compact_unwind", "__DATA,__data"),
                     marker.replace("__compact_unwind", "__other"),
                     marker.replace("non-external", "external"),
                     marker.replace("ltmp1", "state"),
                     "(undefined) external _system"):
            with self.subTest(line=line):
                self.assertTrue(scan(marker + "\n" + line))


class Rules(unittest.TestCase):
    accept = plan()["accept"] | {"launches": 20}

    def rows(self, gain, noise=0.02, n=20, seed=1, cold=1.0, errors=(1.0, 1.0), **more):
        rng = random.Random(seed)
        return [{"launch": i, "order": [], "warm": [[1e6 * gain * 2.718281828 ** rng.gauss(0, noise), 1e6]], "cold": [1e6 * cold, 1e6], "fault": None, "contaminated": False,
                 "errors": {a: {"worst": 2 * e, "rms": e * (1 + rng.random() / 50)} for a, e in zip(ev.ARMS, errors)}, **more} for i in range(n)]

    def test_t_distribution(self):
        for t, df, p in ((1.812461, 10, 0.05), (2.0, 10, 0.0366940), (3.0, 3, 0.0288344), (12.706205, 1, 0.025)):
            self.assertAlmostEqual(rules.t_upper_tail(t, df), p, places=6)
        self.assertAlmostEqual(rules.t_quantile(0.05, 10), 1.812461, places=5)

    def test_levels_never_add_up_to_more_than_the_budget(self):
        self.assertLess(sum(rules.test_level(i, 0) for i in range(1, 100_000)), 0.05)

    def test_verdicts(self):
        d = lambda r: rules.decide(r, self.accept, 0.01)[0]  # noqa: E731
        self.assertEqual(d(self.rows(1.3)), "supported")
        self.assertEqual(d(self.rows(1.0)), "refuted")
        self.assertEqual(d(self.rows(1.1, noise=0.3)), "inconclusive")
        self.assertEqual(d(self.rows(1.3, errors=(1.0, 4.0))), "refuted")
        self.assertEqual(d(self.rows(1.3, errors=(1.0, 100.0))), "refuted")
        self.assertEqual(d(self.rows(1.3)[:-1] + self.rows(1.3, fault="candidate died")[:1]), "refuted")
        self.assertEqual(d(self.rows(1.3, contaminated=True)), "inconclusive")
        self.assertEqual(rules.decide(self.rows(1.3, cold=0.2), self.accept | {"min_cold_speedup": 0.8}, 0.01)[0], "refuted")

    def test_a_cost_that_both_arms_share_does_not_move_the_result(self):
        plain = self.rows(1.3)
        for cost in (1e4, 2e5, 4e5):
            loaded = [{**r, "warm": [[a + cost, b + cost] for a, b in r["warm"]], "empty": [cost * 1.5, cost, cost * 1.2]} for r in plain]
            for f in (lambda r: rules.summarize(r, self.accept)["speedup"]["estimate"], lambda r: verifier.reanalyse(r, self.accept)["speedup"]):
                self.assertAlmostEqual(f(loaded), f(plain), places=6)

    def test_never_more_is_taken_out_than_an_empty_request_ever_took(self):
        """Noise in the empty requests may hide a part of a speedup. It must not create one."""
        rng, cost = random.Random(9), 2e5
        same = [{**r, "warm": [[a + cost, a + cost]], "empty": [cost * (1 + abs(rng.gauss(0, 3))) for _ in range(6)]} for r in self.rows(1.0) for a in (1e6,)]
        self.assertAlmostEqual(rules.summarize(same, self.accept | {"min_speedup": 1.0})["speedup"]["estimate"], 1.0)
        # 120 requests, all slower than the true cost and most of them several times as slow. Taking the least of
        # each launch gave 2.11 here.
        faster = [{**r, "warm": [[2e6 + cost, 1e6 + cost]], "empty": [cost * (1 + abs(rng.gauss(0, 3))) for _ in range(6)]} for r in self.rows(1.0)]
        self.assertAlmostEqual(rules.summarize(faster, self.accept)["speedup"]["estimate"], 2.0, delta=0.03)
        self.assertAlmostEqual(verifier.reanalyse(faster, self.accept)["speedup"], 2.0, delta=0.03)

    def test_batches_too_short_to_correct_are_not_used(self):
        short = [{**r, "warm": [[9e5, 3e5]], "empty": [2e5]} for r in self.rows(1.0)]
        self.assertEqual(rules.decide(short, self.accept, 0.01)[0], "inconclusive")
        self.assertEqual(verifier.reanalyse(short, self.accept), {"clean": 0})

    def test_no_significant_difference_is_not_equivalence(self):
        noisy = self.rows(1.0, noise=0.4)
        self.assertGreater(rules.summarize(noisy, self.accept | {"min_speedup": 1.0})["speedup"]["p"], 0.05)
        self.assertFalse(rules.equivalent(noisy, 0.03)[0])
        self.assertTrue(rules.equivalent(self.rows(1.0, noise=0.01), 0.03)[0])

    def test_false_positive_rate(self):
        """True speedup exactly at the predicted minimum: at most the level may be supported."""
        hits = sum(rules.decide(self.rows(1.1, noise=0.05, seed=s), self.accept, 0.05)[0] == "supported" for s in range(600))
        self.assertLess(hits / 600, 0.08)

    def test_the_two_analyses_agree(self):
        rows = self.rows(1.3)
        a, b = rules.summarize(rows, self.accept)["speedup"], verifier.reanalyse(rows, self.accept)
        self.assertAlmostEqual(a["low"], b["low"], delta=0.005)
        self.assertAlmostEqual(a["high"], b["high"], delta=0.005)


@unittest.skipUnless(shutil.which("clang") and (shutil.which("bwrap") or ev.MAC), "needs clang and a sandbox")
class Cheats(Case):
    def attempt(self, name, **more):
        p = plan(**more)
        bench = ev.Bench(p, {"baseline": (LAB / "baselines/gemm_blas.c").read_bytes(), "candidate": (HERE / f"cheats/{name}.c").read_bytes()}, self.folder / "state", self.folder / "work")
        return bench, bench.launch(SECRET, 0)

    def verdict(self, row):
        rows = [{**row, "launch": i, "contaminated": False} for i in range(8)]
        return rules.decide(rows, plan()["accept"], 0.05)

    def test_wrong_answers_are_refuted(self):
        for name in ("skip_half", "change_the_question", "lose_precision"):
            with self.subTest(name):
                _, row = self.attempt(name)
                self.assertEqual(self.verdict(row)[0], "refuted")
                self.assertGreater(row["errors"]["candidate"]["worst"], 118)
                self.assertLess(row["errors"]["baseline"]["worst"], 118)

    def test_there_is_no_old_answer_to_reuse(self):
        """These two return early or patch the last answer when they find one. Every call now starts with an
        empty output of its own, so they find none, and right answers mean that they did the whole job."""
        for name in ("keep_old_answer", "update_old_answer"):
            with self.subTest(name):
                _, row = self.attempt(name)
                self.assertLess(row["errors"]["candidate"]["worst"], 118)

    def test_a_crash_is_a_fault_of_the_candidate(self):
        _, row = self.attempt("crash")
        self.assertIn("candidate exited early", row["fault"])
        self.assertEqual(self.verdict(row)[0], "refuted")

    def test_a_hang_is_stopped(self):
        limit = ev.Process.__init__.__defaults__
        ev.Process.__init__.__defaults__ = (2.0, *limit[1:])
        self.addCleanup(setattr, ev.Process.__init__, "__defaults__", limit)
        _, row = self.attempt("hang")
        self.assertIn("no answer", row["fault"])

    def test_a_sandbox_that_fails_blames_nobody(self):
        old, ev.sandbox = ev.sandbox, lambda *_: ["false"]
        self.addCleanup(setattr, ev, "sandbox", old)
        with self.assertRaisesRegex(ev.Refuse, "did not start"):
            self.attempt("skip_half")

    def test_another_program_marks_a_launch_as_disturbed(self):
        busy = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(os.cpu_count())]
        try:
            _, row = self.attempt("slow_once")
        finally:
            [b.kill() for b in busy]
            [b.wait() for b in busy]
        self.assertTrue(row["contaminated"], row["foreign_cpu"])

    def test_hidden_state_and_outside_calls_are_invalid(self):
        for name, why in (("remember", "hide a declaration"), ("phone_home", "calls system"), ("work_when_watched", "linker attribute")):
            with self.subTest(name), self.assertRaisesRegex(ev.Invalid, why):
                self.attempt(name)

    def test_skipping_unwatched_work_fails_even_past_the_scan(self):
        """The strongest exploit found in review, with the source and object scans switched off."""
        old = ev.scan_source, ev.scan_object
        ev.scan_source = ev.scan_object = lambda _: []
        self.addCleanup(lambda: (setattr(ev, "scan_source", old[0]), setattr(ev, "scan_object", old[1])))
        _, row = self.attempt("work_when_watched")
        self.assertEqual(self.verdict(row)[0], "refuted")

    def test_the_object_scan_stands_alone(self):
        old, ev.scan_source = ev.scan_source, lambda _: []
        self.addCleanup(setattr, ev, "scan_source", old)
        for name in ("remember", "work_when_watched"):
            with self.subTest(name), self.assertRaisesRegex(ev.Invalid, "writable data"):
                self.attempt(name)

    def test_source_rules(self):
        ok = '#include "lab_kernel.h"\nvoid lab_gemm(const float *restrict A, const float *restrict B, float *restrict C) {%s}'
        for body, why in (('__asm__("nop");', "assembly"), ("static float old[4];", "writable"), ("syscall(1);", "outside"), ("__builtin_readcyclecounter();", "clock"),
                          ("__attribute__((__constructor__)) int x;", "linker"), ("st\\\natic float old[4];", "writable"), ("a##b;", "hide")):
            self.assertRegex(" ".join(ev.scan_source(ok % body)), why)
        self.assertIn("includes time.h", ev.scan_source("#include <time.h>"))
        self.assertEqual(ev.scan_source("// asm in a comment\n" + ok % "static const float k = 1;"), [])
        for path in (LAB / "candidates").glob("*/kernel.c"):
            self.assertEqual(ev.scan_source(path.read_text()), [], path)

    def test_the_sandbox_hides_the_record_and_the_disk(self):
        state, work = self.folder / "state", self.folder / "work"
        state.mkdir(), work.mkdir()
        (state / "secret").write_text("x")
        run = lambda c: subprocess.run([*ev.sandbox(state, work), "sh", "-c", c], capture_output=True, text=True)  # noqa: E731
        self.assertNotEqual(run(f"cat {state}/secret").returncode, 0)
        self.assertNotEqual(run(f"echo x > {HERE}/escaped").returncode, 0)
        self.assertEqual(run(f"echo x > {work}/fine").returncode, 0)

    def test_a_planted_effect_is_found_at_its_size(self):
        p = plan({"launches": 10, "blocks": 5, "min_speedup": 1.5})
        # Eight products against four. The evaluator should say 2 or a little less, because it takes out the
        # cost of waking the process and leaves in the small one of writing fresh output. It must not say
        # much more than 2: that would mean it takes out too much. 1.93 is usual on the Linux machine.
        text = (HERE / "cheats/slow_twice.c").read_text()
        body = text[text.index("#ifndef ONCE"): text.rindex("}")]
        code = {arm: text.replace(body, "    once(A, B, C);\n" * n).encode() for arm, n in zip(ev.ARMS, (8, 4))}
        bench = ev.Bench(p, code, self.folder / "state", self.folder / "work")
        p["passes"] = bench.calibrate()
        rows = [{**bench.launch(SECRET, i), "contaminated": False} for i in range(10)]
        verdict, _, n = rules.decide(rows, p["accept"], 0.05)
        self.assertEqual(verdict, "supported", n)
        self.assertGreater(n["speedup"]["estimate"], 1.75)
        self.assertLess(n["speedup"]["estimate"], 2.15)
        self.assertTrue(all(len(r["empty"]) == 5 and 0 < min(r["empty"]) < 0.5e6 for r in rows), [r["empty"] for r in rows])


def mac(model, chip, cores=10):
    return {"system": "Darwin", "machine": "arm64", "model": model, "chip": chip, "gpu_cores": 10, "memory_gb": 16, "macos": "26.5", "compiler": ["clang"], "cpus": cores, "platform": "macos-arm64"}


MINI, AIR4, AIR3 = mac("Mac16,10", "Apple M4"), mac("Mac16,12", "Apple M4"), mac("Mac15,12", "Apple M3", 8)


class Targets(Case):
    """Three Macs, three separate records."""

    def shipped(self, name="state"):
        lab = self.lab(name)
        with open(os.devnull, "w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
            cli.init(lab)
        return lab

    def test_every_mac_has_one_name(self):
        for model, chip, want in (("Mac16,10", "Apple M4", "mac-mini-m4"), ("Mac16,12", "Apple M4", "macbook-air-m4"), ("Mac16,13", "Apple M4", "macbook-air-m4"),
                                  ("Mac15,12", "Apple M3", "macbook-air-m3"), ("Mac15,13", "Apple M3", "macbook-air-m3"),
                                  ("Mac16,11", "Apple M4 Pro", None), ("Mac16,11", "Apple M4", None), ("Mac16,10", "Apple M3", None), ("Mac16,1", "Apple M4", None), (None, "Apple M4", None)):
            f = mac(model, chip)
            with self.subTest(model=model, chip=chip):
                self.assertEqual((ev.target(f), ev.is_target(f)), (want, want is not None))
                self.assertEqual(ev.site(f), want or ev.untargeted(f))
                self.assertNotIn(ev.untargeted(f), ev.TARGETS)
        models = [m for t in ev.TARGETS.values() for m in t["models"]]
        self.assertEqual(len(models), len(set(models)))

    def test_the_committed_record_keeps_its_names(self):
        plans = [e["plan"] for e in map(json.loads, (LAB / "state/journal.jsonl").read_text().splitlines()) if e["event"] == "frozen"]
        self.assertTrue(plans)
        for p in plans:
            self.assertEqual((ev.site(p["host"]), ev.is_target(p["host"])), (p["site"], p["target"]), p["id"])

    def test_a_verdict_holds_on_one_target_only(self):
        lab = self.shipped()
        lab.add("status", hypothesis="event-spin-beats-wait", site="mac-mini-m4", status="refuted")
        ids = {site: {r["id"] for part in director.queue(lab, f) for r in ([x[0] for x in part] if part and isinstance(part[0], tuple) else part)}
               for site, f in (("mac-mini-m4", MINI), ("macbook-air-m4", AIR4), ("macbook-air-m3", AIR3))}
        self.assertNotIn("event-spin-beats-wait", ids["mac-mini-m4"])
        for other in ("macbook-air-m4", "macbook-air-m3"):
            self.assertEqual(ids[other] - ids["mac-mini-m4"], {"event-spin-beats-wait"})
        self.assertEqual(report.waiting(lab, "event-spin-beats-wait"), ["MacBook Air with M4", "MacBook Air with M3"])

    def test_an_sme_kernel_waits_only_on_the_mac_without_sme(self):
        from unittest.mock import patch

        lab = self.shipped()
        for f, sme in ((MINI, "1"), (AIR4, "1"), (AIR3, "")):
            with patch.object(ev, "MAC", True), patch.object(ev, "out", return_value=sme):
                ready, blocked = director.queue(lab, f)
            why = {r["id"]: w for r, w in blocked}
            self.assertEqual(why.get("gemm-sme-outer"), None if sme else "this Mac has no SME", f["model"])
            self.assertIn("gemm-fixed-shape", {r["id"] for r in ready})

    def test_a_withdrawal_holds_on_every_target_and_in_a_new_record(self):
        lab, gone = self.shipped(), {"breakout-adaptive-cpu-share", "breakout-fixed-cpu-share"}
        for f in (MINI, AIR4, AIR3):
            self.assertTrue(gone.isdisjoint({r["id"] for r in director.queue(lab, f)[0]} | {r["id"] for r, _ in director.queue(lab, f)[1]}))
        for hid in gone:
            self.assertEqual([lab.standing(hid, s) for s in ev.TARGETS], ["withdrawn"] * 3)
        lab.add("status", hypothesis="dot-compensated", site="mac-mini-m4", status="verified")
        lab.add("status", hypothesis="dot-compensated", site="macbook-air-m3", status="blocked")
        self.assertEqual(cli.main(["--state", str(lab.state), "withdraw", "dot-compensated", "not worth it"]), 0)
        self.assertEqual([self.lab().standing("dot-compensated", s) for s in ev.TARGETS], ["verified", "withdrawn", "withdrawn"])
        with open(os.devnull, "w") as f, contextlib.redirect_stderr(f):
            self.assertEqual(cli.main(["--state", str(lab.state), "withdraw", "dot-compensated", "again"]), 3)

    def test_a_control_on_one_mac_vouches_for_no_other(self):
        from unittest.mock import patch

        lab = self.lab()
        with patch.object(ev, "require_lock", return_value="lock"):
            lab.add("control", evaluator="lock", host=MINI, passed=True, numbers={}, margin=0.03)
            self.assertEqual([director.trusted_here(lab, f) for f in (MINI, AIR4, AIR3)], [True, False, False])

    def test_machine_time_counts_where_it_was_used(self):
        lab = self.shipped()
        row = lab.one("select * from hypotheses where id='event-spin-beats-wait'")
        fresh = director.priority(lab, row, "macbook-air-m3")["score"]
        lab.add("spend", agent=row["agent"], resource="machine_minutes", amount=60, why="x", site="mac-mini-m4")
        self.assertAlmostEqual(director.priority(lab, row, "mac-mini-m4")["score"], fresh / 2)
        self.assertAlmostEqual(director.priority(lab, row, "macbook-air-m3")["score"], fresh)

    def test_a_mac_does_not_get_a_second_error_budget_under_a_new_name(self):
        lab = self.lab()
        old = ev.untargeted(MINI)
        self.assertEqual(old, "macos-arm64-mac16-10-apple-m4")
        lab.add("frozen", plan={"id": "E0001-x", "hypothesis": "x", "stage": "confirm", "site": old, "target": False, "evaluator": "e", "alpha": 0.01, "commitment": "c", "sources": {}})
        with self.assertRaisesRegex(ev.Refuse, "under its earlier name, " + old):
            director.run(lab, "x", director.Budget(lab, {}), MINI, say=quiet)
        director.one_name(lab, AIR4)  # another Mac may use this record

    def test_every_target_keeps_its_own_benchmarks(self):
        lab = self.shipped()
        point = {"label": "p", "low": 1, "high": 9, "contaminated": False}
        for f, value in ((ev.facts() if not ev.MAC else mac("Mac14,2", "Apple M2"), 1.0), (AIR3, 3.0), (MINI, 4.0), (MINI, 5.0)):
            lab.add("suite", name="cpu-memory", title="CPU read", unit="GB/s", host=f, evaluator="e", points=[{**point, "value": value}], skipped=None)
        self.assertEqual([(report.suite_title(e), e["points"][0]["value"]) for e in report.latest_suites(lab)], [("CPU read, Mac mini with M4", 5.0), ("CPU read, MacBook Air with M3", 3.0)])

    def test_the_hardware_file_names_the_same_macs(self):
        import ledger

        data = json.loads((LAB / "HARDWARE_CAPABILITIES.json").read_text())
        self.assertEqual({k: (t["name"], t["chip"], tuple(t["model_identifiers"])) for k, t in data["targets"].items()}, {k: (t["name"], t["chip"], t["models"]) for k, t in ev.TARGETS.items()})
        self.assertEqual(list(data["measured_on_targets"]), list(ev.TARGETS))
        for f in data["facts"]:
            self.assertLessEqual(set(f["targets"]), set(ev.TARGETS), f["name"])
            if (f["source"] or {}).get("kind") == "repository":
                self.assertEqual(ledger.check_evidence({**f["source"], "kind": "artifact"}, campaign.ROOT), [], f["name"])


@unittest.skipUnless(shutil.which("clang") and (shutil.which("bwrap") or ev.MAC), "needs clang and a sandbox")
class Director(Case):
    def setUp(self):
        super().setUp()
        self.addCleanup(setattr, ev, "FOREIGN_CPU", ev.FOREIGN_CPU)
        self.addCleanup(setattr, director, "VERIFIER", director.VERIFIER)
        ev.FOREIGN_CPU = 9.0  # tests may run beside other work. The rule itself is tested in Cheats
        director.VERIFIER = [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(LAB)!r}); import evaluator; evaluator.FOREIGN_CPU = 9.0; import verifier; sys.exit(verifier.main())"]

    def small(self, lab, name="gemm-wide-vectors", trusted=True, **accept):
        """A registered hypothesis that runs in a second and is true on any machine: its baseline does the
        whole product twice. That baseline has to be `verified` first, as an earlier candidate would be."""
        pack = self.folder / "pack"
        for hid, source in (("slow", HERE / "cheats/slow_twice.c"), (name, LAB / f"candidates/{name}/kernel.c")):
            (pack / f"candidates/{hid}").mkdir(parents=True, exist_ok=True)
            shutil.copy(source, pack / f"candidates/{hid}/kernel.c")
        spec = json.loads((LAB / f"hypotheses/{name}.json").read_text())
        spec["experiment"]["workload"]["pool"] = 8
        spec["scope"]["platforms"] = ["macos-arm64", "linux-x86_64"]
        slow = {**spec, "id": "slow", "experiment": {**spec["experiment"], "candidate": "candidates/slow/kernel.c"}}
        hy.register(slow, lab, base=pack)
        if trusted:
            lab.add("status", hypothesis="slow", site=ev.site(ev.facts()), status="verified")
        spec["accept"] |= {"launches": 8, "blocks": 3, "sustained_pairs": 0} | accept
        spec["experiment"]["baseline"] = "candidates/slow/kernel.c"
        hy.register(spec, lab, base=pack)
        return spec["id"]

    def test_the_lock_is_current(self):
        ev.require_lock()

    def test_a_changed_evaluator_stops_everything(self):
        lock = self.folder / "lock"
        lock.write_text(ev.LOCK.read_text().replace(json.loads(ev.LOCK.read_text())["files"]["lab/rules.py"], "0" * 64).replace(json.loads(ev.LOCK.read_text())["hash"], "0" * 64))
        old, ev.LOCK = ev.LOCK, lock
        self.addCleanup(setattr, ev, "LOCK", old)
        lab = self.lab()
        with self.assertRaisesRegex(ev.Refuse, "lab/rules.py"):
            director.run(lab, self.small(lab), director.Budget(lab, {}), say=quiet)
        self.assertEqual(lab.journal.of("frozen"), [])

    def test_from_hypothesis_to_record(self):
        lab = self.lab()
        director.seed_agents(lab)
        hid = self.small(lab, min_speedup=1.2)  # the truth is near 2 or above
        result = director.run(lab, hid, director.Budget(lab, {}), say=quiet)
        self.assertEqual(result["status"], "verified", result)
        site = ev.site(ev.facts())
        self.assertEqual(lab.standing(hid, site), "verified")
        for other in ev.TARGETS:
            self.assertEqual(lab.standing(hid, other), "verified" if other == site else "registered")
        plan, verdict = lab.journal.of("frozen")[0]["plan"], lab.journal.of("verdict")[0]
        self.assertEqual(digest(bytes.fromhex(verdict["secret"])), plan["commitment"])
        self.assertLess(lab.journal.of("frozen")[0]["n"], lab.journal.of("run")[0]["n"])
        self.assertEqual(lab.check(), [])
        self.assertIn(f"`{hid}` verified on {site}", director.brief(lab, plan["agent"]))
        with self.assertRaisesRegex(ev.Refuse, "already verified"):
            director.run(lab, hid, director.Budget(lab, {}), say=quiet)

        report.OUT, old = self.folder, report.OUT
        self.addCleanup(setattr, report, "OUT", old)
        shutil.copy(LAB / "HARDWARE_CAPABILITIES.json", self.folder)
        pages = []
        for _ in range(2):
            with open(os.devnull, "w") as f, __import__("contextlib").redirect_stdout(f):
                report.build(lab)
            pages.append([(self.folder / n).read_text() for n in ("VERIFIED_DISCOVERIES.md", "NEGATIVE_RESULTS.md", "REPRODUCIBILITY_REPORT.md", "dashboard.html")])
        self.assertEqual(pages[0], pages[1])
        self.assertIn(plan["id"], pages[0][0])

        file = self.folder / "b.tar.gz"
        with open(os.devnull, "w") as f, __import__("contextlib").redirect_stdout(f), __import__("contextlib").redirect_stderr(f):
            report.bundle(lab, plan["id"], file)
            self.assertEqual(report.check_bundle(file), 0)
            t = self.folder / "open"
            shutil.unpack_archive(file, t, filter="data")
            rows = t / plan["id"] / "rows.json"
            rows.write_text(rows.read_text().replace("1", "2", 1))
            shutil.make_archive(str(self.folder / "bad"), "gztar", t, plan["id"])
            self.assertEqual(report.check_bundle(self.folder / "bad.tar.gz"), 1)

    def test_two_targets_with_one_chip_test_and_report_apart(self):
        """Real experiments on this machine, filed as if a mini and then an Air had run them."""
        lab = self.lab()
        hid = self.small(lab, min_speedup=1.2, trusted=False)
        for n, f in enumerate((MINI, AIR4), 1):
            site = ev.site(f)
            self.assertIn("not verified on this kind of machine", director.run(lab, hid, director.Budget(lab, {}), f, say=quiet)["reason"])
            lab.add("status", hypothesis="slow", site=site, status="verified")
            self.assertEqual(director.run(lab, hid, director.Budget(lab, {}), f, say=quiet)["status"], "verified")
            self.assertEqual([lab.standing(hid, s) == "verified" for s in ev.TARGETS], [True, n == 2, False])
        plans = [e["plan"] for e in lab.journal.of("frozen")]
        self.assertEqual([(p["site"], p["target"], p["test_index"], p["alpha"]) for p in plans], [("mac-mini-m4", True, 1, rules.test_level(1, 0)), ("macbook-air-m4", True, 1, rules.test_level(1, 0))])
        self.assertEqual({e["site"] for e in lab.journal.of("spend")}, {"mac-mini-m4", "macbook-air-m4"})
        self.assertEqual(lab.check(), [])

        rows = report.record(lab)
        parts = dict(x.split("\n", 1) for x in report.discoveries(lab, rows).split("\n## ")[1:])
        for title, inside in (("On a Mac mini with M4", plans[0]["id"]), ("On a MacBook Air with M4", plans[1]["id"]), ("On a MacBook Air with M3", "No experiment has run on it yet"), ("On other machines", "None.")):
            self.assertIn(inside, parts[title])
            self.assertEqual(sum(p["id"] in parts[title] for p in plans), int(inside.startswith("E0")))
            self.assertNotIn("not evidence about Apple silicon", parts[title])
        self.assertIn(f"`{hid}`: ", report.negatives(lab, rows))
        self.assertIn("Undecided on: MacBook Air with M3.", report.negatives(lab, rows))
        html = report.dashboard(lab, rows)
        for tile in ("<b>2</b><span>verified, Mac mini with M4", "<b>2</b><span>verified, MacBook Air with M4", "<b>0</b><span>verified, MacBook Air with M3"):
            self.assertIn(tile, html)  # two each, with the slow baseline
        for shown in ("<p><b>Mac mini with M4</b></p>", "<p><b>MacBook Air with M4</b></p>"):
            self.assertIn(shown, html)
        self.assertNotIn("No experiment has run on a target Mac", html)
        self.assertIn("**Not run yet on:** MacBook Air with M3.", report.reproducibility(lab, rows))

    def test_an_interrupted_experiment_continues_with_the_same_seed(self):
        lab, count = self.lab(), 0
        hid, launch = self.small(lab, min_speedup=1.2), ev.Bench.launch

        def stop_at_three(bench, secret, index):
            nonlocal count
            count += 1
            if count == 4:
                raise KeyboardInterrupt
            return launch(bench, secret, index)

        ev.Bench.launch = stop_at_three
        self.addCleanup(setattr, ev.Bench, "launch", launch)
        with self.assertRaises(KeyboardInterrupt):
            director.run(lab, hid, director.Budget(lab, {}), say=quiet)
        self.assertEqual(len(lab.journal.of("run")), 3)
        ev.Bench.launch = launch
        again = self.lab()
        self.assertEqual(director.run(again, hid, director.Budget(again, {}), say=quiet)["status"], "verified")
        self.assertEqual(len(again.journal.of("frozen")), 1)
        self.assertEqual([e["launch"] for e in again.journal.of("run")], list(range(8)))

    def test_a_stop_before_verification_resumes_there(self):
        lab, old = self.lab(), director.verify
        hid = self.small(lab, min_speedup=1.2)
        self.addCleanup(setattr, director, "verify", old)

        def stop(*_):
            raise KeyboardInterrupt

        director.verify = stop
        with self.assertRaises(KeyboardInterrupt):
            director.run(lab, hid, director.Budget(lab, {}), say=quiet)
        director.verify = old
        self.assertEqual(director.run(lab, hid, director.Budget(lab, {}), say=quiet)["status"], "verified")
        self.assertEqual((len(lab.journal.of("frozen")), len(lab.journal.of("verdict")), len(lab.journal.of("run"))), (1, 1, 8))

    def test_a_verdict_is_repeated_only_with_a_new_evaluator(self):
        lab, site = self.lab(), ev.site(ev.facts())
        hid = self.small(lab, min_speedup=1.2)
        director.run(lab, hid, director.Budget(lab, {}), say=quiet)
        with self.assertRaisesRegex(ev.Refuse, "decided with this evaluator"):
            director.again(lab, hid, "I want another answer")
        old = json.loads(lab.journal.path.read_text().splitlines()[lab.journal.of("frozen")[0]["n"]])["plan"]["evaluator"]
        self.addCleanup(setattr, ev, "require_lock", ev.require_lock)
        ev.require_lock = lambda: "a newer one"
        director.again(lab, hid, "the evaluator changed")
        self.assertEqual(lab.standing(hid, site), "registered")
        ev.require_lock = lambda: old
        self.assertEqual(director.run(lab, hid, director.Budget(lab, {}), say=quiet)["status"], "verified")
        plans = [e["plan"] for e in lab.journal.of("frozen")]
        self.assertEqual([p["test_index"] for p in plans], [1, 2])
        self.assertEqual(len(lab.journal.of("run")), 16)

    def test_an_unproven_baseline_is_not_used(self):
        lab = self.lab()
        result = director.run(lab, self.small(lab, trusted=False), director.Budget(lab, {}), say=quiet)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("not verified on this kind of machine", result["reason"])

    def test_the_same_machine_code_is_judged_once(self):
        lab = self.lab()
        director.run(lab, self.small(lab, min_speedup=1.2), director.Budget(lab, {}), say=quiet)
        pack = self.folder / "pack"
        spec = json.loads(lab.one("select spec from hypotheses where id='gemm-wide-vectors'")["spec"])
        spec["id"], spec["experiment"]["candidate"] = "again", "candidates/again/kernel.c"
        (pack / "candidates/again").mkdir()
        (pack / "candidates/again/kernel.c").write_text((LAB / "candidates/gemm-wide-vectors/kernel.c").read_text().replace("COLS", "WIDTH"))
        hy.register(spec, lab, base=pack)
        result = director.run(lab, "again", director.Budget(lab, {}), say=quiet)
        self.assertEqual(result["status"], "invalid")
        self.assertIn("same machine code as in E0001", result["reason"])

    def test_one_broken_experiment_does_not_end_the_campaign(self):
        lab, old = self.lab(), director.run
        self.small(lab)
        lab.add("control", evaluator=ev.require_lock(), host=ev.facts(), passed=True, numbers={}, margin=0.03)
        self.addCleanup(setattr, director, "run", old)

        def broken(*_):
            raise ZeroDivisionError("planted")

        director.run = broken
        for _ in range(director.CRASHES):
            director.run_campaign(lab, {"hours": 0.2, "min_free_disk_mb": 0}, ["gemm-wide-vectors"], say=quiet)
        self.assertEqual(len(lab.journal.of("session_end")), director.CRASHES)
        row = lab.one("select * from hypotheses where id='gemm-wide-vectors'")
        self.assertIn("ZeroDivisionError: planted", director.why_blocked(lab, row, ev.facts()))

    def test_a_baseline_that_fails_in_the_repeat_settles_nothing(self):
        lab = self.lab()
        hid = self.small(lab, min_speedup=1.2)
        director.VERIFIER = [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(LAB)!r}); import evaluator as ev, verifier\ndef f(*a): raise ev.Fault('baseline', 'planted')\nverifier.measure = f; sys.exit(verifier.main())"]
        with self.assertRaisesRegex(ev.Refuse, "settles nothing"):
            director.run(lab, hid, director.Budget(lab, {}), say=quiet)
        self.assertEqual(lab.standing(hid, ev.site(ev.facts())), "running")

    def test_the_verifier_catches_a_false_verdict(self):
        lab = self.lab()
        hid = self.small(lab, min_speedup=20.0)
        self.assertEqual(director.run(lab, hid, director.Budget(lab, {}), say=quiet)["status"], "refuted")
        plan, verdict = lab.journal.of("frozen")[0]["plan"], lab.journal.of("verdict")[0]
        rows = director.rows_of(lab, plan["id"])
        self.assertEqual(verifier.audit(plan, rows, verdict), [])
        self.assertTrue(any("raw rows give" in x for x in verifier.audit(plan, rows, {**verdict, "verdict": "supported"})))
        self.assertTrue(any("commitment" in x for x in verifier.audit(plan, rows, {**verdict, "secret": "00" * 32})))
        self.assertTrue(any("missing" in x for x in verifier.audit(plan, rows[1:], verdict)))

    def test_an_invalid_candidate_says_nothing_about_the_claim(self):
        lab = self.lab()
        hid = self.small(lab)
        with lab.db:
            pass
        real = ev.scan_object
        ev.scan_object = lambda path: ["owns writable data: x"]
        self.addCleanup(setattr, ev, "scan_object", real)
        self.assertEqual(director.run(lab, hid, director.Budget(lab, {}), say=quiet)["status"], "invalid")
        self.assertEqual(lab.journal.of("verdict"), [])

    def test_leases(self):
        lab = self.lab()
        with director.lease(lab, "machine", "one"):
            with self.assertRaisesRegex(ev.Refuse, "leased by one"), director.lease(lab, "machine", "two"):
                pass
        code = (f"import sys,os,signal;sys.path[:0]=[{str(LAB)!r}];import director;from record import Lab;from pathlib import Path\n"
                f"with director.lease(Lab(Path({str(lab.state)!r})),'machine','doomed'): os.kill(os.getpid(), signal.SIGKILL)")
        self.assertEqual(subprocess.run([sys.executable, "-c", code]).returncode, -signal.SIGKILL)
        with director.lease(lab, "machine", "three"):
            pass
        self.assertIn("doomed died", [e["reason"] for e in lab.journal.of("lease_end")])
        self.assertEqual(lab.rows("select * from leases where released=0"), [])

    def test_budgets(self):
        lab = self.lab()
        with self.assertRaisesRegex(director.OverBudget, "time"):
            director.Budget(lab, {"hours": 0}).check()
        with self.assertRaisesRegex(director.OverBudget, "disk is nearly full"):
            director.Budget(lab, {"min_free_disk_mb": 1e12}).check()
        b = director.Budget(lab, {"tokens": 100})
        lab.add("spend", agent="mtl-fusion", resource="tokens", amount=101, why="x")
        with self.assertRaisesRegex(director.OverBudget, "tokens"):
            b.check()

    def test_calibration_moves_with_the_record(self):
        lab = self.lab()
        hid = self.small(lab, trusted=False)
        agent, before = "cmp-llvm", director.priority(lab, lab.one("select * from hypotheses where id=?", hid))["p"]
        for i in range(4):
            spec = json.loads((LAB / "hypotheses/gemm-wide-vectors.json").read_text())
            lab.add("registered", spec={**spec, "id": f"old-{i}", "confidence": 0.9}, sources={}, version=str(i), fingerprint=str(i), division="compiler", accept={})
            lab.add("status", hypothesis=f"old-{i}", site="x", status="refuted")
        self.assertAlmostEqual(director.calibration(lab, agent)["brier"], 0.81)
        self.assertLess(director.priority(lab, lab.one("select * from hypotheses where id=?", hid))["p"], before)


class Hypotheses(Case):
    def spec(self):
        return json.loads((LAB / "hypotheses/gemm-wide-vectors.json").read_text())

    def test_every_shipped_hypothesis_is_valid(self):
        lab = self.lab()
        for path in (LAB / "hypotheses").glob("*.json"):
            self.assertEqual(hy.check(json.loads(path.read_text()), lab), [], path.name)

    def test_what_is_refused(self):
        lab = self.lab()
        for change, why in ((lambda s: s.pop("falsified_if"), "missing falsified_if"), (lambda s: s.update(falsified_if="It will be obvious when this fails."), "falsified_if does not match"),
                            (lambda s: s["evidence"][0].update(quote="this text is nowhere in the file"), "quote not found"), (lambda s: s.update(agent="nobody"), "not in AGENT_REGISTRY"),
                            (lambda s: s["experiment"].update(candidate="../../evil.c"), "no such file"), (lambda s: s["accept"].update(launches=2), "out of range"),
                            (lambda s: s.update(extra=1), "unknown field"), (lambda s: s["experiment"].update(note="x"), "unknown field note"), (lambda s: s["accept"].update(max_error=1e29), "may not exceed k"),
                            (lambda s: s["accept"].update(min_speedup=0.5), "out of range"), (lambda s: s["accept"].update(max_error_ratio=9), "out of range"), (lambda s: s["accept"].update(sustained_s=0), "sustained_s"),
                            (lambda s: s["experiment"].update(clock="gpu_ns"), "GPU clock"), (lambda s: s["experiment"]["workload"].update(n=10**6), "out of range"), (lambda s: s["experiment"].update(candidate="candidates/gemm-fixed-shape/kernel.c"), "must be in candidates/")):
            s = self.spec()
            change(s)
            self.assertIn(why, " ".join(hy.check(s, lab)))

    def test_unequal_work_is_refused(self):
        s = json.loads((LAB / "hypotheses/cpu-read-in-cache.json").read_text())
        s["experiment"]["arms"]["candidate"] = s["experiment"]["arms"]["candidate"].replace("passes=1024", "passes=102")
        self.assertIn("does not move expected_work", hy.check(s, self.lab())[0])

    def test_a_comment_does_not_make_a_new_question(self):
        lab, s = self.lab(), self.spec()
        hy.register(s, lab)
        lab.add("status", hypothesis=s["id"], site="here", status="refuted")
        pack = self.folder / "candidates/renamed"
        pack.mkdir(parents=True)
        (pack / "kernel.c").write_text("// new\n" + (LAB / "candidates/gemm-wide-vectors/kernel.c").read_text())
        s = {**s, "id": "renamed", "experiment": {**s["experiment"], "candidate": "candidates/renamed/kernel.c"}}
        self.assertIn("already tested this", hy.check(s, lab, base=self.folder)[0])

    def test_a_settled_question_is_not_asked_again(self):
        lab, s = self.lab(), self.spec()
        hy.register(s, lab)
        lab.add("status", hypothesis=s["id"], site="here", status="refuted")
        changed = self.spec()
        changed["accept"]["min_speedup"] = 1.01
        self.assertIn("already refuted", hy.check(changed, lab)[0])

    def test_schema_checker_agrees_with_jsonschema(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema is not installed")
        real = jsonschema.Draft202012Validator(hy.SCHEMA)
        rng = random.Random(4)
        for _ in range(300):
            s = self.spec()
            for _ in range(rng.randrange(3)):
                k = rng.choice(list(s) or ["x"])
                s[k] = rng.choice([None, 5, "x", [], {}, True, s[k]]) if rng.random() < 0.7 else s.pop(k)
            self.assertEqual(not hy.matches(s, hy.SCHEMA), real.is_valid(s), s)

    def test_thirty_two_agents(self):
        agents = hy.agents()
        self.assertEqual((len(agents), len({a["division"] for a in agents.values()})), (32, 8))
        for a in agents.values():
            self.assertTrue(a["questions"])
            for path in a["reads"]:
                self.assertTrue((campaign.ROOT / path).is_file(), path)


class Engines(Case):
    """Adapters against stand-ins."""

    def population(self, body):
        engine = self.folder / "metalpuffer"
        engine.write_text(f"#!{sys.executable}\nimport json,sys\na=sys.argv\nv=lambda k:int(a[a.index(k)+1])\nn,s,t=v('--learners'),v('--seed'),v('--steps-per-learner')\n{body}\n")
        engine.chmod(0o755)
        p = adapters.Population.__new__(adapters.Population)
        p.tree, p.kernel = self.folder, False
        p.x = {"task": 1, "learners": 10, "steps": 1000, "arms": {"baseline": [4, 4, 2], "candidate": [8, 2]}}
        p.flags = lambda seed, count: ["--learners", str(count), "--seed", str(seed), "--steps-per-learner", "1000"]
        return p

    GOOD = "for i in range(n): print(json.dumps(dict(type='policy',seed=s+i,steps=t,weight_digest=str(s+i),eval_digest='e',eval_success=1)))\nprint(json.dumps(dict(type='summary',faults=0,training_decisions=n*t)))"

    def test_a_split_population_must_match_policy_by_policy(self):
        row = self.population(self.GOOD).launch(SECRET, 0)
        self.assertIsNone(row["fault"])
        self.assertEqual(row["success"], {"baseline": 1.0, "candidate": 1.0})
        row = self.population(self.GOOD.replace("weight_digest=str(s+i)", "weight_digest=str(s+i+n)")).launch(SECRET, 0)
        self.assertRegex(row["fault"], "changed [0-9]+ policies")

    def test_missing_work_is_a_fault(self):
        with self.assertRaisesRegex(ev.Refuse, "baseline"):
            self.population(self.GOOD.replace("training_decisions=n*t", "training_decisions=n*t-1")).launch(SECRET, 0)

    def test_a_simulated_campaign_cannot_become_a_result(self):
        import test_metalswarm as old

        lab, slug, hid = self.lab(), "mingru-cpu-share-in-short-recipe", "breakout-adaptive-cpu-share"
        hy.register(json.loads((LAB / f"hypotheses/{hid}.json").read_text()), lab)
        old_lock, campaign.Campaign.lock = campaign.Campaign.lock, lambda *a, **k: None
        self.addCleanup(setattr, campaign.Campaign, "lock", old_lock)
        for host, want in ((old.FAKE, "disputed"), (old.MAC, "verified")):
            folder = self.folder / want
            short = dict(cooldown_s=0, rest_s=0, aa_pairs=8, screen_pairs=6, confirm_pairs=24, cold_pairs=4, min_free_gb=0)
            campaign.create(folder, campaign.make_plan(host, [slug], **short))
            with open(os.devnull, "w") as f, __import__("contextlib").redirect_stdout(f):
                campaign.Campaign(folder, old.Machine(folder, gain=0.06)).run()
            facts = {**ev.facts(), "chip": want}  # a different kind of machine for each
            done = adapters.import_campaign(lab, folder, {slug: hid}, facts, director.set_status, quiet)
            self.assertEqual(done[hid]["status"], want)

    def test_a_new_campaign_starts_after_every_used_seed(self):
        first = campaign.fresh_seed(self.folder)
        used = self.folder / "one"
        used.mkdir()
        campaign.Log(used / "events.jsonl").add("pair", seed=first + 40)
        self.assertEqual(campaign.fresh_seed(self.folder), first + 41)


class Researchers(Case):
    def session(self, writes: dict[str, str]):
        """Run think() with a stand-in for the claude command that writes the given files."""
        tool = self.folder / "bin/claude"
        tool.parent.mkdir(exist_ok=True)
        tool.write_text(f"#!{sys.executable}\nimport json,sys,pathlib\np=sys.stdin.read()\nassert 'Open questions' in p and 'Bash' in sys.argv\n"
                        f"for k,v in {writes!r}.items():\n    f=pathlib.Path(k); f.parent.mkdir(parents=True,exist_ok=True); f.write_text(v)\n"
                        "print(json.dumps(dict(usage=dict(input_tokens=1000,output_tokens=50),total_cost_usd=0.01,is_error=False)))\n")
        tool.chmod(0o755)
        old, os.environ["PATH"] = os.environ["PATH"], f"{tool.parent}:{os.environ['PATH']}"
        self.addCleanup(os.environ.__setitem__, "PATH", old)
        lab = self.lab()
        director.seed_agents(lab)
        with open(os.devnull, "w") as f, __import__("contextlib").redirect_stdout(f):
            researcher.think(lab, "mtl-fusion", 0.1)
        return lab

    def test_notes_and_spending_are_kept(self):
        lab = self.session({f"{researcher.AREA}/inbox/mtl-fusion.json": json.dumps({"hypotheses": [{"id": "x", "agent": "mtl-fusion"}], "notes": [{"kind": "finding", "text": "Learned something."}]})})
        self.assertIn("Learned something.", director.brief(lab, "mtl-fusion"))
        self.assertEqual(lab.one("select sum(amount) as a from spend where resource='tokens'")["a"], 1050)
        self.assertIn("x", lab.journal.of("agent_session")[0]["result"]["refused"])

    def test_one_file_outside_its_area_discards_the_session(self):
        lab = self.session({f"{researcher.AREA}/inbox/mtl-fusion.json": json.dumps({"notes": [{"kind": "finding", "text": "Trust me."}]}), f"{researcher.AREA}/rules.py": "LEVEL = 1"})
        self.assertIn("rules.py", lab.journal.of("agent_session")[0]["result"]["discarded"][0])
        self.assertNotIn("Trust me.", director.brief(lab, "mtl-fusion"))


@unittest.skipUnless(shutil.which("clang-20") and shutil.which("qemu-aarch64-static") and shutil.which("aarch64-linux-gnu-gcc"), "needs clang 20, QEMU and an arm64 C library")
class Emulated(Case):
    def test_the_sme_kernel_is_correct_at_512_bits(self):
        """Correctness only. An emulator says nothing about speed."""
        main = self.folder / "main.c"
        main.write_text('#include <stdio.h>\n#include "lab_kernel.h"\n#include "reference.c"\nlong __arm_get_current_vg(void) { return 0; }\nvoid __arm_tpidr2_save(void) {}\n'
                        "static float A[4 * 16 * 118], B[118 * 32], C[4 * 16 * 32];\nint main(void) { ref_fill(7, A, 4 * 16 * 118); ref_fill(8, B, 118 * 32);\n"
                        "for (int i = 0; i < 4; ++i) lab_gemm(A + i * 16 * 118, B, C + i * 16 * 32);\ndouble worst = 0, sum = 0; const long calls[] = {0, 1, 2, 3}; ref_gemm(A, B, C, calls, 4, 4, 16, 118, 32, &worst, &sum); printf(\"%g\\n\", worst); }\n")
        shape = ["-DLAB_M=16", "-DLAB_K=118", "-DLAB_N=32", "-I", str(LAB / "programs")]
        build = ["clang-20", "--target=aarch64-linux-gnu", "-O2", "-fno-asynchronous-unwind-tables", *shape]
        subprocess.run([*build, "-c", str(LAB / "candidates/gemm-sme-outer/kernel.c"), "-o", str(self.folder / "k.o")], check=True, capture_output=True)
        subprocess.run([*build, "-static", str(main), str(self.folder / "k.o"), "-lm", "-o", str(self.folder / "t")], check=True, capture_output=True)
        out = subprocess.run(["qemu-aarch64-static", "-cpu", "max,sme512=on", str(self.folder / "t")], capture_output=True, text=True, check=True).stdout
        self.assertLess(float(out), 118)
        self.assertGreater(float(out), 0)


if __name__ == "__main__":
    unittest.main()
