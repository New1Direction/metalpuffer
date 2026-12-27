#!/usr/bin/env python3
"""Tests for the shared ledger, seed registry, machine lock and run recovery. No GPU needed.

    python3 -m unittest discover -s bench/substrate -v
"""
import fcntl
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import machine
import runs
import seeds
from ledger import Broken, Ledger


def add_many(folder, worker, count):
    ledger = Ledger(folder)
    for i in range(count):
        ledger.append("note", dict(worker=worker, i=i))


def claim_same(folder, purpose, answers):
    try:
        seeds.claim(Ledger(folder), 4_000_000_001, 100, purpose, scan=lambda first, count: [])
        answers.put("claimed")
    except seeds.Taken:
        answers.put("taken")


def git(folder, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=folder, check=True,
                   capture_output=True)


class Folder(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.ledger = Ledger(self.folder/"live")


class LedgerTest(Folder):
    def test_entries_form_one_chain(self):
        for i in range(3):
            self.ledger.append("note", dict(i=i))
        found = self.ledger.entries()
        self.assertEqual([e["seq"] for e in found], [0, 1, 2])
        self.assertEqual([e["previous"] for e in found[1:]], [e["hash"] for e in found[:-1]])

    def test_edited_entry_is_detected(self):
        for i in range(3):
            self.ledger.append("note", dict(wins=90+i))
        text = self.ledger.file.read_text()
        self.ledger.file.write_text(text.replace('"wins":91', '"wins":99'))
        with self.assertRaisesRegex(Broken, "entry 1"):
            self.ledger.entries()

    def test_removed_entry_is_detected(self):
        for i in range(3):
            self.ledger.append("note", dict(i=i))
        lines = self.ledger.file.read_text().splitlines(keepends=True)
        self.ledger.file.write_text(lines[0]+lines[2])
        with self.assertRaises(Broken):
            self.ledger.entries()

    def test_append_refuses_a_broken_ledger(self):
        self.ledger.append("note", dict(i=0))
        self.ledger.file.write_text(self.ledger.file.read_text().replace('"i":0', '"i":7'))
        with self.assertRaises(Broken):
            self.ledger.append("note", dict(i=1))

    def test_half_written_last_line_is_kept_as_an_entry(self):
        self.ledger.append("note", dict(i=0))
        with self.ledger.file.open("a") as f:
            f.write('{"seq":1,"ki')
        with self.assertRaisesRegex(Broken, "half-written"):
            self.ledger.entries()
        self.ledger.append("note", dict(i=1))
        self.assertEqual([e["kind"] for e in self.ledger.entries()], ["note", "torn", "note"])
        self.assertEqual(self.ledger.entries()[1]["data"]["text"], '{"seq":1,"ki')

    def test_processes_do_not_lose_or_reorder_entries(self):
        context = multiprocessing.get_context("spawn")
        workers = [context.Process(target=add_many, args=(self.folder/"live", w, 25)) for w in range(4)]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        found = self.ledger.entries()
        self.assertEqual(len(found), 100)
        for w in range(4):
            self.assertEqual([e["data"]["i"] for e in found if e["data"]["worker"] == w], list(range(25)))


class PublishTest(Folder):
    def setUp(self):
        super().setUp()
        self.repo = self.folder/"repo"
        self.repo.mkdir()
        git(self.repo, "init", "-q")
        self.copy = self.repo/"ledger.jsonl"

    def commit(self):
        self.ledger.publish(self.copy)
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", "ledger")

    def rewrite(self, wins):
        """Forge a whole new valid chain, which a chain check alone cannot notice."""
        self.ledger.file.unlink()
        self.ledger.append("note", dict(wins=wins))

    def test_committed_copies_match_the_live_ledger(self):
        self.ledger.append("note", dict(wins=90))
        self.commit()
        self.ledger.append("note", dict(wins=91))
        self.commit()
        self.assertEqual(self.ledger.check(self.copy), 2)

    def test_a_forged_chain_is_caught_by_git(self):
        self.ledger.append("note", dict(wins=90))
        self.commit()
        self.rewrite(99)
        self.assertEqual(len(self.ledger.entries()), 1)
        with self.assertRaisesRegex(Broken, "commit"):
            self.ledger.check(self.copy)

    def test_publish_never_replaces_a_different_history(self):
        self.ledger.append("note", dict(wins=90))
        self.commit()
        self.rewrite(99)
        with self.assertRaises(Broken):
            self.ledger.publish(self.copy)

    def test_a_new_clone_continues_from_the_committed_copy(self):
        self.ledger.append("note", dict(wins=90))
        self.commit()
        other = Ledger(self.folder/"other", start=self.copy)
        other.append("note", dict(wins=91))
        self.assertEqual([e["data"]["wins"] for e in other.entries()], [90, 91])


class SeedTest(Folder):
    def claim(self, first, count, found=()):
        return seeds.claim(self.ledger, first, count, "test", scan=lambda *_: list(found))

    def test_overlapping_blocks_are_refused(self):
        self.claim(4_000_000_001, 100)
        for first, count in ((4_000_000_001, 1), (4_000_000_100, 5), (3_999_999_990, 12), (3_999_999_000, 9_000)):
            with self.subTest(first=first), self.assertRaises(seeds.Taken):
                self.claim(first, count)
        self.claim(4_000_000_101, 100)

    def test_seeds_mentioned_in_the_repository_are_refused(self):
        with self.assertRaises(seeds.Taken):
            self.claim(4_000_000_001, 100, found=["4000000007  bench/old.json"])
        self.assertEqual(self.ledger.entries(), [])

    def test_seeds_outside_the_trainers_range_are_refused(self):
        for first, count in ((-1, 5), (0, 0), (2**32-10, 11)):
            with self.subTest(first=first), self.assertRaises(ValueError):
                self.claim(first, count)

    def test_only_one_of_several_processes_gets_a_block(self):
        context = multiprocessing.get_context("spawn")
        answers = context.Queue()
        workers = [context.Process(target=claim_same, args=(self.folder/"live", str(w), answers)) for w in range(4)]
        for w in workers:
            w.start()
        got = sorted(answers.get(timeout=30) for _ in workers)
        for w in workers:
            w.join()
        self.assertEqual(got, ["claimed", "taken", "taken", "taken"])


class MachineTest(Folder):
    def setUp(self):
        super().setUp()
        self.files = tuple(self.folder/f"{name}.lock" for name in "abc")

    def exclusive(self, trainers=()):
        return machine.exclusive(files=self.files, trainers=lambda: list(trainers))

    def test_every_older_lock_blocks_it(self):
        for file in self.files:
            with self.subTest(file=file.name), file.open("w") as other:
                fcntl.flock(other, fcntl.LOCK_EX)
                with self.assertRaisesRegex(machine.Busy, file.name), self.exclusive():
                    self.fail("entered a busy machine")

    def test_a_failed_try_releases_the_locks_it_got(self):
        with self.files[2].open("w") as other:
            fcntl.flock(other, fcntl.LOCK_EX)
            with self.assertRaises(machine.Busy), self.exclusive():
                pass
            with self.files[0].open("w") as first:
                fcntl.flock(first, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_it_holds_every_lock_and_then_releases_them(self):
        with self.exclusive():
            for file in self.files:
                with file.open("w") as other, self.assertRaises(BlockingIOError):
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with self.exclusive():
            pass

    def test_a_trainer_without_a_lock_blocks_it(self):
        with self.assertRaisesRegex(machine.Busy, "4242"), self.exclusive(trainers=[4242]):
            self.fail("entered while a trainer was running")


class RunTest(Folder):
    def run_one(self, code, timeout=30):
        return runs.launch(self.ledger, "study", "arm", [sys.executable, "-c", code], self.folder/"out",
                           timeout=timeout)

    def test_a_good_run_is_recorded_with_its_output_hash(self):
        row = self.run_one("print('hello')")
        self.assertTrue(row["ok"])
        start, end = self.ledger.entries()
        self.assertEqual((start["kind"], end["kind"], end["data"]["launch"]), ("launch", "ended", start["seq"]))
        self.assertEqual(end["data"]["sha256"], runs.sha256(Path(row["output"])))

    def test_a_crash_is_recorded_as_a_failure_and_has_no_score(self):
        row = self.run_one("import sys; sys.exit('broke')")
        self.assertFalse(row["ok"])
        self.assertIn("broke", row["reason"])
        self.assertNotIn("score", row)

    def test_the_home_folder_never_reaches_the_ledger(self):
        home, root = str(Path.home()), str(runs.ROOT)
        self.run_one(f"import sys; sys.exit('broke in {home}/x and {root}/y')")
        self.assertNotIn(home, self.ledger.file.read_text())
        self.assertIn("broke in ~/x and ./y", self.ledger.entries()[-1]["data"]["reason"])

    def test_a_timeout_is_recorded_as_a_failure(self):
        row = self.run_one("import time; time.sleep(30)", timeout=1)
        self.assertEqual((row["ok"], row["reason"]), (False, "timeout"))

    def test_a_run_cut_off_by_a_crash_is_closed_once(self):
        self.ledger.append("launch", dict(study="study", arm="arm"))
        self.assertEqual(runs.recover(self.ledger), [0])
        self.assertEqual(runs.recover(self.ledger), [])
        end = self.ledger.entries()[-1]["data"]
        self.assertEqual((end["launch"], end["ok"], end["reason"]), (0, False, "interrupted"))

    def test_a_second_run_never_overwrites_the_first(self):
        first, second = self.run_one("print(1)"), self.run_one("print(2)")
        self.assertNotEqual(first["output"], second["output"])
        self.assertEqual(Path(first["output"]).read_text(), "1\n")


if __name__ == "__main__":
    unittest.main()
