import tempfile
import time
import unittest
from pathlib import Path

from tools.metalswarm.activity import credited_work, verify_roles
from tools.metalswarm.common import Invalid, canonical, digest, seal
from tools.metalswarm.local.interview import answer
from tools.metalswarm.research import executable_test, grounded_review, record
from tools.metalswarm.store import Journal


class ProvenanceTests(unittest.TestCase):
    """One disposable journal transaction tests bookkeeping. It never represents a live agent."""

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.j = Journal(Path(td.name).resolve(), create=True)
        self.addCleanup(self.j.close)
        self.j.register()

    def receipt(self):
        j = self.j
        model = dict(local=True, concurrency=1, communication="stdio", model="unit fixture", max_tokens=512)
        seal(j.root / "model.json", model)
        j.set("model", str(j.root / "model.json"))
        j.set("model_hash", digest(model))
        now = time.time()
        prompt = "local test fixture"
        goal = dict(observation="test receipt only")
        raw = canonical(goal)
        body_hash = digest(prompt.encode())
        with j.tx():
            number = j.db.execute(
                """INSERT INTO inference(at,agent,task,model,prompt_hash,prompt,response,
                      input_tokens,output_tokens,elapsed,state) VALUES(?,?,?,?,?,?,?,?,?,?,'completed')""",
                (now, "cpu-01", "analysis", model["model"], body_hash, prompt, raw, 4, 8, 0.5),
            ).lastrowid
            j.event(
                "cpu-01",
                "inference_started",
                dict(
                    id=number,
                    task="analysis",
                    concurrency=1,
                    submitted=now,
                    model_hash=digest(model),
                    request_sha256=body_hash,
                ),
            )
            j.event(
                "cpu-01",
                "inference_completed",
                dict(
                    id=number,
                    input_tokens=4,
                    output_tokens=8,
                    elapsed=0.5,
                    response_sha256=digest(raw.encode()),
                ),
            )
            record(j, "cpu-01", number, "analysis", goal)

    def test_counts_are_insufficient(self):
        self.assertEqual(credited_work(self.j), [])
        self.j.db.execute("UPDATE agents SET contributions=1,decisions=1 WHERE id='cpu-01'")
        with self.assertRaisesRegex(Invalid, "unearned"):
            credited_work(self.j)

    def test_changed_transcript_and_removed_inference(self):
        self.receipt()
        records = credited_work(self.j)
        self.assertEqual([r["phase"] for r in records], ["setup"])
        with self.assertRaisesRegex(Invalid, "prelaunch"):
            verify_roles(self.j, pilot=True)
        self.j.db.execute("UPDATE inference SET response='changed'")
        with self.assertRaisesRegex(Invalid, "transcript"):
            credited_work(self.j)
        self.j.db.execute("DELETE FROM inference")
        with self.assertRaisesRegex(Invalid, "credit disagree"):
            credited_work(self.j)

    def test_review_uses_signed_measurement(self):
        measured = dict(lower95_saving_ms=-23.947458, paired_seeds=10, saving_ms=7.5266255)
        grounded_review("The lower bound was −23.95 ms.", measured)
        grounded_review("Only ten pairs, the median saving was 7.53 ms.", measured)
        for text in (
            "The lower bound was 23.95 ms on 10 pairs.",
            "The lower CI was 7.53 ms.",
            "The lower bound was about 100 ms.",
        ):
            with self.assertRaisesRegex(Invalid, "signed bound"):
                grounded_review(text, measured)
        with self.assertRaisesRegex(Invalid, "signed bound"):
            grounded_review("The lower bound was 0.001 ms.", dict(lower95_saving_ms=-0.001))

    def test_field_types_and_abstentions(self):
        self.assertEqual(answer("decision", " Reject."), "reject")
        self.assertEqual(answer("decision", "Accept or reject"), "Accept or reject")
        self.assertEqual(answer("saving_ms", "17.2 ms"), 17.2)
        self.assertEqual(answer("saving_ms", "unknown"), "unknown")
        self.assertIsInstance(answer("edits", '{"workers":9,"workers":4}'), str)
        executable_test({"test": "Rebuild and check all ordered game fields."}, "integration")
        with self.assertRaises(Invalid):
            executable_test({"test": "I am not sure whether this might work."}, "integration")
        with self.assertRaises(Invalid):
            executable_test(
                {"falsifier": "The inputs would be different and the results would be different."},
                "proposal",
            )
