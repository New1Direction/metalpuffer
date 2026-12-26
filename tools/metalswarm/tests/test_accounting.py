import gzip
import struct
import tempfile
import unittest
from pathlib import Path

from tools.metalswarm.archive_metrics import lane_workload
from tools.metalswarm.bench import lockstep_rows, usage
from tools.metalswarm.common import PIN, Invalid, atomic, inventory, seal
from tools.metalswarm.report import pair_table
from tools.metalswarm.workspace import verify_release


class EvidenceAccounting(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def test_pair_export_keeps_missing_measurements(self):
        data = [
            dict(
                group_name="final",
                arm=arm,
                position=i,
                seed=2001,
                state=state,
                error="interrupted" if i == 1 else None,
            )
            for i, (arm, state) in enumerate((("candidate", "verified"), ("baseline", "failed")))
        ]
        pairs, columns = pair_table(data)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["order"], "candidate first")
        self.assertEqual(pairs[0]["baseline_error"], "interrupted")
        self.assertNotIn("saving_ms", pairs[0])
        data[1]["seed"] = 3000
        with self.assertRaises(Invalid):
            pair_table(data)

    def test_lockstep_requires_all_ordered_lanes(self):
        file = self.root / "probe.bin"
        output = [struct.pack("<5i", i, 3, 3 * (i % 4 + 1), i % 4 + 1, 0) for i in range(1024)]
        file.write_bytes(b"".join(output))
        gz = self.root / "episode.csv.gz"
        gz.write_bytes(gzip.compress(lockstep_rows(file), mtime=0))
        counts = lane_workload(gz)
        self.assertEqual(counts["active"], 2560)
        self.assertEqual(counts["padded"], 4096)
        self.assertEqual(counts["inactive_percent"], 37.5)
        file.write_bytes(b"".join(output[::-1]))
        with self.assertRaises(Invalid):
            lockstep_rows(file)
        file.write_bytes(b"".join(output[:-1]))
        with self.assertRaises(Invalid):
            lockstep_rows(file)

    def test_hashes_and_exit_codes_alone_do_not_prove_parity(self):
        root = self.root
        for name in (
            "command-1.log",
            "command-2.log",
            "baseline/short/net.mpw",
            "replay/net.mpw",
            "baseline/reference.csv.gz",
            "baseline/reference.json",
            "baseline/activation.json",
            "baseline/math.json",
        ):
            seal(root / name, b"test-only")
        atomic(root / "outcomes.json", [{"passed": True}, {"passed": True}])
        rows = inventory(root)
        seal(
            root / "proof.json",
            dict(verified=True, revision=PIN, seed=42, sha256=rows, policy=rows["replay/net.mpw"]),
        )
        with self.assertRaisesRegex(Invalid, "incomplete release proof"):
            verify_release(root, PIN)
        atomic(root / "baseline/math.json", {"changed": True})
        with self.assertRaises(Invalid):
            verify_release(root, PIN)

    def test_memory_telemetry(self):
        usage_record = dict(
            peak_child_rss_bytes=1048576,
            child_user_seconds=0.3,
            child_system_seconds=0.01,
            voluntary_switches=2,
            involuntary_switches=4,
            energy_j=None,
        )
        atomic(self.root / "usage.json", usage_record)
        self.assertEqual(usage(self.root)["peak_child_mib"], 1)
        for bad in (
            {"peak_child_rss_bytes": 0},
            {"involuntary_switches": -1},
            {"child_user_seconds": None},
        ):
            atomic(self.root / "usage.json", usage_record | bad)
            with self.assertRaises(Invalid):
                usage(self.root)
