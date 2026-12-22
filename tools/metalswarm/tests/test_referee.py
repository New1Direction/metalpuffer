"""Synthetic arithmetic and corruption tests in memory or temporary directories only."""

import gzip
import json
import random
import tempfile
import unittest
from pathlib import Path

from tools.metalswarm.common import Invalid, digest, sha
from tools.metalswarm.referee import (
    adjudicate,
    agree,
    independent,
    raw_pairs,
    raw_record,
)
from tools.metalswarm.statistics import paired
from tools.metalswarm.store import schedule


class RawStatTests(unittest.TestCase):
    def test_integer_path_and_median_only(self):
        # A small speed gap fails at exactly 500 ms on the upper bound.
        # The tail of weaker policies should also veto a better overall average.
        order = schedule(100, 1100000000, 2099999999, random.Random(31))
        rows = []
        pairs = []
        for k, p in enumerate(order):
            seed = p["seed"]
            left = (801000000 + 135089 * k, 812 * 1024, digest([k]), digest([k, 1]))
            right = (
                499900001 - k if k < 55 else 500000000,
                ((805 if k < 12 else 821) * 1024) - k,
                digest([k, 2]),
                digest([k, 3]),
            )
            pairs.append((left, right))
            two = []
            for name, (ns, raw, weights, records) in zip(("baseline", "candidate"), (left, right)):
                two.append(
                    dict(
                        arm=name,
                        seed=seed,
                        score=raw / 1024,
                        wall_ms=ns / 1e6,
                        policy=weights,
                        games=records,
                        state="verified",
                        audit=True,
                        probe=True,
                    )
                )
            rows.extend(two if p["first"] == "baseline" else reversed(two))
        primary = paired(rows, order, final=True)
        second = independent(pairs)
        agree(second["comparison"], primary)
        self.assertTrue(primary["targets"]["500"]["median_only"])
        self.assertEqual(primary["bootstrap"]["upper95_ms"], 500)
        self.assertFalse(primary["speed"] or primary["quality"] or primary["passed"])
        self.assertGreater(primary["bootstrap"]["lower95_delta_points"], 0)
        self.assertEqual(primary["targets"]["500"]["joint"], 0.55)
        self.assertEqual(second["two_sided_95"]["median_ms"][1], 500)
        primary["bootstrap"]["lower95_delta_points"] += 0.01
        with self.assertRaisesRegex(Invalid, "independent estimate"):
            agree(second["comparison"], primary)
        with self.assertRaisesRegex(Invalid, "different fields"):
            agree(second["comparison"], {})
        self.assertFalse(adjudicate([], order, {"complete": False})["verified"])
        self.assertFalse(adjudicate([], order, primary)["verified"])
        with self.assertRaisesRegex(Invalid, "reused trial"):
            raw_pairs([dict(folder="one")] * 200, order)

    def test_exact_strength_never_overrides_threshold(self):
        x = (901000000, 716799, "test", "test")
        y = (299999999, 716799, "test", "test")
        receipt = independent([(x, y)] * 100)["comparison"]
        self.assertTrue(receipt["exact"] and receipt["targets"]["300"]["speed"])
        self.assertEqual(receipt["targets"]["500"]["joint"], 0)
        self.assertFalse(receipt["quality"] or receipt["passed"])

    def test_raw_corruptions(self):
        with tempfile.TemporaryDirectory() as root:
            run = Path(root) / "trial"
            audit = Path(root) / "audit"
            run.mkdir()
            audit.mkdir()
            (run / "net.mpw").write_bytes(b"isolated dummy file")
            file = run / "episodes.csv.gz"
            other = audit / "reference.csv.gz"
            seed = 1300000000
            games = b"env,episode,score,frames,steps,truncated\n" + b"".join(
                f"{k},0,56,108000,36000,1\n".encode() for k in range(1024)
            )
            file.write_bytes(gzip.compress(games))
            other.write_bytes(gzip.compress(games))
            result = dict(
                ticks=[10, 21, 500000010],
                seed=seed + 7000000,
                training_seed=seed,
                mpw_sha256=sha(run / "net.mpw"),
                episode_sha256=sha(file),
                score=56,
                launch_to_score_s=0.5,
            )
            row = dict(
                folder=root,
                seed=seed,
                eval_seed=seed + 7000000,
                wall_ms=500,
                policy=result["mpw_sha256"],
                games=digest(games),
                state="verified",
                audit=True,
                probe=True,
                arm="baseline",
                score=56,
                decisions=36000 * 1024,
                truncated=1024,
            )
            (run / "result.json").write_text(json.dumps(result))
            self.assertEqual(raw_record(row, seed, "baseline")[:2], (500000000, 56 * 1024))
            for bad in (
                {"wall_ms": 499.999999},
                {"audit": False},
                {"probe": False},
                {"arm": "candidate"},
                {"score": 700},
                {"eval_seed": seed},
                {"policy": "missing"},
                {"truncated": 0},
            ):
                with self.assertRaises(Invalid):
                    raw_record(row | bad, seed, "baseline")
            altered = games.replace(b"\n1,", b"\n0,", 1)
            other.write_bytes(gzip.compress(altered))
            with self.assertRaisesRegex(Invalid, "independent replay"):
                raw_record(row, seed, "baseline")
            file.write_bytes(other.read_bytes())
            result["episode_sha256"] = sha(file)
            (run / "result.json").write_text(json.dumps(result))
            row["games"] = digest(altered)
            with self.assertRaisesRegex(Invalid, "permuted raw game"):
                raw_record(row, seed, "baseline")
