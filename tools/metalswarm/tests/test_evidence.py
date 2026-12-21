import gzip
import random
import struct
import tempfile
import unittest
from pathlib import Path

from tools.metalswarm.common import Invalid, digest, strict_loads
from tools.metalswarm.statistics import DRAWS, paired, percentile, stage_budgets
from tools.metalswarm.store import expand, schedule
from tools.metalswarm.validate import (
    LOG_METRICS,
    RULE,
    audit_games,
    episodes,
    metrics,
    policy,
    seed_check,
)


def sheet(seed=24):
    return schedule(100, 1100000000, 2099999999, random.Random(seed))


def pairs(order, *, left=900, right=480):
    rows = []
    for seed, arm in expand(order):
        rows.append(
            dict(
                seed=seed,
                arm=arm,
                state="verified",
                audit=True,
                probe=True,
                policy=digest([seed, "policy"]),
                games=digest([seed, "games"]),
                score=810,
                wall_ms=left if arm == "baseline" else right,
            )
        )
    return rows


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)
        self.raw = [",".join(RULE["columns"])] + [f"{i},0,{i % 800},6,2,0" for i in range(1024)]

    def save(self, rows, name="games.csv.gz"):
        file = self.folder / name
        file.write_bytes(gzip.compress(("\n".join(rows) + "\n").encode(), mtime=0))
        return file

    def test_truncated_actual_score(self):
        self.raw[1] = "0,0,790,108000,36000,1"
        result = episodes(self.save(self.raw))
        self.assertEqual(result["truncated"], 1)
        self.assertEqual(result["score"], (790 + sum(i % 800 for i in range(1024))) / 1024)

    def test_omission_and_lane(self):
        for invalid in (
            self.raw[:-1],
            self.raw[:-1] + [self.raw[-2]],
            self.raw[:1] + self.raw[1:][::-1],
            self.raw + [""],
        ):
            with self.assertRaises(Invalid):
                episodes(self.save(invalid))

    def test_invalid_fields(self):
        for row in (
            "0,0,1,7,2,0",
            "0,0,865,6,2,0",
            "0,0,7,6,2,1",
            "0,1,1,6,2,0",
            "0,0,NaN,6,2,0",
            "0,0,1,0,0,0",
            "0,0,1,6,2,2",
            "0,0,-1,6,2,0",
        ):
            with self.subTest(row=row), self.assertRaises(Invalid):
                episodes(self.save(self.raw[:1] + [row] + self.raw[2:]))

    def test_ordered_bytes_must_match(self):
        first = self.save(self.raw)
        second = self.save(self.raw, "second.gz")
        self.assertEqual(audit_games(first, second)["episodes"], 1024)
        self.raw[1] = "0,0,0000,6,2,0"
        with self.assertRaises(Invalid):
            audit_games(first, self.save(self.raw, "second.gz"))

    def test_seed_cache(self):
        cmd = dict(MP_NO_PSO_CACHE=1, eval_seed=7000042)
        result = dict(training_seed=42, seed=7000042)
        seed_check(cmd, result, 42)
        for changed in (dict(training_seed=43), dict(seed=42)):
            with self.assertRaises(Invalid):
                seed_check(cmd, result | changed, 42)
        with self.assertRaises(Invalid):
            seed_check(cmd | dict(MP_NO_PSO_CACHE=0), result, 42)

    def test_network(self):
        f = self.folder / "test.mpw"
        hdr = struct.pack(
            "<32I", 0x3157504D, 5, 118, 32, 1, 0, 1, 3, *([0] * 7), 3, *([0] * 7), 1, 1, *([0] * 7)
        )
        body = bytes(28560 - 128)
        f.write_bytes(hdr + body)
        self.assertEqual(len(policy(f)), 64)
        for corrupt in (
            hdr + body[:-4],
            hdr + body[:-4] + struct.pack("<f", float("inf")),
            hdr[:8] + struct.pack("<I", 117) + hdr[12:] + body,
        ):
            f.write_bytes(corrupt)
            with self.assertRaises(Invalid):
                policy(f)

    def test_rounded_clock_needs_corresponding_rate(self):
        rows = [
            {k: 1 for k in LOG_METRICS}
            | dict(iter=i, steps=16384 * i, elapsed_s=0.3565, sps=round(16384 * i / t, 1))
            for i, t in enumerate((0.3564625, 0.3565203), 1)
        ]
        metrics(rows, 2)
        for bad_time in (0.3564601, 0.355, 0.3564625):
            changed = rows[1] | dict(sps=round(32768 / bad_time, 1))
            with self.assertRaises(Invalid):
                metrics([rows[0], changed], 2)

    def test_nonfinite_or_missing_training(self):
        row = {k: 1 for k in LOG_METRICS} | dict(steps=16384, sps=16384)
        metrics([row], 1)
        for invalid in (
            row | dict(sps=float("nan")),
            row | dict(pg_loss=float("inf")),
            row | dict(steps=3),
            row | dict(epochs=False),
            {},
        ):
            with self.assertRaises(Invalid):
                metrics([invalid], 1)
        for encoded in ('{"sps":1,"sps":2}', '{"sps":NaN}'):
            with self.assertRaises(ValueError):
                strict_loads(encoded)


class AnalysisTests(unittest.TestCase):
    def test_strict_boundaries(self):
        self.assertEqual(percentile([1, 2, 3, 4], 0.5), 2.5)
        self.assertAlmostEqual(percentile([0, 10], 0.95), 9.5)
        self.assertEqual(DRAWS, 20000)
        rows = pairs(sheet(), right=500)
        report = paired(rows, sheet(), final=True)
        self.assertTrue(report["exact"] and report["quality"])
        self.assertFalse(report["passed"])
        self.assertEqual(report["targets"]["500"]["joint"], 0)
        self.assertEqual(report["bootstrap"]["draws"], 20000)

    def test_full_acceptance_statistics(self):
        rows = pairs(sheet())
        result = paired(rows, sheet(), final=True)
        self.assertTrue(result["passed"])
        self.assertEqual(result["bootstrap"]["upper95_ms"], 480)
        self.assertEqual(result["bootstrap"]["mean_delta_points"], 0)
        self.assertFalse(result["targets"]["400"]["eligible"])
        self.assertEqual(result["targets"]["500"]["joint"], 1)
        self.assertEqual(result["candidate"]["latency_ms"]["worst"], 480)

    def test_loss_hidden_by_threshold(self):
        order = sheet()[:10]
        rows = pairs(order)
        for row in rows:
            if row["arm"] == "candidate":
                row.update(policy=digest(row["seed"]), games=digest([row["seed"]]), score=800)
        result = paired(rows, order)
        self.assertFalse(result["quality"])
        self.assertEqual(result["quality_label"], "quality unproven")
        self.assertEqual(result["bootstrap"]["lower95_delta_points"], -10)

    def test_joint_and_strength(self):
        order = sheet()[:10]
        rows = pairs(order)
        cand = [r for r in rows if r["arm"] == "candidate"]
        cand[0]["score"] = 699
        self.assertFalse(paired(rows, order)["quality"])
        cand[0]["score"] = 810
        for row in cand[:4]:
            row["wall_ms"] = 600
        result = paired(rows, order)
        self.assertTrue(result["targets"]["500"]["median_only"])
        self.assertFalse(result["speed"])
        self.assertAlmostEqual(result["targets"]["500"]["joint"], 0.6)

    def test_insufficient_or_corrupt_pairs(self):
        order = sheet()
        rows = pairs(order)
        for damaged in (
            rows[:-1],
            rows + [rows[-1]],
            rows[1:] + rows[:1],
            [rows[0] | dict(audit=False)] + rows[1:],
            [rows[0] | dict(wall_ms=float("nan"))] + rows[1:],
            [rows[0] | dict(score=None)] + rows[1:],
            [rows[0] | dict(state="failed")] + rows[1:],
        ):
            result = paired(damaged, order, final=True)
            self.assertFalse(result["passed"] or result["complete"])
        with self.assertRaises(Invalid):
            paired(rows, order[:-1], final=True)
        with self.assertRaises(Invalid):
            paired(rows, order[:-1] + order[:1], final=True)
        with self.assertRaises(Invalid):
            paired(rows, [x | dict(first="baseline") for x in order], final=True)

    def test_missing_stage_is_not_zero(self):
        stats = stage_budgets([{"exit_ms": 400}, {"exit_ms": 390}])
        self.assertEqual(stats["exit_ms"]["median"], 395)
        self.assertNotIn("checkpoint_ms", stats)
