"""Small counterexamples for the independent FlashPPO controls."""

import hashlib
import struct
import unittest

from audit import BATCH, EPISODE, ITERS, events, thresholds, trace_counts, updates, window
from run import schedule


def packet(records):
    last = b"".join(records)
    digest = hashlib.sha256
    order = digest(last).digest()
    canonical = digest(b"".join(sorted(records, key=lambda r: EPISODE.unpack(r)[0]))).digest()
    return BATCH.pack(len(records), order, canonical) * ITERS["B"], last


class ReleaseChecks(unittest.TestCase):
    def setUp(self):
        self.rows = [EPISODE.pack(i, 1.0 if i == 0 else 0.0, 8, 0.5, 0) for i in range(513)]

    def test_original_window_changes_even_when_each_episode_matches(self):
        a, left = events(*packet(self.rows))
        b, right = events(*packet(self.rows[::-1]))
        self.assertNotEqual(a[-1][1], b[-1][1])
        self.assertEqual(a[-1][2], b[-1][2])
        self.assertEqual(left, right)
        self.assertEqual(window(left, left), 0.0)
        self.assertEqual(window(right, right), 1 / 512)
        for order in (left, right):
            self.assertEqual(window(order, left), window(order, right))

    def test_corrupt_final_digest_or_duplicate_episode_is_rejected(self):
        batches, last = packet(self.rows)
        with self.assertRaisesRegex(ValueError, "event digest"):
            events(batches[:-1] + bytes([batches[-1] ^ 1]), last)
        with self.assertRaisesRegex(ValueError, "bad lane"):
            events(*packet(self.rows + [self.rows[0]]))
        with self.assertRaisesRegex(ValueError, "final batch"):
            events(batches, last[: -EPISODE.size])
        with self.assertRaisesRegex(ValueError, "episode value"):
            events(*packet(self.rows + [EPISODE.pack(4096, float("nan"), 128, 0, 0)]))

    def test_window_cannot_substitute_an_outcome(self):
        _, games = events(*packet(self.rows))
        with self.assertRaisesRegex(ValueError, "missing episode"):
            window([*games, 0], games)
        with self.assertRaisesRegex(ValueError, "missing episode"):
            window(list(games)[1:], games)

    def test_keeps_learning_and_elo_fields(self):
        record = dict(ep_return=0.1, elo=1600, kl=0.1, sps=123, win_rate=0.49)
        changed = dict(record, sps=200, ep_return=0.01, win_rate=0.51)
        self.assertEqual(updates([record]), updates([changed]))
        for key in ("elo", "kl"):
            self.assertNotEqual(updates([record]), updates([dict(changed, **{key: 1})]))

    def test_tape_ownership(self):
        n = 2 * ITERS["B"]
        splits = struct.pack("<III", 32768, 0, 31744) * n
        workers = (struct.pack("<5I", 31744, 32768, 64, 16, 9) + bytes(16)) * n
        self.assertEqual(trace_counts(splits, workers), (n, 16 * n))
        for bad in (workers[:-1], workers + bytes(1), workers[:-1] + bytes([9])):
            with self.assertRaises(ValueError):
                trace_counts(splits, bad)
        with self.assertRaises(ValueError):
            trace_counts(splits[:-12], workers)

    def test_no_trade_off(self):
        def ok(sps, ret):
            return all(
                thresholds(
                    {"sps": dict(before=100, after=sps), "logged_return": dict(before=0.02, after=ret)}
                ).values()
            )

        self.assertTrue(ok(98, 0.02))
        self.assertFalse(ok(97.999, 0.3))
        self.assertFalse(ok(128, 0.01999))

    def test_schedule_has_full_disjoint_balanced_coverage(self):
        for kind in ("shipping", "diagnostic"):
            jobs = schedule(kind, False)
            self.assertTrue(
                {j["seed"] for j in jobs}.isdisjoint(j["seed"] for j in schedule(kind, True))
            )
            for game in ("A", "B") if kind == "shipping" else ("B",):
                group = [j for j in jobs if j["game"] == game]
                self.assertEqual(len(group), 48)
                self.assertEqual(len({(j["seed"], j["first"]) for j in group}), 48)
                self.assertEqual(sum(j["first"] == "before" for j in group), 24)
                if kind == "diagnostic":
                    self.assertEqual(sum(j["first"] == "before" for j in group[::2]), 12)
                    self.assertEqual([j["seed"] for j in group[::2]], [j["seed"] for j in group[1::2]])


if __name__ == "__main__":
    unittest.main()
