"""Counterexamples for the archival arithmetic verifier. No campaign credit."""

import gzip
import tempfile
import unittest
from pathlib import Path

from tools.metalswarm.common import Invalid
from tools.metalswarm.cpu_referee import effects, estimate, quantile40, read_games


class ClockReferee(unittest.TestCase):
    def test_raw_clock_never_shares_a_key_with_its_contrast(self):
        c = effects("joint", dict(base=101, wide=133, fused=112, combined=151))
        self.assertEqual(c["combined_ms"], 302)
        self.assertEqual(c["combined_saving_ms"], -100)
        self.assertEqual(c["fusion_effect_ms"], -29)
        self.assertEqual(c["width_effect_ms"], -71)
        self.assertEqual(c["interaction_ms"], 14)
        self.assertEqual(len(c), 12)

    def test_sparse_interaction_uses_each_policy_as_one_block(self):
        c = effects("attribution", dict(packed=101, dense=113, generic=108, both=99))
        self.assertEqual(c["sparse_ordered_ms"], 24)
        self.assertEqual(c["sparse_runtime_ms"], -18)
        self.assertEqual(c["mean_sparse_effect_ms"], 3)
        self.assertEqual(c["mean_projection_effect_ms"], -7)
        self.assertEqual(c["combined_ms"], -4)
        self.assertEqual(c["interaction_ms"], 42)

    def test_opposite_signs_and_ties(self):
        w = effects("width", dict(width4=50, width8=55, width12=50, width16=45))
        self.assertEqual([w[f"width{i}_saving_ms"] for i in (8, 12, 16)], [-10, 0, 10])
        c = effects("scorers", dict(queue=501, packed=303))
        self.assertEqual(c["paired_saving_ms"], 396)
        self.assertEqual(
            estimate([i * 2_000_000 for i in range(-4, 4)]),
            dict(median=-0.5, low=-3, high=2, positive=3, ties=1),
        )
        self.assertEqual(quantile40([0, 4_000_000], 1), 0.025)
        self.assertEqual(quantile40([0, 4_000_000], 39), 0.975)
        for v in [[False] * 8, [0.0] * 8, [0] * 7, [0] * 31]:
            with self.assertRaises(Invalid):
                estimate(v)

    def test_reject_tampered_episode_stream(self):
        raw = b"env,episode,score,frames,steps,truncated\n" + b"".join(
            f"{lane},0,864,5400,1800,0\n".encode() for lane in range(1024)
        )
        with tempfile.TemporaryDirectory() as td:
            file = Path(td) / "games.gz"
            file.write_bytes(gzip.compress(raw))
            self.assertEqual(read_games(file)[1]["decisions"], 1843200)
            for old, new in [
                (b"0,0,864,", b"1,0,864,"),
                (b"0,0,864,", b"0,0,865,"),
                (b"0,0,864,", b"0,1,864,"),
                (b"5400,1800", b"5401,1800"),
                (b"1800,0", b"1800,1"),
                (b"1023,0,864,5400,1800,0\n", b""),
            ]:
                file.write_bytes(gzip.compress(raw.replace(old, new, 1)))
                with self.assertRaises(Invalid):
                    read_games(file)
