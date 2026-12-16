#!/usr/bin/env python3
"""Tests of the statistics library on values that carry binary floating-point noise."""
import unittest

from h2h_stats import sign_test_p, signed_ranks


def pooled_minus_half(s1: float, s2: float) -> float:
    """A seed's pooled score minus 0.5, computed the way the analysis computes it."""
    return 0.5 * (s1 + 1.0 - s2) - 0.5


class FloatNoiseTests(unittest.TestCase):
    def test_sign_test_drops_a_difference_that_is_zero_up_to_float_noise(self):
        zero = pooled_minus_half(0.497, 0.497)          # -5.55e-17 in binary floats
        self.assertNotEqual(zero, 0.0)                  # the noise this test is about
        pos, nonzero, _ = sign_test_p([zero, 0.1, -0.2, 0.3])
        self.assertEqual((pos, nonzero), (2, 3))

    def test_signed_ranks_drop_float_noise_zeros_and_tie_equal_differences(self):
        zero = pooled_minus_half(0.497, 0.497)
        a = pooled_minus_half(0.49, 0.497)              # -0.0035 with float noise
        self.assertNotEqual(a, -0.0035)
        self.assertEqual(signed_ranks([zero, a, -0.0035, 0.01]), [-1.5, -1.5, 3.0])


if __name__ == "__main__":
    unittest.main()
