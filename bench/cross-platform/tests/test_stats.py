"""Unit tests for bench/cross-platform/analysis/stats.py.

The expected values do not come from the module under test. They were computed once, outside this
repo, with scipy 1.18.1 and numpy 2.5.5 (Python 3.13); with statsmodels 0.15.0 for Holm,
Benjamini-Hochberg and TOST cross-checks; and with lifelines 0.30.3 for Kaplan-Meier, the median CI
and the log-rank test (statsmodels 0.15.0 SurvfuncRight and survdiff agree). Each test names the
function that produced its numbers. The tests import only the standard library and the module.

Run from the repo root:
    python3 -m unittest discover -s bench/cross-platform/tests -p 'test_stats.py'
"""
import copy
import math
import statistics
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import stats  # noqa: E402

REL = 1e-9  # relative tolerance against the reference values

# ---------- datasets: the same lists were given to the reference libraries ----------
X = [63.7, 61.2, 64.9, 62.8, 60.4, 65.3, 63.1, 59.8, 62.2, 64.1, 61.7, 66.0]
Y = [65.9, 64.3, 67.2, 63.5, 66.8, 68.1, 64.7, 65.4, 67.9, 62.9, 66.2, 69.0, 64.0, 65.1]
TX = [0.5, 0.625, 0.5, 0.375, 0.75, 0.5, 0.625, 0.25]  # many ties
TY = [0.625, 0.75, 0.5, 0.875, 0.75, 0.625, 1.0, 0.75, 0.5]
LX = [10 + ((37 * i) % 211) / 4 for i in range(120)]  # distinct, exact in binary, never equal to LY
LY = [12.125 + ((53 * i + 11) % 223) / 4 for i in range(110)]
SKEW = [0.8, 1.1, 1.3, 0.9, 2.7, 1.0, 1.6, 0.7, 4.2, 1.2, 0.95, 1.45, 3.1, 0.85, 1.05]
BOOTS = [1.31, 1.42, 1.18, 1.77, 1.56, 1.49, 1.25, 1.93, 1.61, 1.38, 1.71, 1.52, 1.44, 2.05,
         1.29, 1.66, 1.35, 1.58, 1.47, 1.83, 1.21, 1.64, 1.53, 1.39, 1.74]  # fixed "replicates"
RATIO_BOOTS = [(b + 7.5) / 8.6 for b in BOOTS]  # fixed ratio "replicates" around mean(Y) / mean(X)
PILOT = [66, -420, -7, 8, -545, -17, -19, -4, -47, -204, -398, -401]
D30 = [(1 if (7 * i) % 5 < 3 else -1) * (0.5 * i + 0.1) for i in range(1, 31)]
D40 = [(1 if (3 * i) % 7 < 4 else -1) * (0.25 * i + 0.05) for i in range(1, 41)]
D_TIES = [1.5, -0.5, 2.0, 1.5, -1.0, 2.5, 0.5, 3.0, -1.5, 2.0]
D_PRATT = [0.0, 1.2, -0.4, 0.0, 2.3, 0.9, -1.7, 3.1, 0.6, 2.8]
D_PRATT_TIES = [0.0, 1.5, -0.5, 0.0, 2.0, 1.5, -1.0, 2.5, 0.5, 3.0, 0.0, 2.0, -1.5, 1.0]
# Float-noise differences. The references used the intended values
# [0, 0, 0.3, 0.3, -0.3, 0.25, -0.1, 0.45, 0.15, 0.35]: two zeros and a three-way tie at |0.3|.
D_NOISE = [(0.1 + 0.2) - 0.3, 0.3 - (0.1 + 0.2), 0.7 - 0.4, 0.5 - 0.2, -(0.9 - 0.6), 0.25, -0.1, 0.45,
           0.15, 0.6 - 0.25]
NX = [0.1 + 0.2, 0.5, 0.7, 0.45]  # references used 0.3 in place of 0.1 + 0.2
NY = [0.3, 0.6, 0.9, 0.55, 0.2]
P_A = [3.1, 2.4, 4.0, 3.6, 2.9, 3.3]
P_B = [3.8, 4.4, 3.5, 4.9, 4.1, 3.0, 4.6]
PVALS = [0.01, 0.04, 0.03, 0.005, 0.2, 0.04, 0.6]
KM_T = [12, 25, 25, 31, 40, 40, 40, 55, 63, 100, 100, 77, 18, 49, 100]  # budget 100
KM_E = [1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0]
KM_T2 = [5, 8, 8, 12, 15, 21, 30, 9, 14, 11, 26, 17]  # every run reached the threshold
KM_E2 = [1] * 12
KM_TB = [30, 45, 60, 60, 72, 85, 100, 100, 100, 100, 90, 66]
KM_EB = [1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1]


class Case(unittest.TestCase):
    def close(self, actual, expected, rel=REL, abs_tol=1e-12):
        """Compare numbers, sequences and dicts (only the keys in expected) within tolerance."""
        if isinstance(expected, dict):
            for key, value in expected.items():
                with self.subTest(key=key):
                    self.close(actual[key], value, rel, abs_tol)
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(actual), len(expected))
            for a, e in zip(actual, expected, strict=True):
                self.close(a, e, rel, abs_tol)
        elif expected is None or isinstance(expected, (bool, str)):
            self.assertEqual(actual, expected)
        else:
            self.assertTrue(math.isclose(actual, expected, rel_tol=rel, abs_tol=abs_tol), f"{actual!r} != {expected!r}")


class DistributionTests(Case):
    def test_betainc(self):
        # scipy 1.18.1: scipy.special.betainc(a, b, x)
        cases = [(2.5, 3.5, 0.3), (6.0, 0.5, 0.9), (0.5, 0.5, 0.01), (50.0, 40.0, 0.6)]
        expected = [0.2967529892956663, 0.2706899930903921, 0.06376856085851985, 0.8011534179744888]
        self.close([stats.betainc(*c) for c in cases], expected)

    def test_t_distribution(self):
        # scipy 1.18.1: scipy.stats.t.cdf(t, df) and scipy.stats.t.ppf(p, df)
        cdf_cases = [(2.0, 5), (-3.5, 11), (0.7, 22.880213471103097), (-8.0, 3)]
        self.close([stats.t_cdf(*c) for c in cdf_cases],
                   [0.9490302605850709, 0.0024851452569455514, 0.7545079360988597, 0.002038288793892733])
        ppf_cases = [(0.975, 47), (0.975, 11), (0.995, 1), (0.05, 3.7), (0.9995, 2)]
        self.close([stats.t_ppf(*c) for c in ppf_cases],
                   [2.0117405137297655, 2.2009851600916384, 63.656741162871526, -2.182493803914601,
                    31.599054576445365])

    def test_normal_distribution(self):
        # scipy 1.18.1: scipy.stats.norm.cdf(z) and scipy.stats.norm.ppf(p)
        self.close([stats.norm_cdf(z) for z in (-1.0, 0.5, -8.5)],
                   [0.15865525393145707, 0.6914624612740131, 9.479534822203251e-18], abs_tol=0.0)
        self.close([stats.norm_ppf(p) for p in (0.975, 1e-6, 0.3)],
                   [1.959963984540054, -4.753424308822899, -0.5244005127080409])

    def test_kolmogorov_survival_function(self):
        # scipy 1.18.1: scipy.special.kolmogorov(lam)
        lams = [0.3, 0.8, 1.0, 1.18, 1.5, 2.5]
        expected = [0.9999906941986655, 0.5441424115741981, 0.26999967167735456, 0.1234538094297657,
                    0.022217962616525127, 7.453306344157342e-06]
        self.close([stats._kolmogorov_sf(v) for v in lams], expected)


class DescriptiveTests(Case):
    def test_quantile_is_type_7(self):
        # numpy 2.5.5: numpy.quantile(X, q, method="linear")
        qs = [0.0, 0.1, 0.25, 0.5, 0.9, 1.0]
        self.close([stats.quantile(X, q) for q in qs], [59.8, 60.48, 61.575, 62.95, 65.26, 66.0])
        self.assertEqual(stats.quantile([7.5], 0.3), 7.5)

    def test_describe(self):
        # numpy 2.5.5 mean, std(ddof=1), median, percentile; scipy 1.18.1 stats.sem and stats.iqr
        self.close(stats.describe(X), {"n": 12, "mean": 62.933333333333344, "sd": 1.957890020745122,
                                       "se": 0.5651941652604391, "median": 62.95, "q25": 61.575, "q75": 64.3,
                                       "iqr": 2.7249999999999943, "min": 59.8, "max": 66.0})

    def test_describe_one_value_has_nan_sd_and_se_only(self):
        r = stats.describe([4.2])
        self.assertTrue(math.isnan(r["sd"]) and math.isnan(r["se"]))
        expected = {"n": 1, "mean": 4.2, "median": 4.2, "q25": 4.2, "q75": 4.2, "iqr": 0.0, "min": 4.2, "max": 4.2}
        self.assertEqual({k: v for k, v in r.items() if k not in ("sd", "se")}, expected)

    def test_mean_ci_t(self):
        # scipy 1.18.1: stats.ttest_1samp(x, 0).confidence_interval(confidence_level)
        self.close(stats.mean_ci_t(X), (61.68934936302474, 64.17731730364196))
        self.close(stats.mean_ci_t(X, alpha=0.10), (61.918309712322014, 63.948356954344675))
        self.close(stats.mean_ci_t([1.0, 2.0]), (-4.853102368087347, 7.853102368087347))
        with self.assertRaisesRegex(ValueError, "at least 2"):
            stats.mean_ci_t([1.0])


class BootstrapTests(Case):
    def test_bca_matches_scipy_on_the_same_replicates(self):
        # scipy 1.18.1: scipy.stats._resampling._bca_interval((SKEW,), mean or median, alpha=alpha / 2,
        # theta_hat_b=BOOTS), then numpy.percentile(BOOTS, level * 100). The private helpers are
        # tested so that both sides see identical replicates.
        fmean, median = statistics.fmean, statistics.median
        self.close(stats._jackknife_acceleration(SKEW, fmean), 0.06984267103858274)
        self.close(stats._bca_interval(SKEW, fmean, BOOTS, 0.05), (1.2189941544959466, 2.0256434127557617))
        self.close(stats._bca_interval(SKEW, fmean, BOOTS, 0.10), (1.2497445774837272, 1.9801281803301927))
        self.close(stats._jackknife_acceleration(SKEW, median), 0.0028426069054195854)
        shifted = [b - 0.4 for b in BOOTS]
        self.close(stats._bca_interval(SKEW, median, shifted, 0.05), (0.7945716197064123, 1.5614795918124498))
        self.close(stats._percentile_interval(BOOTS, 0.05), (1.198, 1.9779999999999998))

    def test_intervals_match_scipy_within_monte_carlo_error(self):
        # scipy 1.18.1: stats.bootstrap(data, mean statistic, n_resamples=2_000_000, method=...,
        # paired=False). This module draws 20000 replicates from another random stream, so a bound
        # may differ by Monte Carlo error: allow 0.1 bootstrap SD (about 5 Monte Carlo SEs).
        cases = [(stats.bootstrap_ci(SKEW), (1.1533333333333333, 2.216666666666667), 0.2515),
                 (stats.bootstrap_ci(SKEW, method="percentile"), (1.09, 2.066666666666667), 0.2516),
                 (stats.bootstrap_ci(X), (61.875000000000014, 63.99166666666667), 0.5413),
                 (stats.bootstrap_diff_ci(X, Y), (1.4499999999999886, 4.2654761904761855), 0.7190),
                 (stats.bootstrap_ratio_ci(X, Y), (1.022743892149326, 1.0686886480208835), 0.01173),
                 (stats.bootstrap_ratio_ci(SKEW, Y), (31.823338735818485, 60.400964066608225), 7.331)]
        for got, expected, boot_sd in cases:
            with self.subTest(expected=expected):
                self.assertLess(max(abs(g - e) for g, e in zip(got, expected, strict=True)), 0.1 * boot_sd)

    def test_two_sample_bca_matches_scipy_on_the_same_replicates(self):
        # scipy 1.18.1: scipy.stats._resampling._bca_interval((X, Y), mean(y) / mean(x), alpha=alpha / 2,
        # theta_hat_b=RATIO_BOOTS), then numpy.percentile(RATIO_BOOTS, level * 100). Each sample is jackknifed in
        # turn with the other held fixed (Efron and Tibshirani 1993, 15.4).
        ratio = stats._ratio_of(statistics.fmean)
        accel = stats._sample_acceleration([X, Y], ratio)
        self.close(accel, 0.0024618340361372)
        self.close(stats._bca_bounds(ratio(X, Y), accel, RATIO_BOOTS, 0.05), (1.0103231444148109, 1.0947874497045083))
        self.close(stats._bca_bounds(ratio(X, Y), accel, RATIO_BOOTS, 0.10), (1.0115006288051873, 1.0839750469849518))

    def test_two_sample_bca_ratio_matches_scipy_within_monte_carlo_error(self):
        # scipy 1.18.1: stats.bootstrap((x, y), mean(y) / mean(x), method="BCa", paired=False,
        # n_resamples=2_000_000); allowance as in the test above.
        cases = [(stats.bootstrap_ratio_ci(X, Y, method="bca"), (1.0229179570921787, 1.06885604561668), 0.01173),
                 (stats.bootstrap_ratio_ci(SKEW, Y, method="bca"), (29.561178731582324, 56.930004093327874), 7.331)]
        for got, expected, boot_sd in cases:
            with self.subTest(expected=expected):
                self.assertLess(max(abs(g - e) for g, e in zip(got, expected, strict=True)), 0.1 * boot_sd)

    def test_ratio_methods(self):
        self.assertEqual(stats.bootstrap_ratio_ci(X, Y, n_boot=300), stats.bootstrap_ratio_ci(X, Y, n_boot=300,
                                                                                              method="percentile"))
        with self.assertRaisesRegex(ValueError, "method"):
            stats.bootstrap_ratio_ci(X, Y, n_boot=300, method="studentized")

    def test_bca_corrects_for_skew(self):
        # On right-skewed data BCa moves the upper bound right of the percentile one (scipy: +0.15).
        self.assertGreater(stats.bootstrap_ci(SKEW)[1] - stats.bootstrap_ci(SKEW, method="percentile")[1], 0.1)

    def test_constant_sample_gives_a_point_interval(self):
        self.assertEqual(stats.bootstrap_ci([2.5] * 6, n_boot=500), (2.5, 2.5))

    def test_ratio_rejects_zero_denominators(self):
        with self.assertRaisesRegex(ValueError, "stat\\(x\\) is zero"):
            stats.bootstrap_ratio_ci([-1.0, 1.0], Y, n_boot=100)
        with self.assertRaisesRegex(ValueError, "stat\\(x\\) is zero"):  # mean is 2.8e-17: float noise
            stats.bootstrap_ratio_ci([0.1 + 0.2, -0.3], Y, n_boot=100)
        with self.assertRaisesRegex(ValueError, "resampled stat\\(x\\) is zero"):
            stats.bootstrap_ratio_ci([0.0, 0.0, 3.0], Y, n_boot=500)

    def test_undefined_bca_raises_and_percentile_still_works(self):
        def distinct(s):  # the observed value (12) exceeds every resample
            return float(len(set(s)))
        with self.assertRaisesRegex(ValueError, "percentile"):
            stats.bootstrap_ci([float(i) for i in range(12)], stat=distinct, n_boot=2000)
        lo, hi = stats.bootstrap_ci([float(i) for i in range(12)], stat=distinct, n_boot=2000, method="percentile")
        self.assertLessEqual(lo, hi)


class ProportionTests(Case):
    CASES = [(0, 12), (4, 12), (12, 12), (37, 48), (1, 1)]

    def test_wilson(self):
        # scipy 1.18.1: stats.binomtest(k, n).proportion_ci(0.95, method="wilson")
        # (statsmodels 0.15.0 proportion_confint(method="wilson") agrees to 1e-15)
        expected = [(0.0, 0.24249400665524085), (0.1381200910912132, 0.6093779111272004), (0.7575059933447592, 1.0),
                    (0.6346073590999655, 0.8669217373308875), (0.20654931437723745, 1.0)]
        self.close([stats.wilson_ci(k, n) for k, n in self.CASES], expected)

    def test_clopper_pearson(self):
        # scipy 1.18.1: stats.binomtest(k, n).proportion_ci(confidence_level, method="exact")
        expected = [(0.0, 0.2646484693970512), (0.0992460911495833, 0.651124493581186), (0.7353515306029488, 1.0),
                    (0.6268797526841396, 0.8796698331742167), (0.025000000000000022, 1.0)]
        self.close([stats.clopper_pearson_ci(k, n) for k, n in self.CASES], expected)
        self.close(stats.clopper_pearson_ci(4, 12, alpha=0.10), (0.12285066324360089, 0.6091376982290367))

    def test_validation(self):
        for k, n in [(5, 4), (-1, 4), (1, 0), (1.5, 4), (True, 4), (None, 4)]:
            with self.subTest(k=k, n=n), self.assertRaises(ValueError):
                stats.wilson_ci(k, n)
            with self.subTest(k=k, n=n), self.assertRaises(ValueError):
                stats.clopper_pearson_ci(k, n)


class WelchTests(Case):
    def test_known_values(self):
        # scipy 1.18.1: stats.ttest_ind(y, x, equal_var=False), so t is for mean(y) - mean(x)
        self.close(stats.welch_t(X, Y), {"t": 3.805386333425387, "df": 22.8802134711031, "p": 0.0009174988209501387})
        self.close(stats.welch_t(TX, TY), {"t": 2.472955183351303, "df": 14.934598010449097, "p": 0.025907729568374296})
        self.close(stats.welch_t([5.0, 5.0, 5.0], [4.0, 6.5, 5.5]),
                   {"t": 0.4588314677411231, "df": 2.0, "p": 0.6913933000758165})
        self.close(stats.welch_t(Y, X)["t"], -3.805386333425387)

    def test_identical_samples(self):
        r = stats.welch_t(X, list(reversed(X)))
        self.assertEqual((r["t"], r["p"]), (0.0, 1.0))

    def test_constant_samples(self):
        self.assertEqual(stats.welch_t([0.3, 0.3], [0.1 + 0.2, 0.1 + 0.2]), {"t": 0.0, "df": 2.0, "p": 1.0})
        with self.assertRaisesRegex(ValueError, "constant"):
            stats.welch_t([1.0, 1.0], [2.0, 2.0])
        with self.assertRaisesRegex(ValueError, "at least 2"):
            stats.welch_t([1.0], Y)


class TostTests(Case):
    # scipy 1.18.1: p_lower = stats.ttest_ind(Y - low, X, equal_var=False, alternative="greater"),
    # p_upper = stats.ttest_ind(Y - high, X, equal_var=False, alternative="less"), ci =
    # stats.ttest_ind(Y, X, equal_var=False).confidence_interval(1 - 2 alpha). statsmodels 0.15.0
    # ttost_ind(Y, X, low, high, usevar="unequal") gives the same p.
    def test_not_equivalent(self):
        self.close(stats.tost_welch(X, Y, -3.0, 3.0),
                   {"diff": 2.8523809523809476, "ci": (1.5674423044684889, 4.137319600293406),
                    "p_lower": 3.3662441875276194e-08, "p_upper": 0.4228067734636687, "p": 0.4228067734636687,
                    "equivalent": False})

    def test_equivalent(self):
        self.close(stats.tost_welch(X, Y, -4.0, 4.5),
                   {"p_lower": 2.1172823305727665e-09, "p_upper": 0.019164255450487944, "p": 0.019164255450487944,
                    "equivalent": True})
        self.close(stats.tost_welch(X, Y, -4.0, 4.5, alpha=0.025)["ci"], (1.3013401689111936, 4.403421735850701))

    def test_margins_and_alpha_are_validated(self):
        for low, high in [(0.0, 1.0), (-1.0, 0.0), (1.0, -1.0), (math.nan, 1.0), (-1.0, math.inf), (None, 1.0)]:
            with self.subTest(low=low, high=high), self.assertRaises(ValueError):
                stats.tost_welch(X, Y, low, high)
        for alpha in (0.0, 0.5, 0.7, -0.1, math.nan):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                stats.tost_welch(X, Y, -1.0, 1.0, alpha=alpha)
        with self.assertRaisesRegex(ValueError, "constant"):
            stats.tost_welch([1.0, 1.0], [1.0, 1.0], -1.0, 1.0)


class SummaryTostTests(Case):
    # TostTests' scipy reference values again, now from each sample's mean, sample SD and size alone.
    @staticmethod
    def summary(xs):
        return statistics.fmean(xs), statistics.stdev(xs), len(xs)

    def test_known_values_from_summaries(self):
        self.close(stats.tost_welch_summary(*self.summary(X), *self.summary(Y), -3.0, 3.0),
                   {"diff": 2.8523809523809476, "ci": (1.5674423044684889, 4.137319600293406),
                    "p_lower": 3.3662441875276194e-08, "p_upper": 0.4228067734636687, "p": 0.4228067734636687,
                    "equivalent": False})
        self.close(stats.tost_welch_summary(*self.summary(X), *self.summary(Y), -4.0, 4.5),
                   {"p_lower": 2.1172823305727665e-09, "p_upper": 0.019164255450487944, "p": 0.019164255450487944,
                    "equivalent": True})
        self.close(stats.tost_welch_summary(*self.summary(X), *self.summary(Y), -4.0, 4.5, alpha=0.025)["ci"],
                   (1.3013401689111936, 4.403421735850701))

    def test_one_sample_with_no_spread(self):
        # Matches tost_welch on the raw samples, whose code path is checked against scipy above.
        constant = [5.0, 5.0, 5.0]
        self.close(stats.tost_welch_summary(*self.summary(constant), *self.summary(Y), -1.0, 12.0),
                   stats.tost_welch(constant, Y, -1.0, 12.0))

    def test_summaries_are_validated(self):
        mx, sx, nx = self.summary(X)
        for args in [(mx, sx, 1), (mx, sx, 2.5), (mx, sx, True), (mx, -1.0, nx), (mx, math.nan, nx),
                     (math.inf, sx, nx), (None, sx, nx), (mx, "1", nx)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                stats.tost_welch_summary(*args, *self.summary(Y), -1.0, 1.0)
            with self.subTest(args=args, side="y"), self.assertRaises(ValueError):
                stats.tost_welch_summary(*self.summary(Y), *args, -1.0, 1.0)
        for low, high in [(0.0, 1.0), (1.0, -1.0), (math.nan, 1.0)]:
            with self.subTest(low=low, high=high), self.assertRaises(ValueError):
                stats.tost_welch_summary(mx, sx, nx, mx, sx, nx, low, high)
        with self.assertRaises(ValueError):
            stats.tost_welch_summary(mx, sx, nx, mx, sx, nx, -1.0, 1.0, alpha=0.5)
        with self.assertRaisesRegex(ValueError, "standard error is 0"):
            stats.tost_welch_summary(1.0, 0.0, 5, 1.0, 0.0, 5, -1.0, 1.0)


class MannWhitneyTests(Case):
    def test_exact_without_ties(self):
        # scipy 1.18.1: stats.mannwhitneyu(x, y, method="exact")
        self.close(stats.mann_whitney(X, Y), {"u": 25.0, "p": 0.0016531886474005198, "method": "exact"})
        self.close(stats.mann_whitney(Y, X), {"u": 143.0, "p": 0.0016531886474005198, "method": "exact"})
        self.close(stats.mann_whitney([1.0, 2.0, 3.0], [4.0, 5.0]), {"u": 0.0, "p": 0.2, "method": "exact"})
        self.close(stats.mann_whitney([1.0], [2.0]), {"u": 0.0, "p": 1.0, "method": "exact"})
        self.close(stats.mann_whitney(LX[:30], LY[:30]), {"u": 376.0, "p": 0.2794222968771097, "method": "exact"})

    def test_normal_with_ties_or_more_than_30(self):
        # scipy 1.18.1: stats.mannwhitneyu(x, y, method="asymptotic", use_continuity=True)
        self.close(stats.mann_whitney(TX, TY), {"u": 14.5, "p": 0.038251256441729935, "method": "normal"})
        self.close(stats.mann_whitney(LX[:35], LY[:40]), {"u": 625.0, "p": 0.42883813002989857, "method": "normal"})
        self.close(stats.mann_whitney(LX[:31], LY[:30]), {"u": 382.0, "p": 0.23398146262063857, "method": "normal"})

    def test_float_noise_is_a_tie(self):
        self.close(stats.mann_whitney(NX, NY), {"u": 9.5, "p": 1.0, "method": "normal"})

    def test_identical_and_all_tied_samples(self):
        self.close(stats.mann_whitney([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]), {"u": 4.5, "p": 1.0})
        self.close(stats.mann_whitney([2.0, 2.0], [2.0, 2.0, 2.0]), {"u": 3.0, "p": 1.0})


class KolmogorovSmirnovTests(Case):
    def test_exact(self):
        # scipy 1.18.1: stats.ks_2samp(x, y, method="exact")
        self.close(stats.ks_2samp(X, Y), {"d": 0.5357142857142857, "p": 0.03235138801163838, "method": "exact"})
        self.close(stats.ks_2samp(TX, TY), {"d": 0.4305555555555556, "p": 0.2964212258329906, "method": "exact"})
        self.close(stats.ks_2samp(LX[:40], LY[:90]), {"d": 0.11111111111111105, "p": 0.8454362422265566})
        self.close(stats.ks_2samp(LX[:100], LY[:100]), {"d": 0.1, "p": 0.7020569828664881, "method": "exact"})

    def test_float_noise_is_a_tie(self):
        self.close(stats.ks_2samp(NX, NY), {"d": 0.35, "p": 0.873015873015873, "method": "exact"})

    def test_asymptotic_uses_kolmogorov_with_stephens_correction(self):
        # 120 * 110 > 10000. scipy 1.18.1: d from stats.ks_2samp; p = stats.kstwobign.sf(
        # (sqrt(m) + 0.12 + 0.11 / sqrt(m)) * d), m = n1 n2 / (n1 + n2). scipy's ks_2samp itself
        # gives 0.6609 (method="asymp": kstwo at round(m)) and 0.6490 (method="exact").
        self.close(stats.ks_2samp(LX, LY), {"d": 0.09393939393939399, "p": 0.670504899481575, "method": "asymptotic"})

    def test_identical_samples(self):
        self.assertEqual(stats.ks_2samp(X, list(reversed(X))), {"d": 0.0, "p": 1.0, "method": "exact"})
        self.assertEqual(stats.ks_2samp(LX, list(LX)), {"d": 0.0, "p": 1.0, "method": "asymptotic"})


class PermutationTests(Case):
    def test_matches_full_enumeration_within_monte_carlo_error(self):
        # Reference: all C(13, 6) = 1716 splits enumerated with numpy 2.5.5, counting
        # |perm| >= |observed| - 1e-12: p = 0.039627039627039624. scipy 1.18.1
        # stats.permutation_test(n_resamples=inf) has the same observed value; its two-sided p
        # doubles the smaller tail instead (0.04196 here, since the groups differ in size).
        r = stats.permutation_test(P_A, P_B)
        self.close(r["observed"], 0.8261904761904768)
        self.assertLess(abs(r["p"] - 0.039627039627039624), 4 * math.sqrt(0.0396 * 0.9604 / 20_000))

    def test_identical_samples_and_custom_statistic(self):
        self.assertEqual(stats.permutation_test([1.0, 2.0, 3.0], [3.0, 1.0, 2.0], n_perm=200)["p"], 1.0)
        r = stats.permutation_test(P_A, P_B, stat=lambda a, b: statistics.median(b) - statistics.median(a), n_perm=500)
        self.close(r["observed"], 4.1 - 3.2)


class EffectSizeTests(Case):
    # numpy 2.5.5, with scipy 1.18.1 scipy.special.gamma for Hedges' J: d = (mean(y) - mean(x)) /
    # pooled SD, g = d * J, Cliff's delta = mean(sign(y_j - x_i)), Hodges-Lehmann = median(y_j - x_i)
    def test_known_values(self):
        for x, y, e in [(X, Y, (1.5043486228606229, 1.456758905363175, 0.7023809523809523, 2.849999999999998)),
                        (TX, TY, (1.1971665319380718, 1.1361201218825467, 0.5972222222222222, 0.1875))]:
            with self.subTest(e=e):
                got = (stats.cohens_d(x, y), stats.hedges_g(x, y), stats.cliffs_delta(x, y), stats.hodges_lehmann(x, y))
                self.close(got, e)
                self.close((stats.cohens_d(y, x), stats.cliffs_delta(y, x)), (-e[0], -e[2]))
        self.close(stats.hedges_g([1.0, 2.0], [3.0, 5.0]), 1.26156626101008)

    def test_float_noise_is_a_tie(self):
        self.assertEqual(stats.cliffs_delta(NX, NY), 0.05)
        self.close((stats.cohens_d(NX, NY), stats.hodges_lehmann(NX, NY)), (0.09608080285522091, 0.025000000000000022))

    def test_identical_and_degenerate_samples(self):
        self.assertEqual((stats.cliffs_delta(X, X), stats.hodges_lehmann(X, X), stats.cohens_d(X, X)), (0.0, 0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "constant"):
            stats.cohens_d([1.0, 1.0], [2.0, 2.0])
        with self.assertRaisesRegex(ValueError, "at least 3"):
            stats.cohens_d([1.0], [2.0])
        with self.assertRaisesRegex(ValueError, "at least 4"):
            stats.hedges_g([1.0], [2.0, 3.0])


class PairedTests(Case):
    def test_paired_t(self):
        # scipy 1.18.1: stats.ttest_1samp(d, 0) and .confidence_interval(0.95)
        self.close(stats.paired_t(PILOT), {"t": -2.6593982396086417, "df": 11.0, "p": 0.022210552696314355,
                                           "ci": (-302.7765847768781, -28.556748556455204)})
        self.close(stats.paired_t(D30), {"t": 0.9580028779285734, "df": 29.0, "p": 0.34598049522995306,
                                         "ci": (-1.7817754613548782, 4.921775461354878)})
        self.close(stats.paired_t([0.25, -0.75]), {"t": -0.5, "df": 1.0, "p": 0.7048327646991335,
                                                   "ci": (-6.603102368087347, 6.103102368087347)})

    def test_paired_t_degenerate(self):
        self.close(stats.paired_t([0.1 + 0.2 - 0.3, 0.0, 0.0]), {"t": 0.0, "p": 1.0})
        with self.assertRaisesRegex(ValueError, "infinite"):
            stats.paired_t([0.5, 0.5, 0.5])
        with self.assertRaisesRegex(ValueError, "at least 2"):
            stats.paired_t([0.5])

    def test_wilcoxon_exact(self):
        # scipy 1.18.1: stats.wilcoxon(d, method="exact"); w_plus from alternative="greater"
        self.close(stats.wilcoxon_signed_rank(PILOT),
                   {"w_plus": 10.0, "n_used": 12, "n_zero": 0, "p": 0.02099609375, "method": "exact"})
        self.close(stats.wilcoxon_signed_rank(D_PRATT),
                   {"w_plus": 30.0, "n_used": 8, "n_zero": 2, "p": 0.109375, "method": "exact"})
        self.close(stats.wilcoxon_signed_rank([2.5]), {"w_plus": 1.0, "p": 1.0, "method": "exact"})
        self.close(stats.wilcoxon_signed_rank(D30[:25]), {"w_plus": 195.0, "n_used": 25, "p": 0.39571136236190796,
                                                          "method": "exact"})

    def test_wilcoxon_normal(self):
        # scipy 1.18.1: stats.wilcoxon(d, method="asymptotic") (no continuity correction)
        self.close(stats.wilcoxon_signed_rank(D30), {"w_plus": 279.0, "n_used": 30, "p": 0.33885615524718515,
                                                     "method": "normal"})
        self.close(stats.wilcoxon_signed_rank(D_TIES), {"w_plus": 45.5, "p": 0.06548681808490474, "method": "normal"})

    def test_wilcoxon_pratt(self):
        # Exact: scipy 1.18.1 stats.wilcoxon(d, zero_method="pratt", method=PermutationMethod(n_resamples=inf)),
        # equal to a brute-force sign enumeration. Normal: stats.wilcoxon(zero_method="pratt", method="asymptotic").
        self.close(stats.wilcoxon_signed_rank(D_PRATT, zero_method="pratt"),
                   {"w_plus": 42.0, "n_used": 8, "n_zero": 2, "p": 0.1171875, "method": "exact"})
        self.close(stats.wilcoxon_signed_rank(D_PRATT_TIES, zero_method="pratt"),
                   {"w_plus": 79.0, "n_zero": 3, "p": 0.06175086769567842, "method": "normal"})

    def test_wilcoxon_float_noise_makes_zeros_and_ties(self):
        # scipy 1.18.1: stats.wilcoxon(intended values, method="asymptotic")
        self.close(stats.wilcoxon_signed_rank(D_NOISE),
                   {"w_plus": 30.0, "n_used": 8, "n_zero": 2, "p": 0.09128957022600509, "method": "normal"})

    def test_all_zero_differences_give_p_1(self):
        zeros = [0.0, 0.1 + 0.2 - 0.3, 0.3 - (0.1 + 0.2), -0.0]
        for zero_method in ("wilcox", "pratt"):
            self.assertEqual(stats.wilcoxon_signed_rank(zeros, zero_method),
                             {"w_plus": 0.0, "n_used": 0, "n_zero": 4, "p": 1.0, "method": "exact"})
        self.assertEqual(stats.sign_test(zeros), {"n_pos": 0, "n_neg": 0, "n_zero": 4, "p": 1.0})
        self.assertEqual(stats.signflip_test(zeros), 1.0)

    def test_sign_test(self):
        # scipy 1.18.1: stats.binomtest(n_pos, n_pos + n_neg, 0.5).pvalue
        self.close(stats.sign_test(PILOT), {"n_pos": 2, "n_neg": 10, "n_zero": 0, "p": 0.03857421875})
        self.close(stats.sign_test(D_NOISE), {"n_pos": 6, "n_neg": 2, "n_zero": 2, "p": 0.2890625})
        self.close(stats.sign_test(D30), {"n_pos": 18, "n_neg": 12, "p": 0.36159460805356514})
        self.assertEqual(stats.sign_test([-3.0])["p"], 1.0)

    def test_signflip(self):
        # scipy 1.18.1: stats.permutation_test((d,), numpy.mean, permutation_type="samples", n_resamples=inf)
        self.assertEqual(stats.signflip_test(PILOT), 0.025390625)
        self.assertEqual(stats.signflip_test(D_NOISE), 0.109375)
        self.assertEqual(stats.signflip_test(D_TIES), 0.08984375)
        self.assertEqual(stats.signflip_test([1.5]), 1.0)
        # n = 30, the largest exact case: 2^30 sign vectors counted with numpy 2.5.5 by convolving the
        # two-point distributions of the integer-scaled values (10 * |d| = 5i + 1)
        self.assertEqual(stats.signflip_test(D30), 0.3432675153017044)

    def test_signflip_monte_carlo(self):
        # scipy 1.18.1: stats.permutation_test((D40,), numpy.mean, permutation_type="samples",
        # n_resamples=4_000_000) gives 0.3936564; allow 4 Monte Carlo SEs of this module's 200000 draws.
        self.assertLess(abs(stats.signflip_test(D40) - 0.3936564015858996), 4 * math.sqrt(0.394 * 0.606 / 200_000))


class MultipleComparisonTests(Case):
    def test_holm_and_benjamini_hochberg(self):
        # statsmodels 0.15.0: multipletests(PVALS, method="holm" / "fdr_bh")[1];
        # scipy 1.18.1 stats.false_discovery_control(PVALS, method="bh") agrees
        self.close(stats.holm(PVALS), [0.06, 0.16, 0.15, 0.035, 0.4, 0.16, 0.6])
        self.close(stats.benjamini_hochberg(PVALS), [0.035, 0.056, 0.056, 0.035, 0.23333333333333336, 0.056, 0.6])
        self.close(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_monotone_and_capped(self):
        for adjust in (stats.holm, stats.benjamini_hochberg):
            adjusted = adjust([0.9, 0.5, 0.02, 0.7])
            pairs = sorted(zip([0.9, 0.5, 0.02, 0.7], adjusted, strict=True))
            self.assertEqual([a for _, a in pairs], sorted(a for _, a in pairs))
            self.assertLessEqual(max(adjusted), 1.0)
            self.assertEqual(adjust([0.3]), [0.3])

    def test_validation(self):
        for bad in ([], [0.2, 1.2], [0.2, -0.1], [0.2, math.nan], [0.2, None]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                stats.holm(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                stats.benjamini_hochberg(bad)


class SurvivalTests(Case):
    # lifelines 0.30.3: KaplanMeierFitter (survival_function_, event_table), median_survival_time_,
    # utils.median_survival_times(confidence_interval_) (log(-log) Greenwood bands; lifelines reports
    # inf where this module returns None), statistics.logrank_test. statsmodels 0.15.0
    # SurvfuncRight.quantile_ci(0.5, method="cloglog") and survdiff agree.
    KM_A = [(12.0, 0.9333333333333331, 15, 1), (18.0, 0.8666666666666667, 14, 1), (25.0, 0.8, 13, 1),
            (31.0, 0.7272727272727274, 11, 1), (40.0, 0.5818181818181817, 10, 2), (55.0, 0.4848484848484847, 6, 1),
            (63.0, 0.38787878787878777, 5, 1), (77.0, 0.2909090909090909, 4, 1)]
    KM_ALL = [(5.0, 0.9166666666666667, 12, 1), (8.0, 0.7500000000000001, 11, 2), (9.0, 0.6666666666666665, 9, 1),
              (11.0, 0.5833333333333333, 8, 1), (12.0, 0.49999999999999994, 7, 1), (14.0, 0.41666666666666663, 6, 1),
              (15.0, 0.3333333333333333, 5, 1), (17.0, 0.25, 4, 1), (21.0, 0.16666666666666669, 3, 1),
              (26.0, 0.08333333333333333, 2, 1), (30.0, 0.0, 1, 1)]

    def test_kaplan_meier_mixed_and_no_censoring(self):
        self.close(stats.kaplan_meier(KM_T, KM_E), self.KM_A)
        self.close(stats.kaplan_meier(KM_T2, KM_E2), self.KM_ALL)

    def test_kaplan_meier_band_matches_lifelines(self):
        # lifelines 0.30.3: KaplanMeierFitter().fit(KM_T, KM_E, alpha=0.05).confidence_interval_survival_function_,
        # whose default is the same log(-log) Greenwood band.
        expected = [(12.0, 0.9333333333333331, 0.6126412437748727, 0.9903322366500168),
                    (18.0, 0.8666666666666667, 0.5639120057089515, 0.9648844959164715),
                    (25.0, 0.8, 0.4998239816557543, 0.9307172940541176),
                    (31.0, 0.7272727272727274, 0.42523151727322506, 0.8881678063671772),
                    (40.0, 0.5818181818181817, 0.2940689202793407, 0.7868967176122039),
                    (55.0, 0.4848484848484847, 0.20447579523891513, 0.7188115925184677),
                    (63.0, 0.38787878787878777, 0.13256501552164174, 0.6415465876992692),
                    (77.0, 0.2909090909090909, 0.07514346543320374, 0.5548707130819907)]
        self.close(stats.kaplan_meier_band(KM_T, KM_E), expected)
        last = stats.kaplan_meier_band(KM_T2, KM_E2)[-1]
        self.assertEqual((last[1], last[2], last[3]), (0.0, None, None))  # S = 0: the band is undefined

    def test_km_median(self):
        self.assertEqual(stats.km_median(KM_T, KM_E), {"median": 55.0, "lo": 25.0, "hi": None})
        self.assertEqual(stats.km_median(KM_T2, KM_E2), {"median": 12.0, "lo": 8.0, "hi": 21.0})
        self.assertEqual(stats.km_median(KM_TB, KM_EB), {"median": 85.0, "lo": 45.0, "hi": None})

    def test_rmst(self):
        # rmst: lifelines 0.30.3 utils.restricted_mean_survival_time(fitter, t=tau). lifelines has no
        # standard error for it, so se was computed by hand from lifelines' event table:
        # Var = sum_k A_k^2 d_k / (n_k (n_k - d_k)), A_k = area under S from t_k to tau.
        cases = [(KM_T, KM_E, 100.0, 59.73939393939393, 8.528633008223116),
                 (KM_T, KM_E, 60.0, 46.16363636363636, 4.408739104737504),
                 (KM_T, KM_E, 10.0, 10.0, 0.0),
                 (KM_T2, KM_E2, 30.0, 14.666666666666666, 2.1158572380602267),
                 (KM_T2, KM_E2, 20.0, 13.249999999999998, 1.448778220892809),
                 (KM_TB, KM_EB, 100.0, 78.09375, 6.718541057797632),
                 (KM_TB, KM_EB, 60.0, 56.25, 2.576941016011038)]
        for times, events, tau, expected_rmst, expected_se in cases:
            with self.subTest(tau=tau, n=len(times)):
                self.close(stats.rmst(times, events, tau), {"rmst": expected_rmst, "se": expected_se})

    def test_all_censored(self):
        times, events = [40.0, 100.0, 100.0, 70.0], [0, 0, 0, 0]
        self.assertEqual(stats.kaplan_meier(times, events), [])
        self.assertEqual(stats.km_median(times, events), {"median": None, "lo": None, "hi": None})
        self.assertEqual(stats.rmst(times, events, 100.0), {"rmst": 100.0, "se": 0.0})
        with self.assertRaisesRegex(ValueError, "undefined"):
            stats.logrank(times, events, times, events)

    def test_logrank(self):
        self.close(stats.logrank(KM_T, KM_E, KM_TB, KM_EB), {"chi2": 1.2372447367643284, "p": 0.2660027217122328})
        self.close(stats.logrank(KM_T, KM_E, KM_T2, KM_E2), {"chi2": 22.003810191958685, "p": 2.7210974383541016e-06})
        self.assertEqual(stats.logrank(KM_T, KM_E, KM_T, KM_E), {"chi2": 0.0, "p": 1.0})

    def test_float_noise_times_are_grouped(self):
        self.close(stats.kaplan_meier([0.1 + 0.2, 0.3, 0.5], [1, 1, 0]), [(0.3, 1.0 / 3.0, 3, 2)])

    def test_single_run(self):
        self.assertEqual(stats.kaplan_meier([7.0], [1]), [(7.0, 0.0, 1, 1)])
        self.assertEqual(stats.km_median([7.0], [1]), {"median": 7.0, "lo": None, "hi": None})

    def test_validation(self):
        bad_inputs = [([1.0, 2.0], [1, 2]), ([1.0, 2.0], [1, None]), ([1.0, 2.0], [1, math.nan]), ([1.0, 2.0], [1]),
                      ([-1.0, 2.0], [1, 1]), ([1.0, None], [1, 1]), ([1.0, math.inf], [1, 1]), ([], [])]
        for times, events in bad_inputs:
            with self.subTest(times=times, events=events), self.assertRaises(ValueError):
                stats.kaplan_meier(times, events)
        for tau in (0.0, -1.0, 101.0, math.nan):
            with self.subTest(tau=tau), self.assertRaises(ValueError):
                stats.rmst(KM_T, KM_E, tau)


class FisherTests(Case):
    def test_known_values(self):
        # scipy 1.18.1: stats.fisher_exact([[a, b], [c, d]]).pvalue
        tables = [(9, 3, 4, 8), (12, 0, 0, 12), (0, 12, 0, 12), (3, 1, 1, 3), (7, 5, 2, 10), (1, 9, 11, 3),
                  (20, 28, 9, 39)]
        expected = [0.0995327192661962, 7.39602301050679e-07, 1.0, 0.48571428571428565, 0.08937945887737245,
                    0.0027594561852200836, 0.02532839808880102]
        self.close([stats.fisher_exact(*t) for t in tables], expected)
        self.assertEqual(stats.fisher_exact(0, 0, 0, 0), 1.0)

    def test_validation(self):
        for table in [(-1, 2, 3, 4), (1.5, 2, 3, 4), (None, 2, 3, 4), (True, 2, 3, 4)]:
            with self.subTest(table=table), self.assertRaises(ValueError):
                stats.fisher_exact(*table)


class ValidationTests(Case):
    ONE_SAMPLE = [stats.describe, stats.mean_ci_t, stats.bootstrap_ci, stats.paired_t, stats.wilcoxon_signed_rank,
                  stats.sign_test, stats.signflip_test, lambda v: stats.quantile(v, 0.5)]
    TWO_SAMPLE = [stats.welch_t, stats.mann_whitney, stats.ks_2samp, stats.permutation_test, stats.cohens_d,
                  stats.hedges_g, stats.cliffs_delta, stats.hodges_lehmann, stats.bootstrap_diff_ci,
                  stats.bootstrap_ratio_ci, lambda a, b: stats.tost_welch(a, b, -1.0, 1.0)]

    def test_empty_input_raises(self):
        for fn in self.ONE_SAMPLE:
            with self.subTest(fn=fn), self.assertRaisesRegex(ValueError, "empty"):
                fn([])
        for fn in self.TWO_SAMPLE:
            with self.subTest(fn=fn), self.assertRaisesRegex(ValueError, "empty"):
                fn([], [1.0, 2.0, 3.0])
            with self.subTest(fn=fn), self.assertRaisesRegex(ValueError, "empty"):
                fn([1.0, 2.0, 3.0], [])

    def test_too_few_values_raise(self):
        calls = [lambda: stats.bootstrap_ci([1.0]), lambda: stats.bootstrap_diff_ci([1.0], Y),
                 lambda: stats.bootstrap_ratio_ci(X, [2.0]), lambda: stats.tost_welch([1.0], Y, -1.0, 1.0),
                 lambda: stats.welch_t(X, [2.0])]
        for call in calls:
            with self.subTest(call=call), self.assertRaisesRegex(ValueError, "at least 2"):
                call()

    def test_missing_and_non_finite_values_raise(self):
        for bad in (None, math.nan, math.inf, -math.inf, "1.5", True, 10 ** 400):
            data = [1.0, 2.0, bad, 4.0]
            for fn in self.ONE_SAMPLE:
                with self.subTest(fn=fn, bad=bad), self.assertRaises(ValueError):
                    fn(data)
            for fn in self.TWO_SAMPLE:
                with self.subTest(fn=fn, bad=bad), self.assertRaises(ValueError):
                    fn([1.5, 2.5, 3.5], data)
        with self.assertRaisesRegex(ValueError, "drop_missing"):
            stats.describe([1.0, None])
        for not_a_sequence in (None, 3.0, "123"):
            with self.subTest(x=not_a_sequence), self.assertRaises(ValueError):
                stats.describe(not_a_sequence)

    def test_drop_missing_is_explicit(self):
        self.assertEqual(stats.drop_missing([1.0, None, math.nan, 2.5, float("nan")]), ([1.0, 2.5], 3))
        self.assertEqual(stats.drop_missing((3, 4)), ([3.0, 4.0], 0))
        self.assertEqual(stats.drop_missing([]), ([], 0))
        for bad in (math.inf, "x", True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                stats.drop_missing([1.0, bad])

    def test_alpha_validation(self):
        calls = [lambda a: stats.mean_ci_t(X, a), lambda a: stats.wilson_ci(3, 10, a),
                 lambda a: stats.bootstrap_ci(X, n_boot=10, alpha=a), lambda a: stats.paired_t(X, a),
                 lambda a: stats.km_median(KM_T, KM_E, a)]
        for alpha in (0.0, 1.0, -0.05, 1.5, math.nan, None, "0.05"):
            for call in calls:
                with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                    call(alpha)

    def test_seed_count_and_method_validation(self):
        for seed in (None, 1.5, "1", True):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "seed"):
                stats.bootstrap_ci(X, n_boot=10, seed=seed)
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "seed"):
                stats.permutation_test(P_A, P_B, n_perm=10, seed=seed)
        for count in (0, -5, 2.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                stats.bootstrap_ci(X, n_boot=count)
            with self.subTest(count=count), self.assertRaises(ValueError):
                stats.signflip_test(D40, n_mc=count)
        with self.assertRaisesRegex(ValueError, "method"):
            stats.bootstrap_ci(X, method="basic")
        with self.assertRaisesRegex(ValueError, "zero_method"):
            stats.wilcoxon_signed_rank(PILOT, zero_method="zsplit")
        with self.assertRaisesRegex(ValueError, "q must be"):
            stats.quantile(X, 1.5)

    def test_snapped(self):
        values = stats.snapped([0.1 + 0.2 - 0.3, -1e-12, 0.30000000000000004, 1.2345678904])
        self.assertEqual(values, [0.0, 0.0, 0.3, 1.23456789])
        self.assertEqual(math.copysign(1.0, values[1]), 1.0)  # -0.0 became 0.0


class PurityTests(Case):
    def test_inputs_are_not_mutated(self):
        data = {name: copy.deepcopy(v) for name, v in
                {"X": X, "Y": Y, "SKEW": SKEW, "D_NOISE": D_NOISE, "KM_T": KM_T, "KM_E": KM_E, "P": PVALS}.items()}
        x, y, skew, d, t, e, p = (data[k] for k in ("X", "Y", "SKEW", "D_NOISE", "KM_T", "KM_E", "P"))
        stats.describe(x), stats.quantile(x, 0.3), stats.mean_ci_t(x), stats.bootstrap_ci(skew, n_boot=200)
        stats.bootstrap_diff_ci(x, y, n_boot=200), stats.bootstrap_ratio_ci(x, y, n_boot=200)
        stats.welch_t(x, y), stats.mann_whitney(x, y), stats.ks_2samp(x, y), stats.permutation_test(x, y, n_perm=200)
        stats.tost_welch(x, y, -1.0, 1.0), stats.cohens_d(x, y), stats.hedges_g(x, y), stats.cliffs_delta(x, y)
        stats.hodges_lehmann(x, y), stats.paired_t(d), stats.wilcoxon_signed_rank(d), stats.sign_test(d)
        stats.signflip_test(d), stats.holm(p), stats.benjamini_hochberg(p), stats.kaplan_meier(t, e)
        stats.km_median(t, e), stats.rmst(t, e, 100.0), stats.logrank(t, e, t, e), stats.drop_missing(x)
        stats.snapped(d)
        self.assertEqual((x, y, skew, d, t, e, p), (X, Y, SKEW, D_NOISE, KM_T, KM_E, PVALS))

    def test_tuples_are_accepted(self):
        self.assertEqual(stats.welch_t(tuple(X), tuple(Y)), stats.welch_t(X, Y))
        self.assertEqual(stats.kaplan_meier(tuple(KM_T), tuple(KM_E)), stats.kaplan_meier(KM_T, KM_E))

    def test_same_seed_same_output(self):
        calls = [lambda seed: stats.bootstrap_ci(SKEW, n_boot=500, seed=seed),
                 lambda seed: stats.bootstrap_ci(SKEW, n_boot=500, seed=seed, method="percentile"),
                 lambda seed: stats.bootstrap_diff_ci(X, Y, n_boot=500, seed=seed),
                 lambda seed: stats.bootstrap_ratio_ci(X, Y, n_boot=500, seed=seed),
                 lambda seed: stats.permutation_test(P_A, P_B, n_perm=500, seed=seed),
                 lambda seed: stats.signflip_test(D40, n_mc=2000, seed=seed)]
        for call in calls:
            with self.subTest(call=call):
                self.assertEqual(call(7), call(7))
                self.assertNotEqual(call(7), call(8))


if __name__ == "__main__":
    unittest.main()
