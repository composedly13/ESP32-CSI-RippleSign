"""Unit tests on synthetic frames: no recordings needed."""
import unittest

import numpy as np

from ripplesign import detect, public, rescale, stats
from ripplesign import ripple as rp


def synthetic(n=3000, period=16.0, p_plus=0.65, h2=0.4, seed=1, rate=100.0):
    """Frames from equation (1) with flat channels, random signs and a little noise, scaled to a maximum of 1."""
    rng = np.random.default_rng(seed)
    k = np.arange(52)
    s = np.where(rng.random(n) < p_plus, 1, -1)
    H = np.abs(1 + s[:, None] * h2 * np.exp(-2j * np.pi * k[None, :] / period))
    H = H * (1 + 0.01 * rng.standard_normal(H.shape))
    A = H / H.max(1, keepdims=True)
    t = np.arange(n) / rate
    return A, t, s


class Ripple(unittest.TestCase):
    def test_period_and_fit(self):
        A, _, _ = synthetic()
        self.assertEqual(rp.best_period(A)[0], 16.0)
        _, _, r2 = rp.ripple_fit(A, 16.0)
        self.assertGreater(np.median(r2), 0.9)

    def test_sign_recovers_truth(self):
        A, t, s = synthetic()
        ph, _, _ = rp.ripple_fit(A, 16.0)
        est = rp.plus_is_majority_of(rp.ripple_sign(t, ph), t < rp.CAL_S)
        self.assertGreater(np.mean(est == s), 0.99)

    def test_independent_switching(self):
        _, _, s = synthetic(n=20000)
        p = (s == 1).mean()
        self.assertAlmostEqual(rp.switch_rate(s), rp.switch_if_independent(p), delta=0.01)
        plus, minus = rp.run_lengths(s)
        self.assertAlmostEqual(plus, 1 / (1 - p), delta=0.1)
        self.assertAlmostEqual(minus, 1 / p, delta=0.05)

    def test_public_signs(self):
        A, t, s = synthetic(p_plus=0.9)
        ph, _, r2 = rp.ripple_fit(A, 16.0)
        est = public.signs(ph, r2, t)
        est = est if (est == 1).mean() >= 0.5 else -est
        self.assertGreater(np.mean(est == s), 0.99)


class Rescale(unittest.TestCase):
    def test_keeps_frames_and_removes_sign(self):
        A, t, s = synthetic()
        X = rescale.sign_rescale(A, t, s, t < rp.CAL_S, 2.0)
        self.assertEqual(X.shape, A.shape)
        np.testing.assert_array_equal(X[s == 1], A[s == 1])
        gap_before = np.abs(A[s == 1].mean(0) - A[s == -1].mean(0)).mean()
        gap_after = np.abs(X[s == 1].mean(0) - X[s == -1].mean(0)).mean()
        self.assertLess(gap_after, 0.05 * gap_before)

    def test_fixed_ratio(self):
        A, t, s = synthetic()
        X = rescale.sign_rescale(A, t, s, t < rp.CAL_S, None)
        self.assertLess(np.abs(X[s == 1].mean(0) - X[s == -1].mean(0)).max(), 0.02)

    def test_fallback_when_one_sign_is_missing(self):
        A, t, s = synthetic(p_plus=1.0)
        np.testing.assert_array_equal(rescale.sign_rescale(A, t, s, t < rp.CAL_S, 2.0), A)


class Detect(unittest.TestCase):
    def test_auc(self):
        self.assertEqual(detect.auc([2, 3], [0, 1]), 1.0)
        self.assertEqual(detect.auc([0, 1], [2, 3]), 0.0)
        self.assertEqual(detect.auc([1, 1], [1, 1]), 0.5)

    def test_coverage(self):
        t = np.arange(0, 10, 0.01) + 0.005
        self.assertAlmostEqual(detect.coverage(t, 0, 10), 1.0)
        self.assertAlmostEqual(detect.coverage(t[::2], 0, 10), 0.5)

    def test_sign_switches_raise_frame_to_frame_change(self):
        A, t, s = synthetic()
        _, _, ch_raw = detect.per_second(t, A, 0, 30)
        X = rescale.sign_rescale(A, t, s, t < rp.CAL_S, 2.0)
        _, _, ch_fix = detect.per_second(t, X, 0, 30)
        self.assertLess(ch_fix.mean(), 0.5 * ch_raw.mean())


class Stats(unittest.TestCase):
    def test_sign_test(self):
        self.assertAlmostEqual(stats.sign_test(12, 12), 2 / 4096)
        self.assertAlmostEqual(stats.sign_test(6, 12), 1.0)
        self.assertAlmostEqual(stats.sign_test(9, 12), 0.14599609375)

    def test_copy_pairs(self):
        gid = np.array([0, 0, 0, 1, 2, 2])
        a, b = stats.copy_pairs(gid)
        np.testing.assert_array_equal(a, [0, 1, 4])
        np.testing.assert_array_equal(b, [1, 2, 5])
        a, b = stats.copy_pairs(gid, np.array([True, False, True, True, True, True]))
        np.testing.assert_array_equal(a, [0, 4])

    def test_bootstrap_is_seeded(self):
        x = np.arange(12.0)
        self.assertEqual(stats.bootstrap_mean_ci(x), stats.bootstrap_mean_ci(x))


if __name__ == "__main__":
    unittest.main()
