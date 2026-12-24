"""Statistics of Section 6 (independence of the sign) and Section 7 (intervals and tests over board-runs)."""
from math import comb

import numpy as np


def copy_pairs(gid, keep=None):
    """Index pairs (a, b) of consecutive copies of one reply, among the kept frames, in arrival order."""
    o = np.flatnonzero(np.ones(len(gid), bool) if keep is None else keep)
    g = gid[o]
    same = g[1:] == g[:-1]
    return o[:-1][same], o[1:][same]


def lag1_autocorrelation(s):
    s = np.asarray(s, float)
    return float(np.corrcoef(s[:-1], s[1:])[0, 1])


def nearest_within(ha, hb, tol_ns=1_000_000):
    """For each time in ha, the index of the nearest time in hb, and whether it lies within tol_ns."""
    j = np.clip(np.searchsorted(hb, ha), 1, len(hb) - 1)
    jj = np.where(np.abs(hb[j] - ha) < np.abs(hb[j - 1] - ha), j, j - 1)
    return jj, np.abs(hb[jj] - ha) <= tol_ns


def phi(x, y):
    """Phi coefficient of two +1/-1 sequences (Pearson correlation)."""
    return float(np.corrcoef(np.asarray(x, float), np.asarray(y, float))[0, 1])


def bootstrap_mean_ci(x, n=10000, seed=0, level=95):
    """Mean of x and its percentile bootstrap interval (resampling the elements of x)."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    bs = np.array([rng.choice(x, len(x)).mean() for _ in range(n)])
    lo, hi = np.percentile(bs, [(100 - level) / 2, 100 - (100 - level) / 2])
    return float(x.mean()), float(lo), float(hi)


def sign_test(k, n):
    """Two-sided exact binomial test of k successes in n trials against p = 0.5."""
    pk = comb(n, k) / 2 ** n
    p = sum(comb(n, i) for i in range(n + 1) if comb(n, i) / 2 ** n <= pk * (1 + 1e-7)) / 2 ** n
    return min(1.0, p)
