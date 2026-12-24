"""Sign rescaling: a frame-preserving correction of the ripple sign (Section 5, Algorithm 1).

For a time window W, the per-subcarrier ratio r_W(k) = mean_{W, s=+1}[A(k)] / mean_{W, s=-1}[A(k)] moves the "-"
frames onto the "+" pattern: A(k) <- r_W(k) A(k) for every "-" frame of W. The "+" frames are left as they are, so
the output has the same frames as the input.
"""
import numpy as np

MIN_FRAMES = 5   # frames of each sign needed in a window; otherwise the ratio of the first 10 s is used


def ratio(A, plus, minus):
    """Per-subcarrier ratio of the mean "+" amplitude to the mean "-" amplitude."""
    return A[plus].mean(0) / (A[minus].mean(0) + 1e-12)


def sign_rescale(A, t, s, cal, win=2.0):
    """Rescale the "-" frames of A.

    A: frames x subcarriers (normalized amplitude); t: time in s; s: sign (+1, -1) per frame;
    cal: frames of the first 10 s, for the fallback ratio r0; win: window length in s, or None for the ratio r0
    fixed from the first 10 s.
    """
    X = A.copy()
    cp, cn = cal & (s == 1), cal & (s == -1)
    r0 = ratio(A, cp, cn) if (cp.sum() >= MIN_FRAMES and cn.sum() >= MIN_FRAMES) else np.ones(A.shape[1])
    if win is None:
        X[s == -1] = A[s == -1] * r0
        return X
    w = np.floor((t - t[0]) / win).astype(int)
    for k in np.unique(w):
        m = w == k
        mp, mn = m & (s == 1), m & (s == -1)
        r = ratio(A, mp, mn) if (mp.sum() >= MIN_FRAMES and mn.sum() >= MIN_FRAMES) else r0
        X[mn] = A[mn] * r
    return X
