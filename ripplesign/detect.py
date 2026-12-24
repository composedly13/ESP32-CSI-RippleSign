"""Per-second motion features, coverage and the AUC used in Section 7."""
import numpy as np


def per_second(t, X, lo, hi, min_frames=10):
    """Per whole second k in [lo, hi): the coefficient of variation and the frame-to-frame change.

    CV: median over subcarriers of std / mean within the second. Frame-to-frame change: mean over the second of
    ||A_n - A_(n-1)|| / ||A_n|| between consecutive frames. Seconds with fewer than min_frames frames are skipped.
    Returns (second, CV, change).
    """
    w = np.floor(t).astype(int)
    ks, cv, ch = [], [], []
    for k in range(int(np.floor(lo)), int(np.ceil(hi))):
        m = w == k
        if m.sum() >= min_frames:
            Y = X[m]
            cv.append(np.median(Y.std(axis=0) / (np.abs(Y.mean(axis=0)) + 1e-9)))
            d = np.linalg.norm(np.diff(Y, axis=0), axis=1) / (np.linalg.norm(Y[1:], axis=1) + 1e-12)
            ch.append(d.mean())
            ks.append(k)
    return np.array(ks), np.array(cv), np.array(ch)


def auc(pos, neg):
    """Area under the ROC curve: probability that a positive scores above a negative (ties count half)."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return (gt + 0.5 * eq) / (len(pos) * len(neg))


def coverage(t, t0, t1, win=2.0, bin_s=0.01):
    """Share of 10 ms slots that hold at least one frame (mean over 2 s windows)."""
    nb = int(round(win / bin_s))
    out = []
    s = t0
    while s + win <= t1 + 1e-9:
        m = (t >= s) & (t < s + win)
        out.append(len(np.unique(np.floor((t[m] - s) / bin_s).astype(int))) / nb)
        s += win
    return float(np.mean(out)) if out else float("nan")


def cv_1s(t, y, min_frames=10):
    """Median over seconds of the per-second coefficient of variation (Section 8)."""
    if len(y) < min_frames:
        return float("nan")
    w = np.floor(t - t[0]).astype(int)
    out = []
    for k in np.unique(w):
        m = w == k
        if m.sum() >= min_frames:
            mu = np.abs(y[m].mean(axis=0)) + 1e-9
            out.append(np.median(y[m].std(axis=0) / mu))
    return float(np.median(out)) if out else float("nan")
