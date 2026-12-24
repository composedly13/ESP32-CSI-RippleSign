"""Ripple and sign switching in public ESP32 CSI data sets recorded with other APs (Section 6.3, Table 2, Fig. 3).

The analysis is the one used for the paper's own recordings, with two changes for data that were not recorded
for this question: the period is searched over a wider grid (4 to 30 subcarriers), and the axis between the two
phase clusters is set from the frames whose own fit reaches R2 >= 0.7 (when a 5 s window has at least 5 of them).
"""
import numpy as np

from . import ripple as rp

P_GRID_PUBLIC = np.arange(4.0, 30.01, 0.25)


def best_period(X, grid=P_GRID_PUBLIC):
    """Period with the highest median R2 over the frames in X, and that median."""
    r2 = np.array([np.median(rp.ripple_fit(X, P)[2]) for P in grid])
    j = int(np.argmax(r2))
    return float(grid[j]), float(r2[j])


def signs(phase, r2, t, win=rp.AXIS_WIN_S, r2_min=rp.R2_CONFIDENT):
    """Ripple sign per frame, around an axis set from the well-fitted frames of each window."""
    s = np.zeros(len(phase), int)
    hi = r2 >= r2_min
    w = np.floor((t - t[0]) / win).astype(int)
    prev = None
    for k in np.unique(w):
        m = w == k
        ref = m & hi if (m & hi).sum() >= 5 else m
        axis = np.angle(np.mean(np.exp(2j * phase[ref]))) / 2
        if prev is not None and np.cos(axis - prev) < 0:
            axis += np.pi
        s[m] = np.where(np.cos(phase[m] - axis) >= 0, 1, -1)
        prev = axis
    return s


def analyze(recordings, period):
    """Totals over a group of recordings that share one AP and receiver setup.

    recordings: list of dicts with A (frames x subcarriers, each frame scaled to a maximum of 1), t (s),
    legacy (bool per frame: non-HT) and stbc (bool per frame). Switching is counted between neighbouring frames
    within each recording, over all frames and over the frames with R2 >= 0.7.
    """
    acc = dict(frames=0, hi=0, stbc=0, legacy=0, pairs_all=0, sw_all=0, ind_all=0.0, pairs_hi=0, sw_hi=0,
               ind_hi=0.0, leg_maj=0, leg_hi=0, leg_hi_maj=0, leg_r2_max=0.0)
    for d in recordings:
        ph, _, r2 = rp.ripple_fit(d["A"], period)
        s = signs(ph, r2, d["t"])
        hi, leg = r2 >= rp.R2_CONFIDENT, np.asarray(d["legacy"], bool)
        p = (s == 1).mean()
        acc["frames"] += len(s)
        acc["hi"] += int(hi.sum())
        acc["stbc"] += int(np.sum(d["stbc"]))
        acc["legacy"] += int(leg.sum())
        acc["pairs_all"] += len(s) - 1
        acc["sw_all"] += int((s[1:] != s[:-1]).sum())
        acc["ind_all"] += rp.switch_if_independent(p) * (len(s) - 1)
        sk = s[hi]
        if len(sk) > 1:
            q = (sk == 1).mean()
            acc["pairs_hi"] += len(sk) - 1
            acc["sw_hi"] += int((sk[1:] != sk[:-1]).sum())
            acc["ind_hi"] += rp.switch_if_independent(q) * (len(sk) - 1)
        maj = 1 if p >= 0.5 else -1
        acc["leg_maj"] += int((s[leg] == maj).sum())
        acc["leg_hi"] += int((leg & hi).sum())
        acc["leg_hi_maj"] += int((s[leg & hi] == maj).sum())
        if leg.any():
            acc["leg_r2_max"] = max(acc["leg_r2_max"], float(r2[leg].max()))
    acc["switch_all"] = acc["sw_all"] / acc["pairs_all"]
    acc["indep_all"] = acc["ind_all"] / acc["pairs_all"]
    acc["switch_hi"] = acc["sw_hi"] / acc["pairs_hi"] if acc["pairs_hi"] else float("nan")
    acc["indep_hi"] = acc["ind_hi"] / acc["pairs_hi"] if acc["pairs_hi"] else float("nan")
    acc["hi_share"] = acc["hi"] / acc["frames"]
    acc["stbc_share"] = acc["stbc"] / acc["frames"]
    return acc
