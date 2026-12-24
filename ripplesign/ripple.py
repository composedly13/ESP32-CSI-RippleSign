"""The cyclic-shift ripple and its sign.

Two transmit chains with a cyclic-shift difference dt reach a one-antenna receiver as
H(k) = H1(k) + s * H2(k) * exp(-j 2 pi k df dt), so the amplitude ripples along the subcarriers with period
P = 1 / (df dt): 16 subcarriers for df = 312.5 kHz and dt = 200 ns. Changing the relative sign s moves the ripple by
half a period.
"""
import numpy as np

SETTLE_S = 5.0                         # frames from this long after the board got its IP address
CAL_S = 10.0                           # first seconds, used for the "+" class and the fixed ratio
RETX_WIN_US = 50000                    # same sequence number again within this time = retransmitted copy
P_GRID = np.arange(12.0, 22.01, 0.25)  # ripple periods searched, in subcarriers
PREDICTED_PERIOD = 16.0                # 1 / (312.5 kHz x 200 ns)
AXIS_WIN_S = 5.0                       # window for re-estimating the axis between the two phase clusters
R2_CONFIDENT = 0.7                     # frames whose own fit reaches this are used in the robustness check


def ripple_fit(x, P):
    """Fit a straight line plus one sinusoid of period P (subcarriers) to every frame.

    x: frames x subcarriers, each frame scaled to a maximum of 1.
    Returns the phase of the sinusoid (rad), its amplitude, and R2: the share of the variance left after the
    line that the sinusoid explains.
    """
    n = x.shape[1]
    k = np.arange(n, dtype=float)
    ph = 2 * np.pi * k / P
    A = np.stack([np.ones(n), (k - k.mean()) / k.std(), np.cos(ph), np.sin(ph)], axis=1)
    coef = np.linalg.lstsq(A, x.T, rcond=None)[0]
    c, s = coef[2], coef[3]
    fit = (A[:, 2:] @ coef[2:]).T
    resid = x - (A[:, :2] @ coef[:2]).T
    r2 = np.sum(fit ** 2, axis=1) / (np.sum(resid ** 2, axis=1) + 1e-12)
    return np.arctan2(-s, c), np.hypot(c, s), r2


def best_period(x, max_frames=6000, grid=P_GRID):
    """The period on the grid with the highest median R2: (period, its median R2, median R2 at 16)."""
    sub = x if len(x) <= max_frames else x[np.linspace(0, len(x) - 1, max_frames).astype(int)]
    r2 = np.array([np.median(ripple_fit(sub, P)[2]) for P in grid])
    j = int(np.argmax(r2))
    return float(grid[j]), float(r2[j]), float(np.median(ripple_fit(sub, PREDICTED_PERIOD)[2]))


def sign_axis(t, phase, win=AXIS_WIN_S):
    """Axis between the two phase clusters, re-estimated every `win` seconds so that a slow drift is followed.

    In each window the axis is kept on the same side as in the previous one, so "+" keeps its meaning.
    """
    out = np.zeros(len(phase))
    w = np.floor((t - t[0]) / win).astype(int)
    prev = None
    for k in np.unique(w):
        m = w == k
        axis = np.angle(np.mean(np.exp(2j * phase[m]))) / 2
        if prev is not None and np.cos(axis - prev) < 0:
            axis += np.pi
        out[m] = axis
        prev = axis
    return out


def ripple_sign(t, phase):
    """Split the ripple phase into +1 and -1 around the moving axis."""
    axis = sign_axis(t, phase)
    return np.where(np.cos(phase - axis) >= 0, 1, -1)


def plus_is_majority_of(s, cal):
    """Flip the signs so that "+" is the larger class among the frames in `cal` (the first 10 s)."""
    return s if (s[cal] == 1).mean() >= 0.5 else -s


def switch_rate(s):
    """Share of neighbouring frames whose sign differs."""
    s = np.asarray(s)
    return float(np.mean(s[1:] != s[:-1])) if len(s) > 1 else float("nan")


def switch_if_independent(p):
    """Expected switching rate when every frame's sign is drawn independently with P(+) = p."""
    return 2 * p * (1 - p)


def run_lengths(s):
    """Mean length of the runs of "+" and of "-"."""
    s = np.asarray(s)
    ch = np.flatnonzero(np.diff(s) != 0)
    edges = np.r_[0, ch + 1, len(s)]
    L = np.diff(edges)
    v = s[edges[:-1]]
    return L[v == 1].mean(), L[v == -1].mean()


def boxcar(x, w=16):
    """Moving average of w points along the subcarriers (valid part only)."""
    k = np.ones(w) / w
    return np.array([np.convolve(row, k, mode="valid") for row in x])


def remove_ripple(x, P):
    """Subtract the best-fitting sinusoid of period P from every frame."""
    n = x.shape[1]
    ph = 2 * np.pi * np.arange(n) / P
    A = np.stack([np.cos(ph), np.sin(ph)], axis=1)
    coef = np.linalg.pinv(A) @ (x - x.mean(axis=1, keepdims=True)).T
    return x - (A @ coef).T
