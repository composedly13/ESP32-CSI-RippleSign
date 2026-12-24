"""Per-frame quantities of one board recording, the input of every analysis in the paper."""
import glob
import os
from dataclasses import dataclass

import numpy as np

from . import io
from . import ripple as rp

BOARDS = ("B1", "B2", "B3", "B4")
EXPERIMENTS = {"e2_empty": "empty room", "e3_walk": "walking", "e4_refap": "reference AP"}


@dataclass
class Frames:
    """Frames addressed to the board, from SETTLE_S after it got its IP address, in arrival order."""
    host: np.ndarray    # host arrival time, ns
    A: object           # normalized amplitude (float32), frames x valid subcarriers (max 1 per frame)
    s: np.ndarray       # ripple sign, +1 / -1, "+" = larger class in the first CAL_S seconds
    r2: np.ndarray      # R2 of each frame's ripple fit
    phase: np.ndarray   # ripple phase, rad
    first: np.ndarray   # first copy of a reply (not a retransmission)
    gid: np.ndarray     # reply id shared by the copies of one reply
    retry: np.ndarray   # retry bit of the 802.11 frame control field
    rssi: np.ndarray    # dBm
    stbc: np.ndarray    # STBC field of the receive control
    label: np.ndarray   # frame format, e.g. "HT40-m0", "nonHT-6M"
    mode: str           # receive mode of the board

    @property
    def t(self):
        """Seconds since the first frame."""
        return (self.host - self.host[0]) / 1e9


def runs(data_dir, exp):
    """Run folders of one experiment, in order."""
    return sorted(glob.glob(os.path.join(data_dir, exp, "r0*_*")))


def run_name(run_dir):
    return os.path.basename(os.path.normpath(run_dir))[:3]


def extract(board_csv, period, keep_amplitude=True):
    """Read one board file and compute the per-frame quantities with the given ripple period.

    keep_amplitude=False drops A (frames x subcarriers) to save memory where only the signs are needed.
    """
    b = io.Board(board_csv)
    c = b.c
    if b.mode not in io.RX_MODES:
        raise ValueError("%s: not a receiving board (mode %s)" % (board_csv, b.mode))
    sel = c["d"] == io.D_TO_ME
    ip = b.connected_host_ns()
    if ip:
        sel &= c["host_ns"] >= ip + int(rp.SETTLE_S * 1e9)
    idx, A, _ = io.normalized_amplitude(b, sel)
    host = c["host_ns"][idx]
    t = (host - host[0]) / 1e9
    phase, _, r2 = rp.ripple_fit(A, period)
    s = rp.plus_is_majority_of(rp.ripple_sign(t, phase), t < rp.CAL_S)
    ti = np.flatnonzero(sel)
    first, gid = io.first_copy_mask(c["t_us"][ti], c["sn"][ti], rp.RETX_WIN_US)
    pos = np.searchsorted(ti, idx)
    return Frames(host=host, A=A.astype(np.float32) if keep_amplitude else None, s=s.astype(np.int8), r2=r2, phase=phase, first=first[pos], gid=gid[pos],
                  retry=((c["fc"][idx] >> 11) & 1).astype(bool), rssi=c["rssi"][idx].astype(np.int16),
                  stbc=c["stbc"][idx].astype(np.int8), label=b.detail_labels()[idx].astype(str), mode=b.mode)


def amplitude(board_csv):
    """Normalized amplitude of the frames that `extract` uses, without the ripple fit (for the period search)."""
    b = io.Board(board_csv)
    c = b.c
    sel = c["d"] == io.D_TO_ME
    ip = b.connected_host_ns()
    if ip:
        sel &= c["host_ns"] >= ip + int(rp.SETTLE_S * 1e9)
    return io.normalized_amplitude(b, sel)[1]


def board_periods(data_dir):
    """Best ripple period of each board in empty-room run 1, used for every recording of that board."""
    rd = runs(data_dir, "e2_empty")[0]
    return {bd: rp.best_period(amplitude(os.path.join(rd, bd + ".csv")))[0] for bd in BOARDS}


class Cache:
    """Extract each board recording once and keep it in memory.

    The amplitudes of the empty-room runs (4 million frames) are not kept: only their signs are used.
    """

    def __init__(self, data_dir, periods=None, verbose=True):
        self.data_dir = data_dir
        self.periods = periods or board_periods(data_dir)
        self.verbose = verbose
        self._d = {}

    def get(self, exp, run_dir, board):
        key = (exp, run_name(run_dir), board)
        if key not in self._d:
            if self.verbose:
                print("  reading %s %s %s" % key, flush=True)
            self._d[key] = extract(os.path.join(run_dir, board + ".csv"), self.periods[board],
                                   keep_amplitude=exp != "e2_empty")
        return self._d[key]

    def all(self, exp):
        """(run name, board, Frames) for every board-run of one experiment."""
        return [(run_name(rd), bd, self.get(exp, rd, bd)) for rd in runs(self.data_dir, exp) for bd in BOARDS]
