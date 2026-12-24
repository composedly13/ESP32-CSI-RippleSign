"""Read the board recordings of the ESP32-CSI-RippleSign dataset.

Each line of a board file is ``<host time ns>,<one line sent by the board>``. The line formats are listed in the
dataset card (https://huggingface.co/datasets/TaeyounKim/ESP32-CSI-RippleSign).
"""
import base64
import binascii
import json
import os

import numpy as np

C_FIELDS = [
    "n", "t_us", "d", "fc", "sn", "rs", "rssi", "nf", "rate", "sig", "mcs", "cwb",
    "stbc", "fec", "sgi", "smooth", "nsnd", "aggr", "ampdu", "ch", "sch", "ant",
    "siglen", "rxst", "len", "fwi",
]
STAT_FIELDS = [
    "t_us", "cb_all", "cb_peer", "q_drop", "lines", "ping_tx", "ping_rx", "ping_err",
    "heap", "conn", "rssi", "q_free_min",
]
CSI_KEEP_BYTES = 128
B64_LEN = ((CSI_KEEP_BYTES + 2) // 3) * 4

# where a received frame was addressed
D_TO_ME, D_BCAST, D_OTHER = 0, 1, 2

RX_MODES = ("rx_router", "rx_refap")


def format_label(sig, rate, cwb, stbc):
    """Frame format: 11b (DSSS/CCK), nonHT (OFDM), HT20 or HT40, with +STBC for space-time coding."""
    if sig == 0:
        name = "11b" if rate <= 7 else "nonHT"
    elif sig == 1:
        name = "HT40" if cwb else "HT20"
    elif sig == 3:
        name = "VHT"
    else:
        name = "sig%d" % sig
    if stbc:
        name += "+STBC"
    return name


# ESP-IDF wifi_phy_rate_t: legacy (non-HT) rate code -> Mbps
RATE_MBPS = {0: 1, 1: 2, 2: 5.5, 3: 11, 5: 2, 6: 5.5, 7: 11, 8: 48, 9: 24, 10: 12, 11: 6, 12: 54, 13: 36,
             14: 18, 15: 9}


def detail_label(sig, rate, mcs, cwb, stbc):
    """Format with its rate, e.g. HT40-m3, HT20-m7, nonHT-6M, 11b-1M."""
    base = format_label(sig, rate, cwb, 0)
    if sig == 0:
        mb = RATE_MBPS.get(int(rate))
        tail = ("%gM" % mb) if mb is not None else ("r%d" % rate)
    else:
        tail = "m%d" % mcs
    return "%s-%s%s" % (base, tail, "+STBC" if stbc else "")


def first_copy_mask(t_us, sn, win_us=50000):
    """Mark retransmitted copies: the same sequence number again within win_us is a copy.

    t_us and sn are in time order. Returns (is first copy, reply id). Copies closer than win_us to each
    other stay in one reply. sn == -1 (no header) is always a first copy.
    """
    t_us = np.asarray(t_us, dtype=np.int64)
    sn = np.asarray(sn, dtype=np.int64)
    first = np.ones(len(sn), bool)
    gid = np.zeros(len(sn), np.int64)
    last_t = {}
    last_g = {}
    g = -1
    for i in range(len(sn)):
        k = int(sn[i])
        if k >= 0 and k in last_t and t_us[i] - last_t[k] <= win_us:
            first[i] = False
            gid[i] = last_g[k]
        else:
            g += 1
            gid[i] = g
            last_g[k] = g
        last_t[k] = int(t_us[i])
    return first, gid


class Board:
    """All lines of one board in one run."""

    def __init__(self, path):
        self.path = path
        self.name = os.path.splitext(os.path.basename(path))[0]
        self.hello = []
        self.cfg = []
        self.conn = []
        self.disc = []
        self.ip = []
        self.logs = []
        self.events = []
        self.malformed = 0
        self.malformed_after_hello = 0
        stat_rows = []
        stat_host = []
        c_rows = []
        c_host = []
        c_csi = []
        seen_hello = False

        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                raw = raw.rstrip("\n")
                k = raw.find(",")
                if k <= 0:
                    continue
                try:
                    host = int(raw[:k])
                except ValueError:
                    continue
                line = raw[k + 1:]
                tag = line.split(",", 1)[0]
                if tag == "C":
                    parts = line.split(",")
                    if len(parts) != 28 or len(parts[27]) != B64_LEN:
                        self._bad(seen_hello)
                        continue
                    try:
                        vals = [int(p, 16) if i == 3 else int(p) for i, p in enumerate(parts[1:27])]
                        b = base64.b64decode(parts[27], validate=True)
                    except (ValueError, binascii.Error):
                        self._bad(seen_hello)
                        continue
                    if len(b) != CSI_KEEP_BYTES:
                        self._bad(seen_hello)
                        continue
                    c_rows.append(vals)
                    c_host.append(host)
                    c_csi.append(b)
                elif tag == "STAT":
                    parts = line.split(",")
                    if len(parts) != 13:
                        self._bad(seen_hello)
                        continue
                    try:
                        stat_rows.append([int(p) for p in parts[1:]])
                        stat_host.append(host)
                    except ValueError:
                        self._bad(seen_hello)
                elif tag == "HELLO":
                    seen_hello = True
                    self.hello.append((host, line.split(",")[1:]))
                elif tag == "CFG":
                    kv = {}
                    for item in line.split(",")[1:]:
                        if "=" in item:
                            a, b2 = item.split("=", 1)
                            kv[a] = b2
                    self.cfg.append((host, kv))
                elif tag == "CONN":
                    self.conn.append((host, line.split(",", 7)[1:]))
                elif tag == "DISC":
                    self.disc.append((host, line.split(",")[1:]))
                elif tag == "IP":
                    self.ip.append((host, line.split(",")[1:]))
                elif tag == "LOG":
                    self.logs.append((host, line[4:]))
                elif tag in ("APUP", "STA+", "STA-"):
                    self.events.append((host, line))
                else:
                    if line.strip():
                        self._bad(seen_hello)

        self.mac = self.hello[-1][1][0] if self.hello else None
        self.mode = self.hello[-1][1][1] if self.hello else None

        c = np.array(c_rows, dtype=np.int64).reshape(-1, len(C_FIELDS))
        self.c = {name: c[:, i] for i, name in enumerate(C_FIELDS)}
        self.c["host_ns"] = np.array(c_host, dtype=np.int64)
        self.c["t_us"] = unwrap_u32(self.c["t_us"])
        self.raw = (np.frombuffer(b"".join(c_csi), dtype=np.int8).reshape(-1, CSI_KEEP_BYTES)
                    if c_csi else np.zeros((0, CSI_KEEP_BYTES), np.int8))
        s = np.array(stat_rows, dtype=np.int64).reshape(-1, len(STAT_FIELDS))
        self.stat = {name: s[:, i] for i, name in enumerate(STAT_FIELDS)}
        self.stat["host_ns"] = np.array(stat_host, dtype=np.int64)

    def _bad(self, seen_hello):
        self.malformed += 1
        if seen_hello:
            self.malformed_after_hello += 1

    @property
    def nframes(self):
        return len(self.c["n"])

    def labels(self):
        c = self.c
        return np.array([format_label(a, b, d, e) for a, b, d, e in
                         zip(c["sig"], c["rate"], c["cwb"], c["stbc"])], dtype=object)

    def detail_labels(self):
        c = self.c
        return np.array([detail_label(a, b, m, d, e) for a, b, m, d, e in
                         zip(c["sig"], c["rate"], c["mcs"], c["cwb"], c["stbc"])], dtype=object)

    def seq_gaps(self):
        """Numbers the board counter skipped (restarts after a reboot are not gaps)."""
        n = self.c["n"]
        if len(n) < 2:
            return 0
        dn = np.diff(n)
        return int(np.sum(dn[dn > 1] - 1))

    def reboots(self):
        n = self.c["n"]
        return int(np.sum(np.diff(n) <= 0)) if len(n) > 1 else 0

    def q_drop(self):
        q = self.stat["q_drop"]
        return int(q.max()) if len(q) else 0

    def connected_host_ns(self):
        """Host time of the first IP line (None if the board never got an address)."""
        return self.ip[0][0] if self.ip else None


def unwrap_u32(t):
    t = np.asarray(t, dtype=np.int64)
    if len(t) < 2:
        return t
    jumps = np.diff(t) < -(1 << 31)
    return t + np.concatenate([[0], np.cumsum(jumps)]) * (1 << 32)


# ---------------------------------------------------------------------------
# CSI values
# ---------------------------------------------------------------------------

def lltf_complex(raw, sch):
    """64 int8 [imaginary, real] pairs -> 64 complex values in frequency order (lowest subcarrier first).

    Without a secondary channel (sch == 0) the buffer runs 0..31, -32..-1, so it is reordered to -32..31.
    With a secondary channel (above or below) the buffer is already in frequency order.
    """
    raw = np.asarray(raw, dtype=np.float32).reshape(len(raw), 64, 2)
    z = raw[:, :, 1] + 1j * raw[:, :, 0]
    sch = np.asarray(sch)
    out = z.copy()
    m = sch == 0
    if np.any(m):
        out[m] = np.concatenate([z[m][:, 32:], z[m][:, :32]], axis=1)
    return out


def valid_mask(amp, fwi_any):
    """Subcarriers that are non-zero in at least half the frames.

    If the first four bytes were ever flagged invalid, those subcarriers are dropped too.
    """
    if len(amp) == 0:
        return np.zeros(64, bool)
    mask = np.mean(amp > 0, axis=0) >= 0.5
    if fwi_any:
        # buffer entries 0 and 1 = frequency positions 32 and 33 without a secondary channel, 0 and 1 with one
        mask[[0, 1, 32, 33]] = False
    return mask


def normalized_amplitude(board, sel=None):
    """Amplitude of the selected frames (each frame scaled to a maximum of 1) and the valid-subcarrier mask."""
    c = board.c
    idx = np.arange(board.nframes) if sel is None else np.flatnonzero(sel)
    z = lltf_complex(board.raw[idx], c["sch"][idx])
    amp = np.abs(z)
    mask = valid_mask(amp, bool(np.any(c["fwi"][idx])))
    a = amp[:, mask]
    mx = a.max(axis=1, keepdims=True)
    mx[mx == 0] = 1
    return idx, a / mx, mask


def load_events(path):
    events = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                p = line.rstrip("\n").split(",", 2)
                if len(p) >= 2 and p[0].isdigit():
                    events.append((int(p[0]), p[1], p[2] if len(p) > 2 else ""))
    return events


def load_run(run_dir):
    """Read one run folder: every board file, meta.json and events.csv."""
    meta = {}
    mp = os.path.join(run_dir, "meta.json")
    if os.path.exists(mp):
        with open(mp, encoding="utf-8") as f:
            meta = json.load(f)
    events = load_events(os.path.join(run_dir, "events.csv"))
    boards = []
    for fn in sorted(os.listdir(run_dir)):
        if fn.endswith(".csv") and fn != "events.csv":
            boards.append(Board(os.path.join(run_dir, fn)))
    return meta, events, boards


def find_runs(path):
    """A run folder, or every run folder (one holding events.csv) directly inside an experiment folder."""
    path = path.rstrip("/")
    if os.path.exists(os.path.join(path, "events.csv")):
        return [path]
    return sorted(os.path.join(path, d) for d in os.listdir(path)
                  if os.path.isdir(os.path.join(path, d)) and os.path.exists(os.path.join(path, d, "events.csv")))
