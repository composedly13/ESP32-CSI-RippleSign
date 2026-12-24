"""The paper's analyses of its own recordings, one function per section. Each returns pandas tables."""
import glob
import os
from itertools import combinations

import numpy as np
import pandas as pd

from . import detect, io
from . import ripple as rp
from . import stats as st
from .frames import BOARDS, runs
from .rescale import sign_rescale

WINDOWS_S = (0.5, 1.0, 2.0, 5.0, 10.0)
METHODS = ("raw", "majority", "boxcar16", "ripple_subtract", "signscale_cal") + tuple(
    "signscale_win%gs" % w for w in WINDOWS_S)


# ---------------------------------------------------------------- Table 1 and Section 4
def recordings(cache):
    """Frames used per board-run (Table 1) and the share of "+" per board-run."""
    rows = []
    for exp in ("e2_empty", "e3_walk", "e4_refap"):
        for run, bd, d in cache.all(exp):
            rows.append(dict(exp=exp, run=run, board=bd, mode=d.mode, frames=len(d.s), p_plus=float((d.s == 1).mean()),
                             period=cache.periods[bd]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Section 6.1 and 6.4
def sign_independence(cache):
    """Per board-run: switching, copies of one reply, autocorrelation, run lengths, and the R2 >= 0.7 check."""
    rows = []
    for exp in ("e2_empty", "e3_walk"):
        for run, bd, d in cache.all(exp):
            s = d.s.astype(int)
            p = (s == 1).mean()
            a, b = st.copy_pairs(d.gid)
            hi = d.r2 >= rp.R2_CONFIDENT
            s7 = s[hi]
            p7 = (s7 == 1).mean()
            a7, b7 = st.copy_pairs(d.gid, hi)
            rplus, rminus = rp.run_lengths(s)
            rows.append(dict(
                exp=exp, run=run, board=bd, n=len(s), p=p, retry=d.retry.mean(), stbc=int((d.stbc != 0).sum()),
                switch=rp.switch_rate(s), indep=rp.switch_if_independent(p), acf1=st.lag1_autocorrelation(s),
                run_plus=rplus, run_minus=rminus, run_plus_geo=1 / (1 - p), run_minus_geo=1 / p,
                pairs=len(a), pair_changed=int((s[a] != s[b]).sum()), p_copies=(s[np.r_[a, b]] == 1).mean() if len(a) else np.nan,
                kept07=hi.mean(), switch07=rp.switch_rate(s7), indep07=rp.switch_if_independent(p7),
                pairs07=len(a7), pair_changed07=int((s[a7] != s[b7]).sum()), r2_median=float(np.median(d.r2))))
    return pd.DataFrame(rows)


def crossboard_phi(cache, tol_ns=1_000_000):
    """Sign agreement between boards for frames received within 1 ms of each other."""
    rows = []
    for exp in ("e2_empty", "e3_walk"):
        for rd in runs(cache.data_dir, exp):
            D = {bd: cache.get(exp, rd, bd) for bd in BOARDS}
            for a, b in combinations(BOARDS, 2):
                jj, m = st.nearest_within(D[a].host, D[b].host, tol_ns)
                rows.append(dict(exp=exp, run=os.path.basename(rd)[:3], pair=a + "-" + b, n=int(m.sum()),
                                 phi=st.phi(D[a].s[m], D[b].s[jj[m]])))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Section 6.2
def format_shares(cache):
    """Frames, "+" frames and summed RSSI per sign, by experiment, run, board and frame format."""
    rows = []
    for exp in ("e2_empty", "e3_walk"):
        for run, bd, d in cache.all(exp):
            s = d.s
            for lab in np.unique(d.label):
                m = d.label == lab
                mp, mm = m & (s == 1), m & (s == -1)
                rows.append(dict(exp=exp, run=run, board=bd, label=lab, n=int(m.sum()), nplus=int(mp.sum()),
                                 rssi_sum_plus=float(d.rssi[mp].sum()), rssi_sum_minus=float(d.rssi[mm].sum())))
    return pd.DataFrame(rows)


def majority_strength(F, min_frames=1000):
    """Per experiment, board and format (runs pooled): share of the majority sign and its RSSI advantage (dB)."""
    G = F.groupby(["exp", "board", "label"]).agg(n=("n", "sum"), nplus=("nplus", "sum"), sp=("rssi_sum_plus", "sum"),
                                                  sm=("rssi_sum_minus", "sum")).reset_index()
    G["nminus"] = G.n - G.nplus
    G["p"] = G.nplus / G.n
    G["majority_share"] = np.maximum(G.p, 1 - G.p)
    with np.errstate(invalid="ignore", divide="ignore"):
        rp_, rm_ = G.sp / G.nplus, G.sm / G.nminus
    G["majority_rssi_advantage_db"] = np.where(G.p >= 0.5, rp_ - rm_, rm_ - rp_)
    G["enough_frames"] = (G.nplus >= min_frames) & (G.nminus >= min_frames)
    return G.drop(columns=["sp", "sm"])


# ---------------------------------------------------------------- Section 7
def walk_detection(cache):
    """AUC of the per-second CV and frame-to-frame change, walking seconds against standing seconds."""
    rows, curves, switch_change = [], {}, []
    for rd in runs(cache.data_dir, "e3_walk"):
        run = os.path.basename(rd)[:3]
        ev = {e[1]: e[0] for e in io.load_events(os.path.join(rd, "events.csv"))}
        for bd in BOARDS:
            d = cache.get("e3_walk", rd, bd)
            A, s = d.A.astype(float), d.s.astype(int)
            th = (d.host - ev["walk_start"]) / 1e9           # time 0 = walk start
            t_start = (ev["start"] - ev["walk_start"]) / 1e9
            lo, hi = t_start + rp.CAL_S, 120.0                 # standing after the first 10 s, then 120 s walking
            cal = th < t_start + rp.CAL_S
            keep = s == 1                                      # majority sign of the first 10 s
            whole = s == (1 if (s == 1).mean() >= 0.5 else -1)  # majority sign of the whole run (hindsight)
            meth = {"raw": (th, A), "majority": (th[keep], A[keep]), "majority_whole_run": (th[whole], A[whole]),
                    "boxcar16": (th, rp.boxcar(A, 16)), "ripple_subtract": (th, rp.remove_ripple(A, cache.periods[bd])),
                    "signscale_cal": (th, sign_rescale(A, th, s, cal, None))}
            for w in WINDOWS_S:
                meth["signscale_win%gs" % w] = (th, sign_rescale(A, th, s, cal, w))
            for name, (t, X) in meth.items():
                ks, cv, ch = detect.per_second(t, X, lo, hi)
                wk, sd = ks >= 0, ks < 0
                rows.append(dict(run=run, board=bd, method=name, auc_cv=detect.auc(cv[wk], cv[sd]),
                                 auc_change=detect.auc(ch[wk], ch[sd]),
                                 coverage=detect.coverage(t[(t >= lo) & (t < hi)], lo, hi),
                                 n_walk=int(wk.sum()), n_stand=int(sd.sum()),
                                 first10s_sign_is_minority=bool((s == 1).mean() < 0.5)))
                if run == "r01" and bd == "B1":
                    curves[name] = pd.DataFrame(dict(second=ks, cv=cv, change=ch))
            # frame-to-frame change of the raw amplitude at a sign switch and between frames of one sign
            an = (th >= lo) & (th < hi)
            dd = np.linalg.norm(np.diff(A, axis=0), axis=1) / (np.linalg.norm(A[1:], axis=1) + 1e-12)
            sw, tt, inn = s[1:] != s[:-1], th[1:], an[1:] & an[:-1]
            switch_change.append(dict(run=run, board=bd,
                                      switch_stand=np.median(dd[inn & sw & (tt < 0)]), same_stand=np.median(dd[inn & ~sw & (tt < 0)]),
                                      switch_walk=np.median(dd[inn & sw & (tt >= 0)]), same_walk=np.median(dd[inn & ~sw & (tt >= 0)])))
    return pd.DataFrame(rows), curves, pd.DataFrame(switch_change)


def detection_tests(W):
    """Bootstrap intervals and sign tests of 2 s rescaling against the other methods, over the 12 board-runs."""
    pv = W.pivot_table(index=["run", "board"], columns="method", values=["auc_cv", "auc_change"])
    rows = []
    for f in ("auc_cv", "auc_change"):
        r = pv[f]
        for other in ("raw", "majority", "majority_whole_run", "signscale_cal"):
            g = (r["signscale_win2s"] - r[other]).values
            mean, lo, hi = st.bootstrap_mean_ci(g)
            k = int((g > 0).sum())
            rows.append(dict(feature=f, against=other, gain=mean, ci_low=lo, ci_high=hi, higher=k, n=len(g),
                             sign_test_p=st.sign_test(k, len(g))))
    per_run = (pv["auc_change"]["signscale_win2s"] - pv["auc_change"]["majority"]).groupby(level=0).mean()
    return pd.DataFrame(rows), per_run


def best_window_counts(W):
    """In how many board-runs each window length gave the highest AUC."""
    wins = ["signscale_win%gs" % w for w in WINDOWS_S]
    out = {}
    for f in ("auc_cv", "auc_change"):
        pv = W[W.method.isin(wins)].pivot_table(index=["run", "board"], columns="method", values=f)[wins]
        out[f] = pv.values.argmax(axis=1)
    return pd.DataFrame({f: pd.Series(v).map(lambda i: wins[i]).value_counts() for f, v in out.items()}).fillna(0).astype(int)


# ---------------------------------------------------------------- Section 8
def reference_ap(cache):
    """Ripple fit and 1 s CV with and without 2 s rescaling on the single-antenna reference AP."""
    rows = []
    for run, bd, d in cache.all("e4_refap"):
        A, s = d.A.astype(float), d.s.astype(int)
        t = d.t
        X = sign_rescale(A, t, s, t < rp.CAL_S, 2.0)
        rows.append(dict(run=run, board=bd, mode=d.mode, n=len(s), r2_median=float(np.median(d.r2)),
                         switch=rp.switch_rate(s), p=float((s == 1).mean()),
                         cv_raw=detect.cv_1s(t, A), cv_rescaled=detect.cv_1s(t, X)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Fig. 1(b)
def principle_curves(data_dir, period, seconds=60.0):
    """Mean amplitude of the "+" and "-" frames of B1 in the first 60 s of empty-room run 1."""
    from .frames import extract
    d = extract(os.path.join(runs(data_dir, "e2_empty")[0], "B1.csv"), period)
    m = d.t < seconds
    A = d.A.astype(float)
    return pd.DataFrame(dict(subcarrier=np.arange(A.shape[1]), plus=A[m & (d.s == 1)].mean(0),
                             minus=A[m & (d.s == -1)].mean(0))), int((m & (d.s == 1)).sum()), int((m & (d.s == -1)).sum())
