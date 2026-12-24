"""TP-Link TL-WR840N public data set (Zenodo record 25020011): ripple and sign switching, Table 2 and Fig. 3.

    python scripts/public_tplink.py --zip dataset.zip --out results

Download dataset.zip (346,816,179 bytes) from https://zenodo.org/records/25020011 first. The recordings are split
by the people_present column into the six without and the six with people present; the period is searched once for
each group, on every fourth frame.
"""
import argparse
import collections
import csv
import io as _io
import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ripplesign import public  # noqa: E402

KMASK = np.r_[6:32, 33:59]   # the 52 nonzero subcarriers of a 20 MHz L-LTF, after reordering to frequency order


def read_recording(z, name):
    meta = json.loads(z.read(name[:-4] + ".json"))
    rows = []
    with z.open(name) as fh:
        r = csv.reader(_io.TextIOWrapper(fh, encoding="utf-8", newline=""))
        h = next(r)
        ix = {k: i for i, k in enumerate(h)}
        for x in r:
            if (len(x) < len(h) or x[0] != "CSI_DATA" or int(x[ix["len"]]) != 128
                    or int(x[ix["secondary_channel"]]) != 0):
                continue
            rows.append((int(x[ix["sig_mode"]]), int(x[ix["stbc"]]), int(x[ix["people_present"]]),
                         float(x[ix["host_elapsed_s"]]), x[ix["data"]]))
    V = np.array([json.loads(q[4]) for q in rows], np.float32).reshape(len(rows), 64, 2)
    a = np.hypot(V[:, :, 0], V[:, :, 1])
    a = np.concatenate([a[:, 32:], a[:, :32]], 1)[:, KMASK]
    m = a.max(1, keepdims=True)
    m[m == 0] = 1
    return dict(name=name, ap=meta.get("ap_model"), A=(a / m).astype(np.float64),
                legacy=np.array([q[0] == 0 for q in rows]), stbc=np.array([q[1] != 0 for q in rows]),
                people=np.array([q[2] for q in rows]), t=np.array([q[3] for q in rows]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True, help="dataset.zip of Zenodo record 25020011")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with zipfile.ZipFile(a.zip) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".csv") and not n.endswith("_analysis.csv")
                       and "/T" in n)
        recs = [read_recording(z, n) for n in names]
    print(len(recs), "recordings,", collections.Counter(r["ap"] for r in recs))
    out = []
    for cond, sel in (("no people", lambda d: (d["people"] == 0).all()), ("people", lambda d: (d["people"] > 0).all())):
        G = [d for d in recs if sel(d)]
        P, med_r2 = public.best_period(np.concatenate([d["A"][::4] for d in G]))
        out.append(dict(ap="TP-Link TL-WR840N", group=cond, recordings=len(G), period=P, median_r2=med_r2,
                        **public.analyze(G, P)))
    T = pd.DataFrame(out)
    T.to_csv(os.path.join(a.out, "public_tplink.csv"), index=False, float_format="%.6g")
    for _, r in T.iterrows():
        print("%-9s  frames %7d  period %5.2f  switch %.4f%%  random %.4f%%  STBC %.2f%%  legacy with majority sign %d of %d"
              % (r.group, r.frames, r.period, 100 * r.switch_all, 100 * r.indep_all, 100 * r.stbc_share,
                 r.leg_maj, r.legacy))


if __name__ == "__main__":
    main()
