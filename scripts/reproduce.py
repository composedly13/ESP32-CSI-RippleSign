"""Recompute every number of the paper that comes from the ESP32-CSI-RippleSign recordings.

    python scripts/reproduce.py --data path/to/ESP32-CSI-RippleSign/data --out results

Writes one CSV per analysis to --out and numbers.md, which lists each number quoted in the paper next to the
section, table or figure that quotes it. Takes a few minutes and about 3 GB of memory.
The public data sets of Section 6.3 are handled by scripts/public_*.py.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ripplesign import paper  # noqa: E402
from ripplesign.frames import BOARDS, Cache, board_periods  # noqa: E402

ORDER = ["raw", "majority", "boxcar16", "ripple_subtract", "signscale_cal", "signscale_win2s"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="the dataset's data/ folder (e2_empty, e3_walk, e4_refap)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    L = []  # lines of numbers.md

    def say(line=""):
        print(line, flush=True)
        L.append(line)

    def save(df, name, index=False):
        df.to_csv(os.path.join(a.out, name), index=index, float_format="%.6g")

    print("ripple period per board (empty-room run 1) ...", flush=True)
    periods = board_periods(a.data)
    cache = Cache(a.data, periods)
    say("# Numbers of the paper, recomputed from the recordings")
    say()
    say("## Section 4: period and share of \"+\"")
    say("- best period B1..B4: " + ", ".join("%s %g" % (b, periods[b]) for b in BOARDS))

    R = paper.recordings(cache)
    save(R, "recordings.csv")
    E = R[R.exp == "e2_empty"]
    for b in BOARDS:
        e = E[E.board == b].p_plus
        say("- p(+) empty room %s: %.2f to %.2f" % (b, e.min(), e.max()))
    ind = (2 * E.p_plus * (1 - E.p_plus)).groupby(E.board).mean()
    say("- 2p(1-p) per board (mean over runs): " + ", ".join("%s %.2f" % (b, ind[b]) for b in BOARDS))
    say()
    say("## Table 1: frames used")
    for exp, g in R.groupby("exp", sort=False):
        per_board = g.groupby("board").frames.sum()
        say("- %s: %d runs, per board %s to %s, total %s" % (exp, g.run.nunique(), f"{per_board.min():,}",
                                                           f"{per_board.max():,}", f"{g.frames.sum():,}"))

    print("Section 6 ...", flush=True)
    S = paper.sign_independence(cache)
    save(S, "sign_independence.csv")
    E, Wk = S[S.exp == "e2_empty"], S[S.exp == "e3_walk"]
    say()
    say("## Section 6.1: copies, neighbours, receivers")
    say("- retry bit set, empty room: %.1f%% of frames; STBC frames: empty %d, walking %d"
        % (100 * (E.retry * E.n).sum() / E.n.sum(), E.stbc.sum(), Wk.stbc.sum()))
    exp_cp = (E.pairs * 2 * E.p_copies * (1 - E.p_copies)).sum() / E.pairs.sum()
    say("- copy pairs %s, sign changed %.1f%%, expected for independent draws %.1f%%"
        % (f"{E.pairs.sum():,}", 100 * E.pair_changed.sum() / E.pairs.sum(), 100 * exp_cp))
    pb = E.groupby("board").apply(lambda g: pd.Series(dict(
        changed=g.pair_changed.sum() / g.pairs.sum(),
        expected=(g.pairs * 2 * g.p_copies * (1 - g.p_copies)).sum() / g.pairs.sum())))
    say("- per board changed %.3f to %.3f, expected %.3f to %.3f"
        % (pb.changed.min(), pb.changed.max(), pb.expected.min(), pb.expected.max()))
    say("- lag-1 autocorrelation, empty room: median %.3f (%.3f to %.3f)" % (E.acf1.median(), E.acf1.min(), E.acf1.max()))
    say("- mean run length + %.2f (independent %.2f), - %.2f (independent %.2f)"
        % (E.run_plus.mean(), E.run_plus_geo.mean(), E.run_minus.mean(), E.run_minus_geo.mean()))
    X = paper.crossboard_phi(cache)
    save(X, "crossboard_phi.csv")
    say("- frames within 1 ms on two boards: max |phi| %.3f over %d board pairs x runs" % (X.phi.abs().max(), len(X)))

    say()
    say("## Section 6.2: format and board (Fig. 2)")
    F = paper.format_shares(cache)
    save(F, "format_shares.csv")
    fe = F[F.exp == "e2_empty"].assign(p=lambda d: d.nplus / d.n)
    pool = fe.groupby(["board", "label"]).agg(n=("n", "sum"), nplus=("nplus", "sum")).reset_index()
    pool["p"] = pool.nplus / pool.n
    rng = fe.groupby(["board", "label"]).p.agg(["min", "max"]).reset_index()
    pool = pool.merge(rng, on=["board", "label"])
    main4 = pool[pool.label.isin(["nonHT-6M", "HT40-m0", "HT40-m2", "HT40-m4"])]
    save(main4, "fig2_format_shares.csv")
    leg = main4[main4.label == "nonHT-6M"]
    say("- legacy 6 Mb/s p(+): %.2f to %.2f" % (leg.p.min(), leg.p.max()))
    b2 = main4[(main4.board == "B2") & (main4.label != "nonHT-6M")]
    b3 = main4[(main4.board == "B3") & (main4.label != "nonHT-6M")]
    say("- B2 HT40 m0/m2/m4 share of one sign: %.2f to %.2f; B3 p(+) %.2f to %.2f"
        % ((1 - b2.p).min(), (1 - b2.p).max(), b3.p.min(), b3.p.max()))
    say("- largest change between runs: %.3f; frames per bar %s to %s"
        % ((main4["max"] - main4["min"]).max(), f"{main4.n.min():,}", f"{main4.n.max():,}"))
    G = paper.majority_strength(F)
    save(G, "majority_strength.csv")
    g = G[G.enough_frames]
    b2g = G[(G.exp == "e2_empty") & (G.board == "B2") & G.label.isin(["HT40-m0", "HT40-m2"])]
    say("- B2 empty, HT40 m0 and m2: majority sign weaker by %s dB"
        % " and ".join("%.1f" % -v for v in b2g.majority_rssi_advantage_db))
    say("- groups with >= 1000 frames of each sign: %d; majority weaker in %d"
        % (len(g), int((g.majority_rssi_advantage_db < 0).sum())))

    say()
    say("## Section 6.4: R2 >= 0.7")
    say("- empty: kept %.1f%% of frames, switch %.1f%% (independent %.1f%%), copies changed %.1f%%"
        % (100 * (E.kept07 * E.n).sum() / E.n.sum(), 100 * E.switch07.mean(), 100 * E.indep07.mean(),
           100 * E.pair_changed07.sum() / E.pairs07.sum()))
    say("- change against all frames: switch %+.2f pp, independent %+.2f pp, copies %+.2f pp"
        % (100 * (E.switch07.mean() - E.switch.mean()), 100 * (E.indep07.mean() - E.indep.mean()),
           100 * (E.pair_changed07.sum() / E.pairs07.sum() - E.pair_changed.sum() / E.pairs.sum())))
    say("- all frames, empty: switch %.1f%%, independent %.1f%%" % (100 * E.switch.mean(), 100 * E.indep.mean()))
    say("- median R2 empty %.2f, walking %.2f" % (E.r2_median.median(), Wk.r2_median.median()))
    say("- walking: kept %.0f%% of frames, switch %.1f%% (independent %.1f%%)"
        % (100 * (Wk.kept07 * Wk.n).sum() / Wk.n.sum(), 100 * Wk.switch07.mean(), 100 * Wk.indep07.mean()))
    say("- Table 2, this work (R2 >= 0.7, empty, per board): switch %.1f to %.1f%%, random %.1f to %.1f%%"
        % tuple(100 * v for v in (E.groupby("board").switch07.mean().min(), E.groupby("board").switch07.mean().max(),
                                  E.groupby("board").indep07.mean().min(), E.groupby("board").indep07.mean().max())))

    print("Section 7 ...", flush=True)
    W, curves, SC = paper.walk_detection(cache)
    save(W, "walk_detection.csv")
    save(SC, "switch_change.csv")
    for name in ("raw", "majority", "signscale_win2s"):
        save(curves[name], "fig5_b1_r01_%s.csv" % name)
    T = W.groupby("method")[["coverage", "auc_cv", "auc_change"]].mean()
    T["coverage"] *= 100
    save(T.loc[ORDER + ["majority_whole_run"] + ["signscale_win%gs" % w for w in paper.WINDOWS_S if w != 2]],
         "table3_table5.csv", index=True)
    say()
    say("## Table 3 (mean over 12 board-runs)")
    say("| method | coverage % | CV | frame-to-frame |")
    say("|---|---|---|---|")
    for m in ORDER + ["majority_whole_run"]:
        say("| %s | %.1f | %.3f | %.3f |" % (m, T.loc[m, "coverage"], T.loc[m, "auc_cv"], T.loc[m, "auc_change"]))
    say()
    say("## Table 5 (windows)")
    say("| | fixed | " + " | ".join("%g s" % w for w in paper.WINDOWS_S) + " |")
    say("|---|---|" + "---|" * len(paper.WINDOWS_S))
    for f, lab in (("auc_cv", "CV"), ("auc_change", "frame-to-frame")):
        say("| %s | %.3f | " % (lab, T.loc["signscale_cal", f])
            + " | ".join("%.3f" % T.loc["signscale_win%gs" % w, f] for w in paper.WINDOWS_S) + " |")
    say()
    say("## Table 4 (per board-run)")
    pv = W.pivot_table(index=["run", "board"], columns="method", values=["auc_cv", "auc_change"])
    t4 = pd.DataFrame({("CV", m): pv["auc_cv"][m] for m in ("raw", "majority", "signscale_win2s")})
    for m in ("raw", "majority", "signscale_win2s"):
        t4[("change", m)] = pv["auc_change"][m]
    minority = W[W.method == "raw"].set_index(["run", "board"]).first10s_sign_is_minority
    t4[("", "first 10 s sign is minority")] = minority
    save(t4, "table4.csv", index=True)
    say("| run | board | CV raw | CV majority | CV rescaling | change raw | change majority | change rescaling | minority |")
    say("|---|---|---|---|---|---|---|---|---|")
    for (run, bd), r in t4.iterrows():
        say("| %s | %s | " % (run, bd) + " | ".join("%.3f" % v for v in r.values[:6]) + " | %s |" % ("yes" if r.values[6] else ""))
    say()
    say("## Section 7.2")
    say("- board-runs whose first-10 s sign was the overall minority: %d of 12" % int(minority.sum()))
    sc = SC[["switch_stand", "same_stand", "switch_walk", "same_walk"]].median()
    say("- raw frame-to-frame change, medians over board-runs: at a switch %.2f (walking), same sign %.2f (walking)"
        % (sc.switch_walk, sc.same_walk))
    c_raw, c_res = curves["raw"], curves["signscale_win2s"]
    say("- B1 run 1 median CV standing/walking: raw %.2f / %.2f, rescaled %.2f / %.2f"
        % (c_raw.cv[c_raw.second < 0].median(), c_raw.cv[c_raw.second >= 0].median(),
           c_res.cv[c_res.second < 0].median(), c_res.cv[c_res.second >= 0].median()))
    D, per_run = paper.detection_tests(W)
    save(D, "detection_tests.csv")
    for _, r in D.iterrows():
        say("- %s, 2 s rescaling - %s: %+.3f [%.3f, %.3f], higher in %d/%d, sign test p = %.4f"
            % (r.feature, r.against, r.gain, r.ci_low, r.ci_high, r.higher, r.n, r.sign_test_p))
    say("- per-run mean gain over the majority sign (frame-to-frame): " + ", ".join("%s %.2f" % kv for kv in per_run.items()))
    bw = paper.best_window_counts(W)
    save(bw, "best_window_counts.csv", index=True)
    say("- best window, board-runs: CV %s; change %s" % (bw.auc_cv.to_dict(), bw.auc_change.to_dict()))
    wins = T.loc[["signscale_win%gs" % w for w in paper.WINDOWS_S]]
    say("- windows 0.5 to 10 s: CV %.3f to %.3f, change %.3f to %.3f"
        % (wins.auc_cv.min(), wins.auc_cv.max(), wins.auc_change.min(), wins.auc_change.max()))
    w1 = wins.drop("signscale_win0.5s")
    say("- 1 to 10 s, largest distance from the best mean: CV %.3f, change %.3f"
        % (wins.auc_cv.max() - w1.auc_cv.min(), wins.auc_change.max() - w1.auc_change.min()))

    print("Section 8 ...", flush=True)
    RF = paper.reference_ap(cache)
    save(RF, "reference_ap.csv")
    say()
    say("## Section 8: reference AP")
    say("- median R2 per board-run: at most %.2f (router, empty room: at least %.2f)" % (RF.r2_median.max(), E.r2_median.min()))
    say("- 1 s CV mean: raw %.3f, rescaled %.3f" % (RF.cv_raw.mean(), RF.cv_rescaled.mean()))
    for b, g in RF.groupby("board"):
        say("  - %s: %.3f -> %.3f" % (b, g.cv_raw.mean(), g.cv_rescaled.mean()))

    print("Fig. 1(b) ...", flush=True)
    pc, n_plus, n_minus = paper.principle_curves(a.data, periods["B1"])
    save(pc, "fig1b_b1_r01_first60s.csv")
    say()
    say("## Fig. 1(b)")
    say("- B1, empty-room run 1, first 60 s: %s \"+\" and %s \"-\" frames" % (f"{n_plus:,}", f"{n_minus:,}"))

    with open(os.path.join(a.out, "numbers.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
