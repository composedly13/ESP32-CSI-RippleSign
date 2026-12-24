"""Draw Figures 1 to 5 of the paper from the CSV files that reproduce.py and public_tplink.py write.

    python scripts/figures.py --results results --out figures
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

BDS = ["B1", "B2", "B3", "B4"]
WIDTH = 6.5
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.9, "xtick.major.width": 0.9, "ytick.major.width": 0.9,
                     "xtick.major.size": 3, "ytick.major.size": 3, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.05})


def label(ax, text):
    ax.text(-0.13, 1.04, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=9, fontweight="bold")


def fig1(R, out):
    """Ripple and its sign: equation (1) and the measured mean amplitude of each sign."""
    pc = pd.read_csv(os.path.join(R, "fig1b_b1_r01_first60s.csv"))
    k = np.arange(1, len(pc) + 1)
    kk = np.linspace(1, 52, 511)
    ph = 2 * np.pi * kk * 312.5e3 * 200e-9
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.45), gridspec_kw=dict(wspace=0.28))
    a.plot(kk, np.abs(1 + 0.4 * np.exp(-1j * ph)), color="#3C5488", lw=1.5, label="s = +1")
    a.plot(kk, np.abs(1 - 0.4 * np.exp(-1j * ph)), color="#E64B35", lw=1.5, ls="--", label="s = −1")
    a.annotate("", xy=(16, 1.47), xytext=(32, 1.47), arrowprops=dict(arrowstyle="<->", lw=0.8))
    a.text(24, 1.5, "P = 16", ha="center", va="bottom")
    a.set_ylim(0.4, 1.7)
    a.set_yticks([0.5, 1.0, 1.5])
    a.set_ylabel("|H(k)|, model")
    b.plot(k, pc.plus, color="#3C5488", lw=1.5, marker="o", ms=2.5, label="“+” frames")
    b.plot(k, pc.minus, color="#E64B35", lw=1.5, ls="--", marker="o", ms=2.5, label="“−” frames")
    b.set_ylabel("Mean normalized amplitude")
    b.set_ylim(0, 1.05)
    for ax, lab in ((a, "(a)"), (b, "(b)")):
        ax.set_xlabel("Subcarrier, low to high frequency")
        ax.set_xlim(0, 53)
        ax.set_xticks([1, 13, 26, 39, 52])
        label(ax, lab)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, handlelength=1.8, borderaxespad=0)
    fig.savefig(os.path.join(out, "fig1.png"))
    plt.close(fig)


def fig2(R, out):
    """Share of "+" frames by frame format and board, empty room."""
    m4 = pd.read_csv(os.path.join(R, "fig2_format_shares.csv"))
    colors = {"HT40-m0": "#3C5488", "HT40-m2": "#6F80B5", "HT40-m4": "#A9B6DA", "nonHT-6M": "#E64B35"}
    names = ["HT40, MCS 0", "HT40, MCS 2", "HT40, MCS 4", "Legacy, 6 Mb/s"]
    bw = 0.2
    fig, c = plt.subplots(figsize=(WIDTH, 2.3))
    for i, f in enumerate(colors):
        t = m4[m4.label == f].set_index("board").loc[BDS]
        c.bar(np.arange(4) + (i - 1.5) * bw, t.p, width=bw, color=colors[f], edgecolor="black", lw=0.5, zorder=3,
              yerr=[t.p - t["min"], t["max"] - t.p], error_kw=dict(lw=0.7, capsize=1.5, capthick=0.7))
    c.axhline(0.5, color="black", lw=0.8, ls="--", zorder=1)
    c.set_xticks(range(4))
    c.set_xticklabels(BDS)
    c.set_xlabel("Board")
    c.set_xlim(-0.5, 5.1)
    c.set_ylim(0, 1.0)
    c.set_yticks([0, 0.5, 1.0])
    c.set_ylabel("Share of “+” frames")
    c.legend([Patch(facecolor=colors[f], edgecolor="black", lw=0.5) for f in colors], names, loc="center right")
    fig.savefig(os.path.join(out, "fig2.png"))
    plt.close(fig)


def fig3(R, out):
    """Ripple period and sign switching with four APs."""
    S = pd.read_csv(os.path.join(R, "sign_independence.csv"))
    E = S[S.exp == "e2_empty"].groupby("board")[["switch07", "indep07"]].mean()
    per = pd.read_csv(os.path.join(R, "recordings.csv")).groupby("board").period.first()
    rows = [("ipTIME", b, per[b], E.loc[b, "switch07"], E.loc[b, "indep07"]) for b in BDS]
    pub = pd.read_csv(os.path.join(R, "public_dlink_keenetic.csv"))
    rows += [(r.ap, r.receiver, r.period, r.switch_hi, r.indep_hi) for _, r in pub.iterrows()]
    tp = pd.read_csv(os.path.join(R, "public_tplink.csv"))
    rows += [("TP-Link", r.group, r.period, r.switch_all, r.indep_all) for _, r in tp.iterrows()]
    S = pd.DataFrame(rows, columns=["ap", "rx", "period", "switch", "indep"])
    colors = {"ipTIME": "#E64B35", "D-Link": "#4DBBD5", "Keenetic": "#00A087", "TP-Link": "#3C5488"}
    xs, groups, pos = [], [], 0
    for g in colors:
        n = int((S.ap == g).sum())
        xs += list(range(pos, pos + n))
        groups.append((g, pos, pos + n - 1))
        pos += n + 1
    xs = np.array(xs)
    cols = [colors[a] for a in S.ap]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.35), gridspec_kw=dict(wspace=0.32))
    a.axhline(16, color="black", lw=0.8, ls="--", zorder=1)
    a.scatter(xs, S.period, s=26, c=cols, edgecolor="black", lw=0.5, zorder=3)
    a.set_ylim(12.5, 19)
    a.set_yticks([13, 16, 19])
    a.set_ylabel("Ripple period (subcarriers)")
    a.legend([Line2D([], [], ls="--", color="black", lw=0.8)], ["Predicted (16)"], loc="upper right")
    b.bar(xs, S["switch"], width=0.7, color=cols, edgecolor="black", lw=0.5, zorder=3)
    b.scatter(xs, S.indep, marker="_", s=65, color="black", lw=1.3, zorder=4)
    b.set_ylim(0, 0.62)
    b.set_yticks([0, 0.2, 0.4, 0.6])
    b.set_ylabel("Sign switching rate")
    b.legend([Patch(facecolor="#BBBBBB", edgecolor="black", lw=0.5),
              Line2D([], [], marker="_", ls="", color="black", ms=7, mew=1.3)], ["Measured", "Random sign"], loc="upper right")
    for ax, lab in ((a, "(a)"), (b, "(b)")):
        for _, lo, _ in groups[1:]:
            ax.axvline(lo - 1, color="#D0D0D0", lw=0.6, zorder=0)
        ax.set_xticks(xs, minor=True)
        ax.tick_params(axis="x", which="minor", length=2, width=0.7)
        ax.set_xticks([(lo + hi) / 2 for _, lo, hi in groups])
        ax.set_xticklabels([g for g, _, _ in groups])
        ax.tick_params(axis="x", which="major", length=0, pad=4)
        for t, (g, _, _) in zip(ax.get_xticklabels(), groups):
            t.set_color(colors[g])
            t.set_fontweight("bold")
        ax.set_xlim(xs.min() - 0.7, xs.max() + 0.7)
        label(ax, lab)
    fig.savefig(os.path.join(out, "fig3.png"))
    plt.close(fig)


def fig4(R, out):
    """Detection by method over the 12 walking board-runs."""
    W = pd.read_csv(os.path.join(R, "walk_detection.csv"))
    order = ["raw", "majority", "boxcar16", "ripple_subtract", "signscale_cal", "signscale_win2s"]
    colors = ["#8C8C8C", "#F39B7F", "#B09C85", "#91D1C2", "#8491B4", "#3C5488"]
    names = ["Raw", "Majority sign", "Moving avg.", "Ripple subtr.", "Rescaling, fixed", "Rescaling, 2 s"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), gridspec_kw=dict(wspace=0.28))
    rng = np.random.default_rng(0)
    for ax, feat, yl, lab in ((axes[0], "auc_cv", "AUC, CV (1 s)", "(a)"),
                              (axes[1], "auc_change", "AUC, frame-to-frame change", "(b)")):
        for k, m in enumerate(order):
            v = W.loc[W.method == m, feat].values
            ax.bar(k, v.mean(), width=0.65, color=colors[k], edgecolor="black", lw=0.5, zorder=2,
                   yerr=v.std(ddof=1) / np.sqrt(len(v)), error_kw=dict(lw=0.8, capsize=2, capthick=0.8, zorder=4))
            ax.scatter(k + rng.uniform(-0.17, 0.17, len(v)), v, s=7, color="black", alpha=0.55, lw=0, zorder=3)
        ax.axhline(0.5, color="black", lw=0.8, ls="--", zorder=1)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_ylabel(yl)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(names, rotation=35, ha="right", rotation_mode="anchor")
        ax.get_xticklabels()[-1].set_fontweight("bold")
        label(ax, lab)
    fig.savefig(os.path.join(out, "fig4.png"))
    plt.close(fig)


def fig5(R, out):
    """One walking board-run (B1, run 1) over time."""
    style = {"raw": dict(color="#8C8C8C", lw=1.0, ls=":", label="Raw"),
             "majority": dict(color="#E0704F", lw=1.1, label="Majority sign"),
             "signscale_win2s": dict(color="#3C5488", lw=1.5, label="Rescaling, 2 s")}
    cur = {m: pd.read_csv(os.path.join(R, "fig5_b1_r01_%s.csv" % m)) for m in style}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.45), gridspec_kw=dict(wspace=0.25))
    fig.subplots_adjust(bottom=0.3)
    for ax, col, yl, lab in ((axes[0], "cv", "CV (1 s)", "(a)"), (axes[1], "change", "Frame-to-frame change", "(b)")):
        ax.axvspan(0, 122, color="#E9EEF6", zorder=0, lw=0)
        ax.axvline(0, color="black", lw=0.8, zorder=1)
        for m, st in style.items():
            ax.plot(cur[m].second + 0.5, cur[m][col], zorder=3 if m == "signscale_win2s" else 2, **st)
        ax.set_ylabel(yl)
        ax.set_ylim(0, 0.62)
        ax.set_yticks([0, 0.2, 0.4, 0.6])
        ax.set_xlim(-112, 122)
        ax.set_xticks([-100, -50, 0, 50, 100])
        ax.set_xlabel("Time from walk start (s)")
        ax.text(61, 0.585, "Walking", ha="center", va="top", color="#3C5488")
        ax.text(-55, 0.585, "Standing", ha="center", va="top", color="#555555")
        label(ax, lab)
    fig.legend([Line2D([], [], **{k: v for k, v in st.items() if k != "label"}) for st in style.values()],
               [st["label"] for st in style.values()], loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.8, columnspacing=1.2, handletextpad=0.4)
    fig.savefig(os.path.join(out, "fig5.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in (fig1, fig2, fig3, fig4, fig5):
        f(a.results, a.out)
        print("wrote", os.path.join(a.out, f.__name__ + ".png"))


if __name__ == "__main__":
    main()
