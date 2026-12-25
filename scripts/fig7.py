"""Fig. 7 | Differences between practices, under the same control and between studies.

a  cover-crop groups compared under the same control     b  25 contrasts, same control against two between-study estimates
c  legume against grass cover crops, 9 indicators        d  estimated probability of a legume cover crop in studies with one type
e  share of pairs with different cover-crop groups ordered correctly in withheld studies
Run: python scripts/fig7.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import FIG, LABEL, RES  # noqa: E402
from figkit import (BLUE, GOLD, INK, PGREEN, PINK, ROLE, ROSE, TEAL, VIOLET, clean_axis, draw_panel, outside_legend,  # noqa: E402
                    print_figure, print_grid, print_setup, save, zero_line)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

print_setup()
STEM, FOLDER = "Fig7_practice_contrasts", FIG / "Fig7_practice_contrasts"
C = pd.read_csv(RES / "h2h_contrasts.csv")
NODES, EDGES = pd.read_csv(RES / "h2h_network_nodes.csv"), pd.read_csv(RES / "h2h_network_edges.csv")
E_ = pd.read_csv(RES / "h2h_propensity.csv")
B = pd.read_csv(RES / "h2h_ranking_by_size.csv")
B = B[B.pairs == "different cover-crop group"]
NAME = {"Legume": "Legume", "Grass": "Grass", "Brassica": "Brassica", "Broadleaf": "Other\nbroadleaf", "LegumeTree": "Legume\ntree",
        "Mix_LegumeGrass": "Legume–grass\nmixture", "Mix_Other": "Other\nmixture"}
COL = {"Legume": TEAL, "Grass": PGREEN, "Brassica": GOLD, "Broadleaf": PINK, "LegumeTree": ROSE, "Mix_LegumeGrass": BLUE, "Mix_Other": VIOLET}


def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    order = ["Legume", "Grass", "Mix_LegumeGrass", "Mix_Other", "Broadleaf", "LegumeTree", "Brassica"]
    th = np.pi / 2 - np.arange(7) * 2 * np.pi / 7
    P = {o: (np.cos(t), np.sin(t)) for o, t in zip(order, th)}
    for _, e in EDGES.iterrows():
        (x0, y0), (x1, y1) = P[e.a], P[e.b]
        ax.plot([x0, x1], [y0, y1], color="#D9DCE0", lw=0.5 + 0.2 * e.n_study, solid_capstyle="round", zorder=1)
        if e.n_study >= 11:
            ax.text(x0 + 0.5 * (x1 - x0), y0 + 0.5 * (y1 - y0), f"{int(e.n_study)}", ha="center", va="center", fontsize=8, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"))
    for _, n in NODES.iterrows():
        x, y = P[n.CCGroup]
        ax.scatter(x, y, s=45 + 3.6 * n.n_study, color=COL[n.CCGroup], edgecolors=INK, lw=0.6, zorder=3, clip_on=False)
        r = (45 + 3.6 * n.n_study) ** 0.5 / 2 + 3                                   # radius of the marker and a gap (pt)
        ha = "center" if abs(x) < 0.3 else ("left" if x > 0 else "right")
        va = "bottom" if y > 0.9 else ("top" if y < -0.5 else "center")
        ax.annotate(NAME[n.CCGroup], (x, y), xytext=(r * x, r * y), textcoords="offset points", ha=ha, va=va, fontsize=8, linespacing=1.05)
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.03, 1.14)
    ax.axis("off")


def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    lim = (-0.95, 1.5)
    ax.plot(lim, lim, color=INK, lw=0.6, ls=(0, (4, 3)), clip_on=True, gid="reference")
    zero_line(ax)
    zero_line(ax, False)
    for est, lab in (("dml", "Double machine learning"), ("subgroup", "Subgroup analysis")):
        ax.vlines(C.within, C[est] - 1.96 * C[f"{est}_se"], C[est] + 1.96 * C[f"{est}_se"], color=ROLE[est], lw=0.7, zorder=2, alpha=0.9)
        ax.scatter(C.within, C[est], s=24, color=ROLE[est], edgecolors=INK, lw=0.45, zorder=3, label=lab)
    ax.set_xlim(-0.1, 0.26)
    ax.set_ylim(*lim)
    clean_axis(ax, xlabel="Same control (lnRR difference)", ylabel="Between studies (lnRR difference)")
    ax.set_xticks([-0.1, 0, 0.1, 0.2])
    ax.set_yticks([-0.5, 0, 0.5, 1.0, 1.5])
    outside_legend(ax, above=True, pad_pt=3, ncol=1, labelspacing=0.2, handletextpad=0.1)


def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    d = C[C.lever == "Legume vs grass"].reset_index(drop=True)
    y = np.arange(len(d))
    zero_line(ax, False)
    for est, dy, lab in (("within", -0.25, "Same control"), ("subgroup", 0.0, "Subgroup analysis"), ("dml", 0.25, "Double machine learning")):
        lo, hi = (d.within_lo, d.within_hi) if est == "within" else (d[est] - 1.96 * d[f"{est}_se"], d[est] + 1.96 * d[f"{est}_se"])
        ax.hlines(y + dy, lo, hi, color=INK, lw=0.7, zorder=2)
        ax.scatter(d[est], y + dy, s=21, color=ROLE[est], edgecolors=INK, lw=0.45, zorder=3, label=lab)
    ax.set_xlim(-0.56, 1.46)
    ax.set_ylim(len(d) - 0.45, -0.55)
    clean_axis(ax, xlabel="Legume minus grass (lnRR)", y=False)
    ax.set_xticks([-0.5, 0, 0.5, 1.0])
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[i] for i in d.indicator])
    ax.legend(loc="lower right", handletextpad=0.1, labelspacing=0.25, borderaxespad=0.1)


def draw_d(fig, ss):
    g = ss.subgridspec(1, 3, wspace=0.17)
    bins = np.linspace(0, 1, 13)
    for k, ind in enumerate(("Yield", "SOC", "MinN")):
        ax = fig.add_subplot(g[k])
        d = E_[E_.indicator == ind]
        for t, sgn, c in ((1, 1, TEAL), (0, -1, PGREEN)):
            h, _ = np.histogram(d.e[d["T"] == t], bins)
            ax.bar((bins[1:] + bins[:-1]) / 2, sgn * 100 * h / h.sum(), width=bins[1] * 0.9, color=c, edgecolor=INK, lw=0.4)
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_ylim(-100, 100)
        ax.set_xlim(0, 1)
        clean_axis(ax, xlabel="Probability of a legume" if k == 1 else None, ylabel="Records (%)" if k == 0 else None)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_yticks([-80, -40, 0, 40, 80])
        ax.set_yticklabels(["80", "40", "0", "40", "80"])
        ax.tick_params(labelleft=k == 0)
        ax.set_title(LABEL[ind], fontsize=8, pad=3)
        if k == 0:
            ax.text(0.04, 0.99, "Legume\ngrown", transform=ax.transAxes, ha="left", va="top", fontsize=8, linespacing=1.05)
            ax.text(0.04, 0.02, "Grass\ngrown", transform=ax.transAxes, ha="left", va="bottom", fontsize=8, linespacing=1.05)


def draw_e(fig, ss):
    ax = fig.add_subplot(ss)
    ax.axhline(50, color=INK, lw=0.6, ls=(0, (4, 3)), zorder=1)
    th = sorted(B.threshold.unique())
    x = np.arange(len(th))
    for m, dx, c, lab in (("contrast", -0.22, VIOLET, "Gradient boosting"), ("group", 0.0, BLUE, "Cover-crop group"),
                          ("legume", 0.22, TEAL, "Higher legume share")):
        d = B[B.method == m].set_index("threshold").loc[th]
        ax.vlines(x + dx, 100 * d.lo, 100 * d.hi, color=INK, lw=0.7, zorder=2)
        ax.scatter(x + dx, 100 * d.acc, s=22, color=c, edgecolors=INK, lw=0.45, zorder=3, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(["All"] + [f">{t:g}" for t in th[1:]])
    ax.set_ylim(42, 92)
    ax.set_xlim(-0.5, len(th) - 0.5)
    clean_axis(ax, xlabel="Observed difference (lnRR)", ylabel="Ordered correctly (%)", x=False)
    ax.set_yticks([50, 60, 70, 80, 90])
    ax.legend(loc="upper left", handletextpad=0.1, labelspacing=0.2, borderaxespad=0.1)


def combined():
    fig = print_figure(170)
    gs = print_grid(fig, [166, 154, 140], hspace_pt=9)
    t, b = gs[0].subgridspec(1, 2, width_ratios=[1.12, 1], wspace=0.09), gs[2].subgridspec(1, 2, width_ratios=[1.12, 1], wspace=0.09)
    for cell, k, f in ((t[0], "a", draw_a), (t[1], "b", draw_b), (gs[1], "c", draw_c), (b[0], "d", draw_d), (b[1], "e", draw_e)):
        draw_panel(fig, cell, k, f)
    return save(fig, FOLDER, STEM)


if __name__ == "__main__":
    print({k: v for k, v in combined().items() if k != "alignment"})
