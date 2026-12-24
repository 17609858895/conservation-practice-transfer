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
from figkit import (BLUE, GOLD, INK, MUTED, PGREEN, PINK, ROLE, ROSE, TEAL, VIOLET, clean_axis, draw_panel, outside_legend,  # noqa: E402
                    publication_figure, save, setup, zero_line)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

setup()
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
        ax.plot([x0, x1], [y0, y1], color="#D9DCE0", lw=0.9 + 0.34 * e.n_study, solid_capstyle="round", zorder=1)
        if e.n_study >= 11:
            ax.text(x0 + 0.5 * (x1 - x0), y0 + 0.5 * (y1 - y0), f"{int(e.n_study)}", ha="center", va="center", fontsize=13, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
    for _, n in NODES.iterrows():
        x, y = P[n.CCGroup]
        ax.scatter(x, y, s=130 + 11 * n.n_study, color=COL[n.CCGroup], edgecolors=INK, lw=0.9, zorder=3)
        r = 1.0 + 0.15 + 0.0011 * (130 + 11 * n.n_study) ** 0.5 * 5
        ha = "center" if abs(x) < 0.3 else ("left" if x > 0 else "right")
        ax.text(x * r, y * r + (0.03 if y > 0.9 else 0), NAME[n.CCGroup], ha=ha, va="bottom" if y > 0.9 else "center", fontsize=13, linespacing=1.1)
    ax.set_xlim(-1.75, 1.95)
    ax.set_ylim(-1.2, 1.6)
    ax.axis("off")


def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    lim = (-0.55, 1.62)
    ax.plot(lim, lim, color=INK, lw=1.0, ls=(0, (4, 3)))
    zero_line(ax)
    zero_line(ax, False)
    for est, lab in (("dml", "Double machine learning"), ("subgroup", "Subgroup analysis")):
        ax.vlines(C.within, (C[est] - 1.96 * C[f"{est}_se"]).clip(*lim), (C[est] + 1.96 * C[f"{est}_se"]).clip(*lim), color=ROLE[est], lw=1.0, zorder=2, alpha=0.8)
        ax.scatter(C.within, C[est].clip(*lim), s=70, color=ROLE[est], edgecolors=INK, lw=0.7, zorder=3, label=lab)
    ax.set_xlim(-0.12, 0.28)
    ax.set_ylim(*lim)
    clean_axis(ax, xlabel="Same control (lnRR difference)", ylabel="Between studies (lnRR difference)")
    ax.set_xticks([-0.1, 0, 0.1, 0.2])
    ax.set_yticks([-0.5, 0, 0.5, 1.0])
    outside_legend(ax, above=True, pad_pt=6, ncol=1, labelspacing=0.25, handletextpad=0.2)


def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    d = C[C.lever == "Legume vs grass"].reset_index(drop=True)
    y = np.arange(len(d))
    lim = (-0.42, 1.55)
    zero_line(ax, False)
    for est, dy, lab in (("within", -0.24, "Same control"), ("subgroup", 0.0, "Subgroup"), ("dml", 0.24, "Double ML")):
        lo, hi = (d.within_lo, d.within_hi) if est == "within" else (d[est] - 1.96 * d[f"{est}_se"], d[est] + 1.96 * d[f"{est}_se"])
        ax.hlines(y + dy, lo.clip(*lim), hi.clip(*lim), color=INK, lw=1.2, zorder=2)
        ax.scatter(d[est].clip(*lim), y + dy, s=58, color=ROLE[est], edgecolors=INK, lw=0.6, zorder=3, label=lab)
    ax.set_xlim(*lim)
    ax.set_ylim(len(d) - 0.45, -0.55)
    clean_axis(ax, xlabel="Legume minus grass (lnRR)", y=False)
    ax.set_xticks([0, 0.5, 1.0, 1.5])
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[i] for i in d.indicator])
    ax.legend(loc="lower right", handletextpad=0.0, labelspacing=0.3, borderaxespad=0.1)


def draw_d(fig, ss):
    g = ss.subgridspec(1, 3, wspace=0.12)
    bins = np.linspace(0, 1, 13)
    for k, ind in enumerate(("Yield", "SOC", "MinN")):
        ax = fig.add_subplot(g[k])
        d = E_[E_.indicator == ind]
        for t, sgn, c in ((1, 1, TEAL), (0, -1, PGREEN)):
            h, _ = np.histogram(d.e[d["T"] == t], bins)
            ax.bar((bins[1:] + bins[:-1]) / 2, sgn * 100 * h / h.sum(), width=bins[1] * 0.9, color=c, edgecolor=INK, lw=0.6)
        ax.axhline(0, color=INK, lw=1.0)
        ax.set_ylim(-92, 92)
        ax.set_xlim(0, 1)
        clean_axis(ax, xlabel="Probability of a legume" if k == 1 else None, ylabel="Records (%)" if k == 0 else None)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_yticks([-80, -40, 0, 40, 80])
        ax.set_yticklabels(["80", "40", "0", "40", "80"])
        ax.tick_params(labelleft=k == 0)
        ax.set_title(LABEL[ind], fontsize=13, pad=5)
        if k == 0:
            ax.text(0.03, 0.97, "Legume grown", transform=ax.transAxes, ha="left", va="top", fontsize=13)
            ax.text(0.03, 0.03, "Grass grown", transform=ax.transAxes, ha="left", va="bottom", fontsize=13)


def draw_e(fig, ss):
    ax = fig.add_subplot(ss)
    ax.axhline(50, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=1)
    th = sorted(B.threshold.unique())
    x = np.arange(len(th))
    for m, dx, c, lab in (("contrast", -0.2, ROSE, "Gradient boosting"), ("group", 0.0, BLUE, "Cover-crop group"),
                          ("legume", 0.2, TEAL, "Higher legume share")):
        d = B[B.method == m].set_index("threshold").loc[th]
        ax.vlines(x + dx, 100 * d.lo, 100 * d.hi, color=INK, lw=1.2, zorder=2)
        ax.scatter(x + dx, 100 * d.acc, s=74, color=c, edgecolors=INK, lw=0.7, zorder=3, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(["All"] + [f"> {t:g}" for t in th[1:]])
    ax.set_ylim(38, 82)
    ax.set_xlim(-0.5, len(th) - 0.5)
    clean_axis(ax, xlabel="Observed difference between two treatments (lnRR)", ylabel="Pairs ordered correctly (%)", x=False)
    ax.set_yticks([40, 50, 60, 70, 80])
    ax.legend(loc="upper left", handletextpad=0.1, labelspacing=0.3, borderaxespad=0.1)


def combined():
    fig = publication_figure((17.5, 14.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.18, 1], left=0.03, right=0.985, top=0.985, bottom=0.02, hspace=0.10)
    t, b = gs[0].subgridspec(1, 3, width_ratios=[1.12, 0.92, 1.05], wspace=0.12), gs[1].subgridspec(1, 2, width_ratios=[1.12, 1], wspace=0.10)
    for cell, k, f in ((t[0], "a", draw_a), (t[1], "b", draw_b), (t[2], "c", draw_c), (b[0], "d", draw_d), (b[1], "e", draw_e)):
        draw_panel(fig, cell, k, f)
    return save(fig, FOLDER, STEM)


if __name__ == "__main__":
    print({k: v for k, v in combined().items() if k != "alignment"})
