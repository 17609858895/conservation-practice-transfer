"""Fig. 3 | What covariates and neighbouring studies add when the study is unseen.

a  R2 in unseen studies for five predictors, 15 indicators      b  against the share of variance between studies
c  random forest, share of training studies                     d  correlation of study effects with distance
e  records with a training study within 200 km, mean response against mean plus nearby studies
Run: python scripts/fig3.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import FIG, INDICATORS, LABEL, RES, SEED  # noqa: E402
from figkit import (BLUE, GOLD, INK, MAUVE, MUTED, PGREEN, ROSE, TEAL, VIOLET, clean_axis, draw_panel, outside_legend,  # noqa: E402
                    print_figure, print_grid, print_setup, save, strip, zero_line)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

print_setup()
STEM, FOLDER = "Fig3_unseen_studies", FIG / "Fig3_unseen_studies"
M = pd.read_csv(RES / "ladder_metrics.csv")
P = M[(M.panel == "every") & (M.tier == "prior")].pivot(index="indicator", columns="tag", values="R2").reindex(INDICATORS)
V = pd.read_csv(RES / "variance_components.csv").set_index("indicator").reindex(INDICATORS)
C = pd.read_csv(RES / "check_curve.csv").groupby(["indicator", "share"]).agg(R2=("R2", "mean"), studies=("studies", "first")).reset_index()
D = pd.read_csv(RES / "check_distance.csv")
N = pd.read_csv(RES / "nearby_metrics.csv").set_index("indicator").reindex(INDICATORS)
TAGS = [("mean", "Mean response", MAUVE), ("regression", "Meta-regression", GOLD), ("forest_reported", "Forest, reported data", PGREEN),
        ("forest", "Forest, all data", BLUE), ("lightgbm", "LightGBM, all data", TEAL)]
SHOW = {"Yield": BLUE, "SOC": ROSE, "Erosion": GOLD, "SWC": VIOLET}


def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    zero_line(ax, False)
    strip(ax, [P[t] for t, *_ in TAGS], [c for *_, c in TAGS], np.random.default_rng(SEED), size=22, horizontal=True)
    ax.set_xlim(-0.31, 0.14)
    clean_axis(ax, xlabel="$\\it{R}$² in withheld studies", y=False)
    ax.set_yticks(range(len(TAGS)))
    ax.set_yticklabels([t for _, t, _ in TAGS])
    ax.set_xticks([-0.3, -0.2, -0.1, 0, 0.1])


def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    zero_line(ax)
    ax.plot([0.05, 0.6], [0.05, 0.6], color=INK, lw=0.6)
    ax.text(0.385, 0.44, "All of it predicted", ha="right", va="center", fontsize=8)
    best = P[["regression", "forest_reported", "forest", "lightgbm"]].max(axis=1)
    ax.scatter(V.study, best, s=28, color=BLUE, edgecolors=INK, lw=0.45, zorder=3)
    for i, (dx, dy, ha) in {"Yield": (0.016, 0.035, "left"), "SWC": (0.0, -0.075, "center"), "Erosion": (0.0, 0.055, "center")}.items():
        ax.text(V.study[i] + dx, best[i] + dy, LABEL[i], ha=ha, va="center", fontsize=8)
    ax.set_xlim(0.05, 0.6)
    ax.set_ylim(-0.25, 0.6)
    clean_axis(ax, xlabel="Share of variance between studies", ylabel="Best $\\it{R}$² from covariates")
    ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax.set_yticks([-0.2, 0, 0.2, 0.4, 0.6])


def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    zero_line(ax)
    W = C.pivot(index="share", columns="indicator", values="R2")
    for i in INDICATORS:
        if i not in SHOW:
            ax.plot(100 * W.index, W[i], color="#D9DCE0", lw=0.8, zorder=1.5)
    for i, c in SHOW.items():
        ax.plot(100 * W.index, W[i], color=c, lw=1.2, marker="o", ms=4, mec=INK, mew=0.4, zorder=3, label=LABEL[i])
    ax.plot(100 * W.index, W.median(axis=1), color=INK, lw=1.3, zorder=4, label="Median of 15")
    ax.set_xlim(15, 103)
    ax.set_ylim(-0.8, 0.16)
    clean_axis(ax, xlabel="Training studies used (%)", ylabel="$\\it{R}$² in withheld studies")
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.set_yticks([-0.8, -0.6, -0.4, -0.2, 0])
    ax.legend(loc="lower right", handlelength=1.4, handletextpad=0.4, labelspacing=0.2, borderaxespad=0.1)


def draw_d(fig, ss):
    ax = fig.add_subplot(ss)
    zero_line(ax)
    x = np.arange(len(D))
    ax.fill_between(x, D.null_lo, D.null_hi, color="#EEF0F2", zorder=0.5, lw=0)
    ax.plot(x, D["corr"], color=INK, lw=0.7, zorder=2)
    ax.scatter(x, D["corr"], s=30, color=TEAL, edgecolors=INK, lw=0.45, zorder=3, label="All indicators")
    ax.plot(x, D["corr_no_yield"], color=INK, lw=0.6, ls=(0, (2, 2)), zorder=2)
    ax.scatter(x, D["corr_no_yield"], s=24, color=GOLD, edgecolors=INK, lw=0.45, zorder=3, label="Without crop yield")
    ax.set_xticks(x)
    k = lambda v: f"{v / 1000:g}" if v >= 1000 else f"{v / 1000:.2g}"  # noqa: E731
    ax.set_xticklabels([f"{k(a)}–{k(min(b, 20000))}" if a else f"<{k(b)}" for a, b in zip(D.lo_km, D.hi_km)], rotation=35, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.4, len(D) - 0.6)
    ax.set_ylim(-0.2, 0.7)
    clean_axis(ax, xlabel="Distance between studies (1,000 km)", ylabel="Correlation", x=False)
    ax.set_yticks([-0.2, 0, 0.2, 0.4, 0.6])
    ax.legend(loc="upper right", handletextpad=0.1, labelspacing=0.2, borderaxespad=0.1)


def draw_e(fig, ss):
    ax = fig.add_subplot(ss)
    n = N[N.n >= 80].sort_values("gain", ascending=False)
    y = np.arange(len(n))
    zero_line(ax, False)
    ax.hlines(y, n.prior, n.near, color=MUTED, lw=0.7, zorder=1.5)
    ax.scatter(n.prior, y, s=27, color=MAUVE, edgecolors=INK, lw=0.45, zorder=3, label="Mean response")
    ax.scatter(n.near, y, s=27, color=TEAL, edgecolors=INK, lw=0.45, zorder=3.2, label="Mean response and nearby studies")
    ax.set_ylim(len(n) - 0.4, -0.6)
    ax.set_xlim(-0.53, 0.2)
    clean_axis(ax, xlabel="$\\it{R}$² in withheld studies", y=False)
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[i] for i in n.index])
    ax.set_xticks([-0.5, -0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2])
    outside_legend(ax, above=True, pad_pt=3, ncol=2, columnspacing=1.6, handletextpad=0.1)


def combined():
    fig = print_figure(172)
    gs = print_grid(fig, [116, 146, 196], hspace_pt=9)
    t, m = gs[0].subgridspec(1, 2, width_ratios=[1.12, 1], wspace=0.09), gs[1].subgridspec(1, 2, wspace=0.09)
    for cell, k, f in ((t[0], "a", draw_a), (t[1], "b", draw_b), (m[0], "c", draw_c), (m[1], "d", draw_d), (gs[2], "e", draw_e)):
        draw_panel(fig, cell, k, f)
    return save(fig, FOLDER, STEM)


if __name__ == "__main__":
    print({k: v for k, v in combined().items() if k != "alignment"})
