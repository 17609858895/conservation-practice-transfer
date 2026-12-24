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
from figkit import (BLUE, GOLD, INK, MAUVE, MUTED, PGREEN, ROLE, ROSE, TEAL, VIOLET, clean_axis, draw_panel, outside_legend,  # noqa: E402
                    publication_figure, save, setup, strip, zero_line)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

setup()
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
    zero_line(ax)
    strip(ax, [P[t].clip(lower=-0.5) for t, *_ in TAGS], [c for *_, c in TAGS], np.random.default_rng(SEED))
    ax.set_ylim(-0.42, 0.42)
    clean_axis(ax, ylabel="$\\it{R}^2$ in withheld studies", x=False)
    ax.set_xticks(range(len(TAGS)))
    ax.set_xticklabels([t for _, t, _ in TAGS], rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks([-0.4, -0.2, 0, 0.2, 0.4])


def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    zero_line(ax)
    ax.plot([0, 0.6], [0, 0.6], color=INK, lw=1.0)
    ax.text(0.40, 0.445, "All of it predicted", rotation=0, ha="right", va="bottom", fontsize=13)
    best = P[["regression", "forest_reported", "forest", "lightgbm"]].max(axis=1)
    ax.scatter(V.study, best.clip(lower=-0.5), s=80, color=BLUE, edgecolors=INK, lw=0.7, zorder=3)
    for i, (dx, dy, ha) in {"Yield": (0.012, 0.03, "left"), "SWC": (0.0, -0.06, "center"), "Erosion": (0.0, 0.035, "center")}.items():
        ax.text(V.study[i] + dx, best[i] + dy, LABEL[i], ha=ha, va="center", fontsize=13)
    ax.set_xlim(0.05, 0.6)
    ax.set_ylim(-0.25, 0.6)
    clean_axis(ax, xlabel="Share of variance between studies", ylabel="Best $\\it{R}^2$ from covariates")
    ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax.set_yticks([-0.2, 0, 0.2, 0.4, 0.6])


def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    zero_line(ax)
    W = C.pivot(index="share", columns="indicator", values="R2")
    for i in INDICATORS:
        if i not in SHOW:
            ax.plot(100 * W.index, W[i].clip(lower=-0.6), color="#D9DCE0", lw=1.3, zorder=1.5)
    for i, c in SHOW.items():
        ax.plot(100 * W.index, W[i].clip(lower=-0.6), color=c, lw=2.0, marker="o", ms=7, mec=INK, mew=0.6, zorder=3, label=LABEL[i])
    ax.plot(100 * W.index, W.median(axis=1), color=INK, lw=2.2, zorder=4, label="Median of 15")
    ax.set_xlim(14, 104)
    ax.set_ylim(-0.75, 0.22)
    clean_axis(ax, xlabel="Training studies used (%)", ylabel="$\\it{R}^2$ in withheld studies")
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.set_yticks([-0.6, -0.4, -0.2, 0, 0.2])
    ax.legend(loc="lower right", handlelength=1.4, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.1)


def draw_d(fig, ss):
    ax = fig.add_subplot(ss)
    zero_line(ax)
    x = np.arange(len(D))
    ax.fill_between(x, D.null_lo, D.null_hi, color="#EEF0F2", zorder=0.5, lw=0)
    ax.plot(x, D["corr"], color=INK, lw=1.2, zorder=2)
    ax.scatter(x, D["corr"], s=90, color=TEAL, edgecolors=INK, lw=0.7, zorder=3, label="All indicators")
    ax.plot(x, D["corr_no_yield"], color=INK, lw=1.0, ls=(0, (2, 2)), zorder=2)
    ax.scatter(x, D["corr_no_yield"], s=70, color=GOLD, edgecolors=INK, lw=0.7, zorder=3, label="Without crop yield")
    ax.set_xticks(x)
    k = lambda v: f"{v / 1000:g}" if v >= 1000 else f"{v / 1000:.2g}"  # noqa: E731
    ax.set_xticklabels([f"{k(a)}–{k(min(b, 20000))}" if a else f"<{k(b)}" for a, b in zip(D.lo_km, D.hi_km)], rotation=35, ha="right", rotation_mode="anchor")
    ax.set_ylim(-0.2, 0.75)
    clean_axis(ax, xlabel="Distance between studies (1,000 km)", ylabel="Correlation of study effects", x=False)
    ax.set_yticks([-0.2, 0, 0.2, 0.4, 0.6])
    ax.legend(loc="upper right", handletextpad=0.1, borderaxespad=0.1)


def draw_e(fig, ss):
    ax = fig.add_subplot(ss)
    n = N[N.n >= 80].sort_values("gain", ascending=False)
    x = np.arange(len(n))
    zero_line(ax)
    ax.vlines(x, n.prior.clip(lower=-0.6), n.near.clip(lower=-0.6), color=MUTED, lw=1.2, zorder=1.5)
    ax.scatter(x, n.prior.clip(lower=-0.6), s=78, color=MAUVE, edgecolors=INK, lw=0.7, zorder=3, label="Mean response")
    ax.scatter(x, n.near.clip(lower=-0.6), s=78, color=TEAL, edgecolors=INK, lw=0.7, zorder=3.2, label="Mean + nearby studies")
    ax.set_xlim(-0.6, len(n) - 0.4)
    ax.set_ylim(-0.62, 0.3)
    clean_axis(ax, ylabel="$\\it{R}^2$ in withheld studies", x=False)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[i] for i in n.index], rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks([-0.6, -0.3, 0, 0.3])
    outside_legend(ax, above=True, pad_pt=6, ncol=2, columnspacing=0.9, handletextpad=0.1)


def combined():
    fig = publication_figure((17.5, 12.6))
    gs = fig.add_gridspec(2, 1, left=0.03, right=0.985, top=0.985, bottom=0.02, hspace=0.13)
    t, b = gs[0].subgridspec(1, 3, width_ratios=[1.2, 1.1, 1.15], wspace=0.13), gs[1].subgridspec(1, 2, width_ratios=[1, 1.9], wspace=0.10)
    for cell, k, f in ((t[0], "a", draw_a), (t[1], "b", draw_b), (t[2], "c", draw_c), (b[0], "d", draw_d), (b[1], "e", draw_e)):
        draw_panel(fig, cell, k, f)
    return save(fig, FOLDER, STEM)


if __name__ == "__main__":
    print({k: v for k, v in combined().items() if k != "alignment"})
