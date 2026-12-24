"""Fig. 2 | The apparent skill of global models depends on the unit that is held out.

a  random forest, R2 per indicator for four held-out units
b  20 algorithms, crop yield, soil organic C and soil water
c  predicted against observed yield response with records and with studies held out
d  accuracy with all covariates against accuracy with coordinates and sampling year only
Run: python scripts/fig2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import FIG, INDICATORS, LABEL, RES, SEED  # noqa: E402
from figkit import (BLUE, INK, MUTED, ROLE, ROSE, clean_axis, draw_panel, outside_legend, publication_figure, save, setup,  # noqa: E402
                    strip, zero_line)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

setup()
STEM, FOLDER = "Fig2_heldout_unit", FIG / "Fig2_heldout_unit"
UNITS = ["record", "control group", "site-year", "study"]
UL = ["Record", "Control group", "Site-year", "Study"]
M = pd.read_csv(RES / "holdout_metrics.csv")
T = M.pivot(index="indicator", columns="unit", values="R2").reindex(INDICATORS)[UNITS]
LO, HI = (M.pivot(index="indicator", columns="unit", values=c).reindex(INDICATORS)[UNITS] for c in ("lo", "hi"))
B = pd.read_csv(RES / "holdout_benchmark.csv")
R = pd.read_csv(RES / "holdout_rows_forest.csv.gz")
P = pd.read_csv(RES / "location_only.csv").pivot(index="indicator", columns="unit", values="R2").reindex(INDICATORS)


def tint(colour, start=0.2):
    c = np.array(to_rgb(colour))
    return LinearSegmentedColormap.from_list("t", [tuple(1 - start * (1 - c)), tuple(c)])


def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    order = [*INDICATORS]
    y = np.r_[np.arange(len(order)), len(order) + 0.6]
    vals = np.vstack([T.to_numpy(), T.median().to_numpy()])
    zero_line(ax, False)
    ax.hlines(y, vals.min(1), vals.max(1), color=MUTED, lw=1.2, zorder=1.5)
    for j, u in enumerate(UNITS):
        ax.scatter(vals[:, j], y, s=np.r_[np.full(len(order), 78), 150], color=ROLE[u], edgecolors=INK, lw=0.7, zorder=3 + j * 0.1, label=UL[j])
    ax.axhline(len(order) - 0.2, color=MUTED, lw=0.9)
    ax.set_xlim(-0.45, 0.66)
    ax.set_ylim(len(order) + 1.2, -0.6)
    clean_axis(ax, xlabel="Cross-validated $\\it{R}^2$", y=False)
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[i] for i in order] + ["Median"])
    ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4, 0.6])
    leg = outside_legend(ax, above=True, pad_pt=8, ncol=4, columnspacing=0.9, handletextpad=0.1)
    for h in leg.legend_handles:
        h.set_sizes([78])


def draw_b(fig, ss):
    g = ss.subgridspec(1, 3, wspace=0.10)
    rng = np.random.default_rng(SEED)
    for k, ind in enumerate(("Yield", "SOC", "SWC")):
        ax = fig.add_subplot(g[k])
        zero_line(ax)
        d = B[B.indicator == ind]
        strip(ax, [d.R2[d.unit == u].clip(lower=-0.8) for u in UNITS], [ROLE[u] for u in UNITS], rng, size=46, line=True)
        ax.set_ylim(-0.85, 0.72)
        clean_axis(ax, ylabel="Cross-validated $\\it{R}^2$" if k == 0 else None, x=False)
        ax.set_yticks([-0.8, -0.4, 0, 0.4])
        ax.set_xticks(range(4))
        ax.set_xticklabels(UL, rotation=35, ha="right", rotation_mode="anchor")
        ax.tick_params(labelleft=k == 0)
        ax.set_title(LABEL[ind], fontsize=13, pad=6)


def draw_c(fig, ss):
    g = ss.subgridspec(1, 2, wspace=0.10)
    lim = (-1.4, 2.6)
    for k, (u, t) in enumerate((("record", "Records withheld"), ("study", "Studies withheld"))):
        ax = fig.add_subplot(g[k])
        d = R[(R.indicator == "Yield") & (R.unit == u) & (R.rep == 0)]
        ax.hexbin(d.y, d.p, gridsize=32, extent=(*lim, *lim), cmap=tint(ROLE[u]), mincnt=1, bins="log", linewidths=0.25, edgecolors="white")
        ax.plot(lim, lim, color=INK, lw=1.0, ls=(0, (4, 3)))
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
        clean_axis(ax, xlabel="Observed (lnRR)", ylabel="Predicted (lnRR)" if k == 0 else None)
        ax.set_xticks([-1, 0, 1, 2])
        ax.set_yticks([-1, 0, 1, 2])
        ax.tick_params(labelleft=k == 0)
        ax.text(0.04, 0.96, f"{t}\n$\\it{{R}}^2$ = {T.loc['Yield', u]:.2f}", transform=ax.transAxes, va="top", ha="left", fontsize=13, linespacing=1.35)


def draw_d(fig, ss):
    ax = fig.add_subplot(ss)
    lim = (-0.95, 0.75)
    ax.plot(lim, lim, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=1)
    for u in ("study", "record"):
        ax.scatter(T[u], P[u], s=62, color=ROLE[u], edgecolors=INK, lw=0.7, zorder=3, label=f"{u.capitalize()} withheld")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    clean_axis(ax, xlabel="$\\it{R}^2$, all covariates", ylabel="$\\it{R}^2$, coordinates and year")
    ax.set_xticks([-0.8, -0.4, 0, 0.4])
    ax.set_yticks([-0.8, -0.4, 0, 0.4])


def combined():
    fig = publication_figure((18.5, 12.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.42], left=0.03, right=0.985, top=0.985, bottom=0.02, wspace=0.10)
    r = gs[1].subgridspec(2, 1, height_ratios=[1.62, 1], hspace=0.07)
    draw_panel(fig, gs[0], "a", draw_a)
    draw_panel(fig, r[0], "b", draw_b)
    q = r[1].subgridspec(1, 2, width_ratios=[1.72, 1], wspace=0.08)
    draw_panel(fig, q[0], "c", draw_c)
    draw_panel(fig, q[1], "d", draw_d)
    return save(fig, FOLDER, STEM)


if __name__ == "__main__":
    print({k: v for k, v in combined().items() if k != "alignment"})
