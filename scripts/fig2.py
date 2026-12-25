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
from figkit import (INK, MUTED, ROLE, clean_axis, draw_panel, nudged, outside_legend, print_figure, print_grid, print_setup,  # noqa: E402
                    save, strip, zero_line)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

print_setup()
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
    y = np.r_[np.arange(len(order)), len(order) + 0.35]
    vals = np.vstack([T.to_numpy(), T.median().to_numpy()])
    zero_line(ax, False)
    ax.hlines(y, vals.min(1), vals.max(1), color=MUTED, lw=0.7, zorder=1.5)
    at = nudged(vals, y, 0.008)
    for j, u in enumerate(UNITS):
        ax.scatter(vals[:, j], at[:, j], s=np.r_[np.full(len(order), 27), 46], color=ROLE[u], edgecolors=INK, lw=0.45, zorder=3 + j * 0.1, label=UL[j])
    ax.axhline(len(order) - 0.33, color=MUTED, lw=0.6)
    ax.set_xlim(-0.43, 0.63)
    ax.set_ylim(len(order) + 0.95, -0.6)
    clean_axis(ax, xlabel="Cross-validated $\\it{R}$²", y=False)
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[i] for i in order] + ["Median"])
    ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4, 0.6])
    leg = outside_legend(ax, above=True, pad_pt=3, ncol=4, columnspacing=1.6, handletextpad=0.1)
    for h in leg.legend_handles:
        h.set_sizes([27])


def draw_b(fig, ss):
    g = ss.subgridspec(1, 3, wspace=0.08)
    rng = np.random.default_rng(SEED)
    for k, ind in enumerate(("Yield", "SOC", "SWC")):
        ax = fig.add_subplot(g[k])
        zero_line(ax)
        d = B[B.indicator == ind]
        strip(ax, [d.R2[d.unit == u].clip(lower=-0.8) for u in UNITS], [ROLE[u] for u in UNITS], rng, size=15, line=True)
        ax.set_ylim(-0.87, 0.68)
        clean_axis(ax, ylabel="Cross-validated $\\it{R}$²" if k == 0 else None, x=False)
        ax.set_yticks([-0.8, -0.4, 0, 0.4])
        ax.set_xticks(range(4))
        ax.set_xticklabels(["Record", "Control\ngroup", "Site-\nyear", "Study"])
        ax.tick_params(labelleft=k == 0)
        ax.set_title(LABEL[ind], fontsize=8, pad=3)


def draw_c(fig, ss):
    g = ss.subgridspec(1, 2, wspace=0.10)
    lim = (-1.75, 2.45)
    for k, (u, t) in enumerate((("record", "Records withheld"), ("study", "Studies withheld"))):
        ax = fig.add_subplot(g[k])
        d = R[(R.indicator == "Yield") & (R.unit == u) & (R.rep == 0)]
        assert d[["y", "p"]].min().min() > lim[0] and d[["y", "p"]].max().max() < lim[1]
        ax.hexbin(d.y, d.p, gridsize=32, extent=(*lim, *lim), cmap=tint(ROLE[u]), mincnt=1, bins="log", linewidths=0.12, edgecolors="white")
        ax.plot(lim, lim, color=INK, lw=0.6, ls=(0, (4, 3)))
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
        clean_axis(ax, xlabel="Observed (lnRR)", ylabel="Predicted (lnRR)" if k == 0 else None)
        ax.set_xticks([-1, 0, 1, 2])
        ax.set_yticks([-1, 0, 1, 2])
        ax.tick_params(labelleft=k == 0)
        ax.set_title(t, fontsize=8, pad=3)
        ax.text(0.04, 0.98, f"$\\it{{R}}$² = {T.loc['Yield', u]:.2f}", transform=ax.transAxes, va="top", ha="left", fontsize=8)


def draw_d(fig, ss):
    ax = fig.add_subplot(ss)
    lim = (-0.95, 0.68)
    ax.plot(lim, lim, color=INK, lw=0.6, ls=(0, (4, 3)), zorder=1)
    for u in ("study", "record"):
        ax.scatter(T[u], P[u], s=22, color=ROLE[u], edgecolors=INK, lw=0.45, zorder=3, label=f"{u.capitalize()} withheld")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    clean_axis(ax, xlabel="$\\it{R}$², all covariates", ylabel="$\\it{R}$², coordinates and year")
    ax.set_xticks([-0.8, -0.4, 0, 0.4])
    ax.set_yticks([-0.8, -0.4, 0, 0.4])


def combined():
    fig = print_figure(176)
    gs = print_grid(fig, [212, 118, 148], hspace_pt=9)
    draw_panel(fig, gs[0], "a", draw_a)
    draw_panel(fig, gs[1], "b", draw_b)
    q = gs[2].subgridspec(1, 2, width_ratios=[1.83, 1], wspace=0.09)
    draw_panel(fig, q[0], "c", draw_c)
    draw_panel(fig, q[1], "d", draw_d)
    return save(fig, FOLDER, STEM)


if __name__ == "__main__":
    print({k: v for k, v in combined().items() if k != "alignment"})
