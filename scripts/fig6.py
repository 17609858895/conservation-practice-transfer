"""Fig. 6 | Test on the studies added in the second release.

a  mean response in the first release and in the added studies     b  yield response to cover crops by annual precipitation
c  no record of the study: three predictors                         d  with other site-years, another control or the same control
e  coverage of the prediction intervals
Run: python scripts/fig6.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import FIG, INDICATORS, LABEL, RES, SEED  # noqa: E402
from figkit import (BLUE, GOLD, INK, MAUVE, MUTED, ROLE, clean_axis, draw_panel, nudged, outside_legend, print_figure,  # noqa: E402
                    print_grid, print_setup, save, zero_line)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

print_setup()
STEM, FOLDER = "Fig6_added_studies", FIG / "Fig6_added_studies"
M, X = pd.read_csv(RES / "ladder_metrics.csv"), pd.read_csv(RES / "external_metrics.csv")
IND = [i for i in INDICATORS if i in set(X.indicator)]
TIERS = [("years", "years", "years", "Other\nsite-years"), ("pair", "blocks", "separate", "Other\ncontrol"), ("pair", "arms", "shared", "Same\ncontrol")]
KEY = {"none": "No record", "years": "Other site-years", "separate": "Other control", "shared": "Same control"}


def draw_shift(fig, ss):
    ax = fig.add_subplot(ss)
    S = pd.read_csv(RES / "added_shift.csv")
    S = S[S.data == "all practices"].set_index("indicator").reindex(IND)
    y = np.arange(len(IND))
    zero_line(ax, False)
    for d, m, se, role, mk, lab in ((-0.18, S["first"], S.first_se, "dev", "o", "First release"), (0.18, S.added, S.added_se, "added", "^", "Added studies")):
        ax.hlines(y + d, m - 1.96 * se, m + 1.96 * se, color=INK, lw=0.7, zorder=2)
        ax.scatter(m, y + d, s=26, color=ROLE[role], marker=mk, edgecolors=INK, lw=0.5, zorder=3, label=lab)
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[i] for i in IND])
    ax.set_ylim(len(y) - 0.45, -0.55)
    ax.set_xlim(-0.28, 0.24)
    clean_axis(ax, xlabel="Mean log response ratio", y=False)
    ax.set_xticks([-0.2, -0.1, 0, 0.1, 0.2])
    outside_legend(ax, above=True, pad_pt=3, ncol=2, columnspacing=1.0, handletextpad=0.1)


def draw_rain(fig, ss):
    ax = fig.add_subplot(ss)
    R = pd.read_csv(RES / "added_rainfall.csv")
    R = R[R.indicator == "Yield"].set_index(["part", "precipitation"])
    zero_line(ax)
    lab = ["below 600 mm", "600 mm and above"]
    for part, mk, d in (("dev", "o", -0.17), ("added", "^", 0.17)):
        r = R.loc[part].reindex(lab)
        ax.vlines(np.arange(2) + d, r["mean"] - 1.96 * r.se, r["mean"] + 1.96 * r.se, color=INK, lw=0.7, zorder=2)
        ax.scatter(np.arange(2) + d, r["mean"], s=30, color=ROLE[part], marker=mk, edgecolors=INK, lw=0.5, zorder=3)
        for k in range(2):
            ax.text(k + d, -0.262, f"{int(r.studies.iloc[k])}", ha="center", va="bottom", fontsize=8)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.27, 0.22)
    clean_axis(ax, ylabel="Yield response (lnRR)", x=False)
    ax.set_yticks([-0.2, -0.1, 0, 0.1, 0.2])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["< 600 mm\nper year", "≥ 600 mm\nper year"])


def draw_c(fig, ss):
    ax = fig.add_subplot(ss)
    zero_line(ax, False)
    P = X[(X.panel == "every") & (X.tier == "prior")].pivot(index="indicator", columns="tag", values="R2").reindex(IND)
    y = np.arange(len(IND))
    ax.hlines(y, P.min(axis=1), P.max(axis=1), color=MUTED, lw=0.7, zorder=1.5)
    show = (("external_mean", "Mean response", MAUVE), ("external_regression", "Meta-regression", GOLD), ("external_forest", "Random forest", BLUE))
    at = nudged(P[[t for t, *_ in show]], y, 0.007)
    for j, (t, lab, c) in enumerate(show):
        ax.scatter(P[t], at[:, j], s=27, color=c, edgecolors=INK, lw=0.45, zorder=3, label=lab)
    ax.set_ylim(len(IND) - 0.45, -0.55)
    ax.set_xlim(-0.48, 0.1)
    clean_axis(ax, xlabel="$\\it{R}$² in added studies", y=False)
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[i] for i in IND])
    ax.set_xticks([-0.4, -0.3, -0.2, -0.1, 0, 0.1])
    outside_legend(ax, above=True, pad_pt=3, ncol=3, columnspacing=1.6, handletextpad=0.1)


def draw_d(fig, ss):
    ax = fig.add_subplot(ss)
    zero_line(ax)
    m = X[X.tag == "external_mean"]
    rng = np.random.default_rng(SEED)
    k = 0
    ticks, names = [], []
    groups = [("years", [("prior", "none", "No\nrecord"), ("years", "years", "Other\nsite-years")]),
              ("pair", [("prior", "none", "No\nrecord"), ("blocks", "separate", "Other\ncontrol"), ("arms", "shared", "Same\ncontrol")])]
    for p, tiers in groups:
        for tier, role, lab in tiers:
            v = m[(m.panel == p) & (m.tier == tier)].R2.clip(lower=-0.95).to_numpy()
            ax.scatter(k + rng.uniform(-0.15, 0.15, len(v)), v, s=25, color=ROLE[role], edgecolors=INK, lw=0.4, zorder=3)
            ax.plot([k - 0.27, k + 0.27], [np.median(v)] * 2, color=INK, lw=1.3, zorder=4)
            ticks.append(k)
            names.append(lab)
            k += 1
        k += 0.3
    ax.set_xlim(-0.5, k - 0.8)
    ax.set_ylim(-1.0, 0.72)
    clean_axis(ax, ylabel="$\\it{R}$² in added studies", x=False)
    ax.set_xticks(ticks)
    ax.set_xticklabels(names)
    ax.set_yticks([-0.9, -0.6, -0.3, 0, 0.3, 0.6])


def draw_e(fig, ss):
    ax = fig.add_subplot(ss)
    m = X[X.tag == "external_mean"].set_index(["panel", "tier"]).sort_index()
    rng = np.random.default_rng(SEED)
    for q in (80, 90):
        ax.axhline(q, color=INK, lw=0.6, ls=(0, (4, 3)), zorder=1)
    sets = [("every", "prior", "none", "No\nrecord")] + TIERS
    for j, (p, t, role, _) in enumerate(sets):
        for q, mk, s in ((80, "o", -0.19), (90, "s", 0.19)):
            v = 100 * m.loc[(p, t), f"cov_norm{q}"].to_numpy()
            ax.scatter(j + s + rng.uniform(-0.09, 0.09, len(v)), v, s=19, marker=mk, color=ROLE[role], edgecolors=INK, lw=0.4, zorder=3)
            ax.plot([j + s - 0.16, j + s + 0.16], [np.median(v)] * 2, color=INK, lw=1.3, zorder=4)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(66, 101)
    clean_axis(ax, ylabel="Interval coverage (%)", x=False)
    ax.set_yticks([70, 80, 90, 100])
    ax.set_xticks(range(4))
    ax.set_xticklabels([l for *_, l in sets])


def combined():
    fig = print_figure(160)
    gs = print_grid(fig, [164, 134, 134], hspace_pt=9)
    t, b = gs[0].subgridspec(1, 2, width_ratios=[1.35, 1], wspace=0.09), gs[2].subgridspec(1, 2, width_ratios=[1.15, 1], wspace=0.09)
    for cell, k, f in ((t[0], "a", draw_shift), (t[1], "b", draw_rain), (gs[1], "c", draw_c), (b[0], "d", draw_d), (b[1], "e", draw_e)):
        draw_panel(fig, cell, k, f)
    return save(fig, FOLDER, STEM)


if __name__ == "__main__":
    print({k: v for k, v in combined().items() if k != "alignment"})
