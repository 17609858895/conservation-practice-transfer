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
from figkit import (BLUE, GOLD, INK, MAUVE, MUTED, ROLE, VIOLET, clean_axis, draw_panel, outside_legend, publication_figure,  # noqa: E402
                    save, setup, strip, zero_line)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

setup()
STEM, FOLDER = "Fig6_added_studies", FIG / "Fig6_added_studies"
M, X = pd.read_csv(RES / "ladder_metrics.csv"), pd.read_csv(RES / "external_metrics.csv")
IND = [i for i in INDICATORS if i in set(X.indicator)]
TIERS = [("years", "years", "years", "Other\nsite-years"), ("pair", "blocks", "separate", "Other\ncontrol"), ("pair", "arms", "shared", "Same\ncontrol")]
KEY = {"none": "No record", "years": "Other site-years", "separate": "Other control", "shared": "Same control"}


def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    zero_line(ax)
    P = X[(X.panel == "every") & (X.tier == "prior")].pivot(index="indicator", columns="tag", values="R2").reindex(IND)
    y = np.arange(len(IND))
    lo = -0.95
    ax.vlines(y, P.min(axis=1).clip(lower=lo), P.max(axis=1), color=MUTED, lw=1.2, zorder=1.5)
    for t, lab, c in [v for v in (("external_mean", "Mean response", MAUVE), ("external_regression", "Meta-regression", GOLD), ("external_forest", "Random forest", BLUE)) if v[0] in P]:
        ax.scatter(y, P[t].clip(lower=lo), s=82, color=c, edgecolors=INK, lw=0.7, zorder=3, label=lab)
    ax.set_xlim(-0.6, len(IND) - 0.4)
    ax.set_ylim(-0.92, 0.2)
    clean_axis(ax, ylabel="$\\it{R}^2$ in added studies", x=False)
    ax.set_xticks(y)
    ax.set_xticklabels([LABEL[i] for i in IND], rotation=38, ha="right", rotation_mode="anchor")
    ax.set_yticks([-0.8, -0.6, -0.4, -0.2, 0, 0.2])
    ax.legend(loc="lower left", handletextpad=0.1, labelspacing=0.3, borderaxespad=0.1)


def draw_b(fig, ss):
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
            ax.scatter(k + rng.uniform(-0.15, 0.15, len(v)), v, s=74, color=ROLE[role], edgecolors=INK, lw=0.6, zorder=3)
            ax.plot([k - 0.27, k + 0.27], [np.median(v)] * 2, color=INK, lw=2.2, zorder=4)
            ticks.append(k)
            names.append(lab)
            k += 1
        k += 0.45
    ax.set_xlim(-0.55, k - 0.9)
    ax.set_ylim(-1.0, 0.75)
    clean_axis(ax, ylabel="$\\it{R}^2$ in added studies", x=False)
    ax.set_xticks(ticks)
    ax.set_xticklabels(names)
    ax.set_yticks([-0.9, -0.6, -0.3, 0, 0.3, 0.6])


def pair_axis(ax, y, a, sa, b, sb, dy=0.17):
    zero_line(ax, False)
    for d, m, se, c, lab in ((-dy, a, sa, "white", "First release"), (dy, b, sb, VIOLET, "Added studies")):
        ax.errorbar(m, y + d, xerr=1.96 * np.asarray(se), fmt="none", ecolor=INK, elinewidth=1.2, zorder=2)
        ax.scatter(m, y + d, s=82, color=c, edgecolors=INK, lw=0.9, zorder=3, label=lab)


def draw_shift(fig, ss):
    ax = fig.add_subplot(ss)
    S = pd.read_csv(RES / "added_shift.csv")
    S = S[S.data == "all practices"].set_index("indicator").reindex(IND)
    y = np.arange(len(IND))
    pair_axis(ax, y, S["first"], S.first_se, S.added, S.added_se)
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[i] for i in IND])
    ax.set_ylim(len(y) - 0.45, -0.55)
    ax.set_xlim(-0.32, 0.26)
    clean_axis(ax, xlabel="Mean log response ratio", y=False)
    ax.set_xticks([-0.2, 0, 0.2])
    outside_legend(ax, above=True, pad_pt=6, ncol=2, columnspacing=0.8, handletextpad=0.1)


def draw_rain(fig, ss):
    ax = fig.add_subplot(ss)
    R = pd.read_csv(RES / "added_rainfall.csv")
    R = R[R.indicator == "Yield"].set_index(["part", "precipitation"])
    zero_line(ax)
    lab = ["below 600 mm", "600 mm and above"]
    for part, c, d in (("dev", "white", -0.14), ("added", VIOLET, 0.14)):
        r = R.loc[part].reindex(lab)
        ax.errorbar(np.arange(2) + d, r["mean"], yerr=1.96 * r.se, fmt="none", ecolor=INK, elinewidth=1.2, zorder=2)
        ax.scatter(np.arange(2) + d, r["mean"], s=88, color=c, edgecolors=INK, lw=0.9, zorder=3)
        for k in range(2):
            ax.text(k + d, -0.232, f"{int(r.studies.iloc[k])}", ha="center", va="bottom", fontsize=13)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.24, 0.26)
    clean_axis(ax, ylabel="Yield response to cover crops (lnRR)", x=False)
    ax.set_yticks([-0.2, -0.1, 0, 0.1, 0.2])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["< 600 mm\nper year", "≥ 600 mm\nper year"])


def draw_d(fig, ss):
    ax = fig.add_subplot(ss)
    m = X[X.tag == "external_mean"].set_index(["panel", "tier"]).sort_index()
    rng = np.random.default_rng(SEED)
    for q in (80, 90):
        ax.axhline(q, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=1)
    sets = [("every", "prior", "none", "No\nrecord")] + TIERS
    sets = [sets[0]] + [(p, t, r, l) for p, t, r, l in TIERS]
    for j, (p, t, role, _) in enumerate(sets):
        for q, mk, s in ((80, "o", -0.17), (90, "s", 0.17)):
            v = 100 * m.loc[(p, t), f"cov_norm{q}"].to_numpy()
            ax.scatter(j + s + rng.uniform(-0.08, 0.08, len(v)), v, s=54, marker=mk, color=ROLE[role], edgecolors=INK, lw=0.6, zorder=3)
            ax.plot([j + s - 0.15, j + s + 0.15], [np.median(v)] * 2, color=INK, lw=2.2, zorder=4)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(64, 101)
    clean_axis(ax, ylabel="Interval coverage (%)", x=False)
    ax.set_yticks([70, 80, 90, 100])
    ax.set_xticks(range(4))
    ax.set_xticklabels([l for *_, l in sets])


def combined():
    fig = publication_figure((17.5, 13.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1], left=0.03, right=0.985, top=0.985, bottom=0.02, hspace=0.09)
    t, b = gs[0].subgridspec(1, 3, width_ratios=[1.12, 0.72, 1.25], wspace=0.12), gs[1].subgridspec(1, 2, width_ratios=[1.12, 1], wspace=0.10)
    for cell, k, f in ((t[0], "a", draw_shift), (t[1], "b", draw_rain), (t[2], "c", draw_a), (b[0], "d", draw_b), (b[1], "e", draw_d)):
        draw_panel(fig, cell, k, f)
    return save(fig, FOLDER, STEM)


if __name__ == "__main__":
    print({k: v for k, v in combined().items() if k != "alignment"})
