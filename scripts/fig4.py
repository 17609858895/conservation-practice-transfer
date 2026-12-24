"""Fig. 4 | What records of the same study add to a prediction.

a  records with other site-years                 b  records with other controls and other treatments on their own control
c  R2 per indicator                              d  expected from the variance components against observed
e  the same local records added to a covariate-free and to a covariate-based prediction
Run: python scripts/fig4.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import FIG, INDICATORS, LABEL, RES, SEED  # noqa: E402
from figkit import (BLUE, INK, ROLE, ROSE, clean_axis, draw_panel, publication_figure,  # noqa: E402
                    save, setup, strip, zero_line)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

setup()
STEM, FOLDER = "Fig4_local_evidence", FIG / "Fig4_local_evidence"
M = pd.read_csv(RES / "ladder_metrics.csv")
S = pd.read_csv(RES / "ladder_summary.csv")
YEARS = [("prior", "No\nrecord", "none"), ("year1", "One\nsite-year", "years"), ("past", "Earlier\nyears", "years"), ("years", "All\nsite-years", "years")]
PAIR = [("prior", "No\nrecord", "none"), ("block1", "One\nrecord", "separate"), ("blocks", "All\nrecords", "separate"),
        ("arm1", "One\nrecord", "shared"), ("arms", "All\nrecords", "shared")]
KEY = {"none": "No record", "years": "Other site-years", "separate": "Other control", "shared": "Same control"}


def get(tag, panel, col="R2"):
    return M[(M.tag == tag) & (M.panel == panel)].pivot(index="indicator", columns="tier", values=col).reindex(INDICATORS)


def ladder(ax, panel, tiers, ylim=(-0.62, 0.86)):
    zero_line(ax)
    T = get("mean", panel)
    s = S[(S.tag == "mean") & (S.panel == panel)].set_index("tier")
    strip(ax, [T[t].clip(lower=ylim[0] + 0.02) for t, *_ in tiers], [ROLE[k] for *_, k in tiers], np.random.default_rng(SEED), line=False)
    for j, (t, *_1) in enumerate(tiers):
        ax.vlines(j + 0.36, s.lo[t], s.hi[t], color=INK, lw=1.6, zorder=4)
    ax.set_ylim(*ylim)
    clean_axis(ax, ylabel="$\\it{R}^2$ in withheld studies", x=False)
    ax.set_xticks(range(len(tiers)))
    ax.set_xticklabels([t for _, t, _ in tiers])
    ax.set_yticks([-0.5, -0.25, 0, 0.25, 0.5, 0.75])


def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    ladder(ax, "years", YEARS)
    ax.text(2.0, 0.80, "Other site-years", ha="center", va="center", fontsize=13)


def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    ladder(ax, "pair", PAIR)
    ax.text(1.5, 0.80, "Other control", ha="center", va="center", fontsize=13)
    ax.text(3.5, 0.80, "Same control", ha="center", va="center", fontsize=13)
    ax.set_ylabel("")
    ax.tick_params(labelleft=False)


def draw_c(fig, ss):
    cols = [("years", t, l, k) for t, l, k in YEARS] + [("pair", t, l, k) for t, l, k in PAIR]
    Z = np.column_stack([get("mean", p)[t].to_numpy() if t in get("mean", p) else np.full(len(INDICATORS), np.nan) for p, t, *_ in cols])
    ax = fig.add_subplot(ss)
    cmap = LinearSegmentedColormap.from_list("d", [BLUE, "#FFFFFF", ROSE])
    x = np.r_[np.arange(len(YEARS)), len(YEARS) + 0.35 + np.arange(len(PAIR))]
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            v = Z[i, j]
            col = "#EEF0F2" if np.isnan(v) else cmap(np.clip((v + 0.7) / 1.4, 0, 1))
            ax.add_patch(Rectangle((x[j] - 0.5, i - 0.5), 1, 1, facecolor=col, edgecolor="white", lw=1.6, gid="palette_blend"))
            ax.text(x[j], i, "–" if np.isnan(v) else f"{v + 0.0:.2f}".replace("-0.00", "0.00").replace("-", "−"), ha="center", va="center", fontsize=13)
    ax.set_xlim(-0.5, x[-1] + 0.5)
    ax.set_ylim(len(INDICATORS) - 0.5, -0.5)
    clean_axis(ax, x=False, y=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    ax.set_yticks(range(len(INDICATORS)))
    ax.set_yticklabels([LABEL[i] for i in INDICATORS])
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, _, l, _ in cols])
    for x0, x1, t in ((1, 3, "Other site-years"), (5.35, 6.35, "Other control"), (7.35, 8.35, "Same control")):
        ax.plot([x0 - 0.42, x1 + 0.42], [-0.68] * 2, color=INK, lw=1.1, clip_on=False)
        ax.text((x0 + x1) / 2, -0.82, t, ha="center", va="bottom", fontsize=13)


def flat(tag):
    k = {"year1": "years", "past": "years", "years": "years", "block1": "separate", "blocks": "separate", "arm1": "shared", "arms": "shared"}
    d = M[(M.tag == tag) & M.panel.isin(["years", "pair"]) & (M.tier.isin(k))].copy()
    d["kind"] = d.tier.map(k)
    return d


def draw_d(fig, ss):
    ax = fig.add_subplot(ss)
    d, lim = flat("mean"), (-0.42, 0.86)
    ax.plot(lim, lim, color=INK, lw=1.0, ls=(0, (4, 3)))
    for k in ("years", "separate", "shared"):
        e = d[d.kind == k]
        ax.scatter(e.R2_expected.clip(*lim), e.R2.clip(*lim), s=58, color=ROLE[k], edgecolors=INK, lw=0.6, zorder=3, label=KEY[k])
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    clean_axis(ax, xlabel="$\\it{R}^2$ expected from variance components", ylabel="$\\it{R}^2$ observed")
    for f in (ax.set_xticks, ax.set_yticks):
        f([-0.4, 0, 0.4, 0.8])
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.03), handletextpad=0.0, labelspacing=0.3, borderaxespad=0)


def draw_e(fig, ss):
    ax = fig.add_subplot(ss)
    a, b, lim = flat("mean").set_index(["indicator", "panel", "tier"]), flat("forest").set_index(["indicator", "panel", "tier"]), (-0.42, 0.86)
    ax.plot(lim, lim, color=INK, lw=1.0, ls=(0, (4, 3)))
    j = a.join(b.R2.rename("f"))
    for k in ("years", "separate", "shared"):
        e = j[j.kind == k]
        ax.scatter(e.R2.clip(*lim), e.f.clip(*lim), s=58, color=ROLE[k], edgecolors=INK, lw=0.6, zorder=3, label=KEY[k])
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    clean_axis(ax, xlabel="$\\it{R}^2$, mean response + local records", ylabel="$\\it{R}^2$, forest + local records")
    for f in (ax.set_xticks, ax.set_yticks):
        f([-0.4, 0, 0.4, 0.8])


def combined():
    fig = publication_figure((17.5, 17.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.72, 1], left=0.03, right=0.985, top=0.985, bottom=0.02, hspace=0.09)
    t = gs[0].subgridspec(1, 2, width_ratios=[1, 1.06], wspace=0.06)
    b = gs[1].subgridspec(1, 2, width_ratios=[1.85, 1], wspace=0.09)
    r = b[1].subgridspec(2, 1, hspace=0.14)
    for cell, k, f in ((t[0], "a", draw_a), (t[1], "b", draw_b), (b[0], "c", draw_c), (r[0], "d", draw_d), (r[1], "e", draw_e)):
        draw_panel(fig, cell, k, f)
    return save(fig, FOLDER, STEM)


if __name__ == "__main__":
    print({k: v for k, v in combined().items() if k != "alignment"})
