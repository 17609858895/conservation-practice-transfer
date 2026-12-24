"""Fig. 5 | Prediction intervals, confident calls and the design of local trials.

a  coverage of the prediction intervals        b  standard deviation of prediction relative to no local record
c  records whose 80% interval excludes zero, and how often the predicted direction is right
d  reliability of a trial mean against the number of site-years, four designs
e  site-years needed for a reliability of 0.7
Run: python scripts/fig5.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import FIG, INDICATORS, LABEL, RES, SEED  # noqa: E402
from figkit import (GOLD, INK, MUTED, PGREEN, ROLE, ROSE, TEAL, VIOLET, clean_axis, draw_panel, outside_legend,  # noqa: E402
                    publication_figure, save, setup, strip)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

setup()
STEM, FOLDER = "Fig5_intervals_and_design", FIG / "Fig5_intervals_and_design"
M = pd.read_csv(RES / "ladder_metrics.csv")
M = M[M.tag == "mean"]
V = pd.read_csv(RES / "variance_components.csv").set_index("indicator").reindex(INDICATORS)
B = pd.read_csv(RES / "variance_boot.csv")
TIERS = [("every", "prior", "No\nrecord", "none"), ("years", "years", "Other\nsite-years", "years"),
         ("pair", "blocks", "Other\ncontrol", "separate"), ("pair", "arms", "Same\ncontrol", "shared")]
DESIGN = [(1, 1, "1 control, 1 treatment", VIOLET), (1, 4, "1 control, 4 treatments", ROSE), (2, 1, "2 controls, 1 treatment each", GOLD),
          (4, 1, "4 controls, 1 treatment each", TEAL)]


def col(p, t, c):
    return M[(M.panel == p) & (M.tier == t)].set_index("indicator")[c].reindex(INDICATORS)


def xlab(ax):
    ax.set_xticks(range(len(TIERS)))
    ax.set_xticklabels([l for _, _, l, _ in TIERS])


def draw_a(fig, ss):
    ax = fig.add_subplot(ss)
    rng = np.random.default_rng(SEED)
    for q in (80, 90):
        ax.axhline(q, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=1)
    for j, (p, t, _, k) in enumerate(TIERS):
        for q, mk in ((80, "o"), (90, "s")):
            v = 100 * col(p, t, f"cov_norm{q}").dropna().to_numpy()
            ax.scatter(j + (0.17 if q == 90 else -0.17) + rng.uniform(-0.1, 0.1, len(v)), v, s=46, marker=mk, color=ROLE[k], edgecolors=INK, lw=0.6, zorder=3)
            ax.plot(np.array([-0.15, 0.15]) + j + (0.17 if q == 90 else -0.17), [np.median(v)] * 2, color=INK, lw=2.2, zorder=4)
    ax.set_ylim(59, 101)
    ax.set_xlim(-0.5, 3.5)
    clean_axis(ax, ylabel="Interval coverage (%)", x=False)
    ax.set_yticks([60, 70, 80, 90, 100])
    xlab(ax)


def draw_b(fig, ss):
    ax = fig.add_subplot(ss)
    cols = [col("every", "prior", "sd_pred") * 0 + 1]
    for p, t, _, _ in TIERS[1:]:
        cols.append(col(p, t, "sd_pred") / col(p, "prior", "sd_pred"))
    strip(ax, [100 * c for c in cols], [ROLE[k] for *_, k in TIERS], np.random.default_rng(SEED))
    ax.set_ylim(30, 105)
    clean_axis(ax, ylabel="Prediction s.d. (% of no record)", x=False)
    ax.set_yticks([40, 60, 80, 100])
    xlab(ax)


def draw_c(fig, ss):
    g = ss.subgridspec(2, 1, hspace=0.12)
    rng = np.random.default_rng(SEED)
    ax, bx = fig.add_subplot(g[0]), fig.add_subplot(g[1])
    strip(ax, [100 * col(p, t, "called") for p, t, *_ in TIERS], [ROLE[k] for *_, k in TIERS], rng)
    ax.set_ylim(-3, 62)
    clean_axis(ax, ylabel="Interval\nexcludes zero (%)", x=False)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_xticklabels([])
    strip(bx, [100 * col(p, t, "called_right") for p, t, *_ in TIERS], [ROLE[k] for *_, k in TIERS], rng)
    bx.set_ylim(55, 103)
    clean_axis(bx, ylabel="Direction\nright (%)", x=False)
    bx.set_yticks([60, 80, 100])
    xlab(bx)


def reliability(v, k, c, a):
    return v["study"] / (v["study"] + v["site-year"] / k + v["control group"] / (k * c) + v["treatment"] / (k * c * a))


def draw_d(fig, ss):
    ax = fig.add_subplot(ss)
    k = np.arange(1, 11)
    for c, a, lab, colour in DESIGN:
        r = np.array([[reliability(v, n, c, a) for n in k] for _, v in V.iterrows()])
        ax.plot(k, np.median(r, 0), color=colour, lw=2.2, marker="o", ms=7.5, mec=INK, mew=0.6, label=lab, zorder=3)
    ax.axhline(0.7, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.set_xlim(0.6, 10.4)
    ax.set_ylim(0.2, 1.0)
    clean_axis(ax, xlabel="Years of the trial", ylabel="Reliability of the trial mean")
    ax.set_xticks([1, 2, 4, 6, 8, 10])
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(loc="lower right", handlelength=1.4, handletextpad=0.4, labelspacing=0.3, borderaxespad=0.1)


def years_needed(v, c, a, r=0.7):
    return r / (1 - r) * (v["site-year"] + v["control group"] / c + v["treatment"] / (c * a)) / v["study"]


def draw_e(fig, ss):
    ax = fig.add_subplot(ss)
    y = np.arange(len(INDICATORS))
    a, b, m = years_needed(V, 1, 1), years_needed(V, 4, 1), years_needed(V, 1, 4)
    top = 40
    ax.hlines(y, b.clip(upper=top), a.clip(upper=top), color=MUTED, lw=1.2, zorder=2)
    ax.scatter(a.clip(upper=top), y, s=78, color=VIOLET, edgecolors=INK, lw=0.7, zorder=3, label="1 control, 1 treatment")
    ax.scatter(m.clip(upper=top), y, s=78, color=ROSE, edgecolors=INK, lw=0.7, zorder=3, label="1 control, 4 treatments")
    ax.scatter(b.clip(upper=top), y, s=78, color=TEAL, edgecolors=INK, lw=0.7, zorder=3, label="4 controls, 1 treatment each")
    ax.set_xscale("log")
    ax.set_xlim(0.6, 45)
    ax.set_ylim(len(y) - 0.4, -0.6)
    clean_axis(ax, xlabel="Years for a reliability of 0.7", x=False, y=False)
    ax.set_xticks([1, 2, 4, 8, 16, 32])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32"])
    ax.minorticks_off()
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[i] for i in INDICATORS])
    outside_legend(ax, above=True, pad_pt=6, ncol=2, columnspacing=0.8, handletextpad=0.1)


def combined():
    fig = publication_figure((17.5, 13.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.12], left=0.03, right=0.985, top=0.985, bottom=0.02, hspace=0.10)
    t, b = gs[0].subgridspec(1, 3, wspace=0.11), gs[1].subgridspec(1, 2, width_ratios=[1, 1.12], wspace=0.09)
    for cell, k, f in ((t[0], "a", draw_a), (t[1], "b", draw_b), (t[2], "c", draw_c), (b[0], "d", draw_d), (b[1], "e", draw_e)):
        draw_panel(fig, cell, k, f)
    return save(fig, FOLDER, STEM)


if __name__ == "__main__":
    out = pd.DataFrame({"one_control": years_needed(V, 1, 1), "one_control_four_treatments": years_needed(V, 1, 4),
                        "two_controls": years_needed(V, 2, 1), "four_controls": years_needed(V, 4, 1)})
    q = B.set_index("indicator")
    out["one_control_lo"], out["one_control_hi"] = (years_needed(q, 1, 1).groupby(level=0).quantile(z).reindex(INDICATORS) for z in (.1, .9))
    out.to_csv(RES / "design_siteyears_needed.csv")
    print(out.round(1).to_string(), out.median().round(1).to_dict())
    print({k: v for k, v in combined().items() if k != "alignment"})
