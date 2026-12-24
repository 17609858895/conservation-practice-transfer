"""Supplementary figures.

S1  from database records to response ratios        S2  size of studies, site-years and control groups
S3  20 algorithms under four held-out units          S4  local records added to four predictions for unseen studies
S5  control-group variance and sampling error        S6  subsets of practices and repeated entries
S7  R2 per indicator in the added studies
Run: python scripts/figS.py [S1 S2 ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import FIG, INDICATORS, LABEL, PROC, RES, SEED  # noqa: E402
from figkit import (BLUE, GOLD, INK, MAUVE, MUTED, PGREEN, PINK, ROLE, ROSE, TEAL, VIOLET, arrow, clean_axis, draw_panel,  # noqa: E402
                    outside_legend, publication_figure, rounded_box, save, setup, strip, zero_line)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

setup()
CMAP = LinearSegmentedColormap.from_list("d", [BLUE, "#FFFFFF", ROSE])
UNITS = ["record", "control group", "site-year", "study"]
UL = ["Record", "Control\ngroup", "Site-year", "Study"]


def fmt(v):
    return "–" if not np.isfinite(v) else f"{v:.2f}".replace("-0.00", "0.00").replace("-", "−")


def heat(ax, Z, x, rows, cols, vmax=0.7, below=None):
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            v = Z[i, j]
            c = "#EEF0F2" if not np.isfinite(v) else CMAP(np.clip((v + vmax) / (2 * vmax), 0, 1))
            ax.add_patch(Rectangle((x[j] - 0.5, i - 0.5), 1, 1, facecolor=c, edgecolor="white", lw=1.6, gid="palette_blend"))
            ax.text(x[j], i, f"< −{below:g}" if below and np.isfinite(v) and v < -below else fmt(v), ha="center", va="center", fontsize=13)
    ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    ax.set_ylim(Z.shape[0] - 0.5, -0.5)
    clean_axis(ax, x=False, y=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.set_xticks(x)
    ax.set_xticklabels(cols)


def bracket(ax, x0, x1, t):
    ax.plot([x0 - 0.42, x1 + 0.42], [-0.68] * 2, color=INK, lw=1.1, clip_on=False)
    ax.text((x0 + x1) / 2, -0.82, t, ha="center", va="bottom", fontsize=13)


def aligned(fig, widths, draws):
    """Panels in one registered block, so that their rows stay on one line."""
    def block(f, ss):
        g = ss.subgridspec(1, len(widths), width_ratios=widths, wspace=0.10)
        extra = []
        for k, d in enumerate(draws):
            before = set(f.axes)
            d(f, g[k])
            if k:
                extra.append(("abc"[k], [x for x in f.axes if x not in before], "a"))
        f._extra_letters = extra
    draw_panel(fig, fig.add_gridspec(1, 1, left=0.03, right=0.985, top=0.985, bottom=0.02)[0], "a", block)


def S1():
    F = pd.read_csv(RES / "data_flow.csv")
    Q = pd.read_csv(RES / "quantity_classes.csv")
    text = ["Rows of the second release", "Control–treatment pairs with positive means", "Measured quantity matches one of 15 indicators",
            "Response ratio within the plausible range", "Duplicate studies joined, repeats removed"]

    def a(fig, ss):
        ax = fig.add_subplot(ss)
        ax.set_xlim(0, 10)
        ax.set_ylim(-0.2, 10.2)
        ax.axis("off")
        for i, (t, r) in enumerate(zip(text, F.itertuples())):
            y = 8.4 - 2.05 * i
            rounded_box(ax, (0.1, y), 9.8, 1.45, "", [PGREEN, "white", "white", "white", TEAL][i], radius=0.18)
            ax.text(5, y + 1.02, t, ha="center", va="center", fontsize=13, zorder=5)
            ax.text(5, y + 0.42, f"First release {r.dev:,} ({r.dev_studies} studies) · added {r.added:,} ({r.added_studies})", ha="center", va="center", fontsize=13, zorder=5)
            if i < 4:
                arrow(ax, (5, y - 0.03), (5, y - 0.57))

    def b(fig, ss):
        ax = fig.add_subplot(ss)
        p = Q.assign(kept=Q.indicator != "(excluded)").groupby(["group", "kept"]).n.sum().unstack(fill_value=0)
        order = ["Yield", "Biomass", "SOC", "N", "P", "K", "pH", "BD", "Aggregation", "SWC", "MBC", "Erosion", "Runoff", "Leaching"]
        nm = {**LABEL, "N": "Soil N", "P": "Soil P", "K": "Soil K", "Leaching": "Leaching"}
        p = p.reindex(order)
        y = np.arange(len(p))
        s = 100 * p[False] / p.sum(axis=1)
        ax.barh(y, s, color=GOLD, edgecolor=INK, lw=0.7, height=0.66)
        for i, (v, n) in enumerate(zip(s, p[False])):
            ax.text(v + 0.8, i, f"{n:,}", va="center", ha="left", fontsize=13)
        ax.set_yticks(y)
        ax.set_yticklabels([nm[i] for i in p.index])
        ax.set_ylim(len(y) - 0.4, -0.6)
        ax.set_xlim(0, 48)
        clean_axis(ax, xlabel="Pairs that measure another quantity (%)", y=False)
        ax.set_xticks([0, 10, 20, 30, 40])
    fig = publication_figure((16.5, 8.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], left=0.03, right=0.985, top=0.985, bottom=0.02, wspace=0.08)
    draw_panel(fig, gs[0], "a", a)
    draw_panel(fig, gs[1], "b", b)
    return save(fig, FIG / "FigS1_records", "FigS1_records")


def S2():
    A = pd.read_csv(PROC / "effects.csv", low_memory=False)
    A = A[A.part == "dev"]
    rows = []
    for i in INDICATORS:
        d = A[A.indicator == i]
        sy = d.groupby("cluster").siteyear.nunique()
        cg = d.groupby("siteyear").cgroup.nunique()
        rows.append(dict(indicator=i, sy1=(d.cluster.map(sy) > 1).mean(), cg1=(d.siteyear.map(cg) > 1).mean(), arm=(d.n_arms > 1).mean(),
                         per_study=d.groupby("cluster").size().median(), sy=sy.median(), cg=cg.mean(), arms=d.groupby("cgroup").size().mean(),
                         top=d.groupby("cluster").size().nlargest(max(1, round(0.1 * d.cluster.nunique()))).sum() / len(d)))
    T = pd.DataFrame(rows)
    T.to_csv(RES / "structure.csv", index=False)
    y = np.arange(len(T))

    def a(fig, ss):
        ax = fig.add_subplot(ss)
        for k, dy, c, lab in (("sy1", -0.26, TEAL, "Other site-years"), ("cg1", 0, PGREEN, "Another control in the site-year"), ("arm", 0.26, ROSE, "Another treatment on the control")):
            ax.barh(y + dy, 100 * T[k], height=0.26, color=c, edgecolor=INK, lw=0.6, label=lab)
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[i] for i in T.indicator])
        ax.set_ylim(len(y) - 0.4, -0.6)
        ax.set_xlim(0, 100)
        clean_axis(ax, xlabel="Records with further records of the same study (%)", y=False)
        outside_legend(ax, above=True, pad_pt=6, ncol=1, labelspacing=0.25, handlelength=1.0)

    def b(fig, ss):
        ax = fig.add_subplot(ss)
        for k, c, lab in (("cg", PGREEN, "Control groups per site-year"), ("arms", ROSE, "Treatments per control group")):
            ax.scatter(T[k], y, s=80, color=c, edgecolors=INK, lw=0.7, zorder=3, label=lab)
        ax.set_yticks(y)
        ax.set_ylim(len(y) - 0.4, -0.6)
        ax.set_xlim(0.8, 6)
        clean_axis(ax, xlabel="Mean number", y=False)
        ax.set_yticklabels([])
        outside_legend(ax, above=True, pad_pt=6, ncol=1, labelspacing=0.25, handletextpad=0.1)

    def c(fig, ss):
        ax = fig.add_subplot(ss)
        ax.barh(y, 100 * T.top, height=0.66, color=BLUE, edgecolor=INK, lw=0.7)
        ax.set_yticks(y)
        ax.set_ylim(len(y) - 0.4, -0.6)
        ax.set_xlim(0, 80)
        clean_axis(ax, xlabel="Records in the largest\n10% of studies (%)", y=False)
        ax.set_yticklabels([])
    fig = publication_figure((17, 9.6))
    aligned(fig, [1.5, 1, 0.9], (a, b, c))
    return save(fig, FIG / "FigS2_structure", "FigS2_structure")


def S3():
    B = pd.read_csv(RES / "holdout_benchmark.csv")
    order = B[B.unit == "record"].groupby("algorithm").R2.mean().sort_values(ascending=False).index
    Z = np.column_stack([B[(B.indicator == i) & (B.unit == u)].set_index("algorithm").R2.reindex(order) for i in ("Yield", "SOC", "SWC") for u in UNITS])
    x = np.concatenate([np.arange(4) + 4.35 * k for k in range(3)])

    def a(fig, ss):
        ax = fig.add_subplot(ss)
        heat(ax, Z, x, list(order), UL * 3, below=1)
        for k, i in enumerate(("Yield", "SOC", "SWC")):
            bracket(ax, x[4 * k], x[4 * k + 3], LABEL[i])
    fig = publication_figure((17, 12.4))
    draw_panel(fig, fig.add_gridspec(1, 1, left=0.03, right=0.985, top=0.985, bottom=0.02)[0], "a", a)
    return save(fig, FIG / "FigS3_algorithms", "FigS3_algorithms")


def S4():
    S = pd.read_csv(RES / "ladder_summary.csv")
    P = [("mean", "Mean response", MAUVE, "o"), ("regression", "Meta-regression", GOLD, "s"), ("forest", "Random forest", BLUE, "^"), ("lightgbm", "LightGBM", TEAL, "D")]

    def panel(name, tiers, first):
        def f(fig, ss):
            ax = fig.add_subplot(ss)
            zero_line(ax)
            for k, (t, lab, c, mk) in enumerate(P):
                d = S[(S.tag == t) & (S.panel == name)].set_index("tier").reindex([x for x, _ in tiers])
                xs = np.arange(len(tiers)) + 0.17 * (k - 1.5)
                ax.vlines(xs, d.lo, d.hi, color=INK, lw=1.2, zorder=2)
                ax.scatter(xs, d.median_R2, s=74, marker=mk, color=c, edgecolors=INK, lw=0.7, zorder=3, label=lab)
            ax.set_xlim(-0.5, len(tiers) - 0.5)
            ax.set_ylim(-0.3, 0.75)
            clean_axis(ax, ylabel="Median $\\it{R}^2$ in withheld studies" if first else None, x=False)
            ax.set_xticks(range(len(tiers)))
            ax.set_xticklabels([l for _, l in tiers])
            ax.set_yticks([-0.2, 0, 0.2, 0.4, 0.6])
            if first:
                ax.legend(loc="upper left", handletextpad=0.1, labelspacing=0.3, borderaxespad=0.1)
            else:
                ax.tick_params(labelleft=False)
        return f
    fig = publication_figure((17, 7.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.1], left=0.03, right=0.985, top=0.985, bottom=0.02, wspace=0.05)
    draw_panel(fig, gs[0], "a", panel("years", [("prior", "No\nrecord"), ("year1", "One other\nsite-year"), ("past", "Earlier\nyears"), ("years", "All other\nsite-years")], True))
    draw_panel(fig, gs[1], "b", panel("pair", [("prior", "No\nrecord"), ("block1", "One record,\nother control"), ("blocks", "All records,\nother control"),
                                               ("arm1", "One record,\nsame control"), ("arms", "All records,\nsame control")], False))
    return save(fig, FIG / "FigS4_predictors", "FigS4_predictors")


def S5():
    C = pd.read_csv(RES / "check_control.csv").set_index("indicator").reindex(INDICATORS)
    y = np.arange(len(C))
    tot = C[["arm", "control_group", "site_year", "study"]].sum(axis=1)

    def a(fig, ss):
        ax = fig.add_subplot(ss)
        k = C.studies_sd >= 5
        ax.barh(y, 100 * C.control_group / tot, height=0.66, color=PGREEN, edgecolor=INK, lw=0.7, label="Variance between control groups")
        ax.scatter((100 * C.control_sampling_mean / tot)[k], y[k], s=78, color=ROSE, edgecolors=INK, lw=0.7, zorder=3, label="Sampling variance of the control mean")
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[i] for i in C.index])
        ax.set_ylim(len(y) - 0.4, -0.6)
        ax.set_xlim(0, 50)
        clean_axis(ax, xlabel="Share of total variance (%)", y=False)
        outside_legend(ax, above=True, pad_pt=6, ncol=1, labelspacing=0.25, handletextpad=0.4)

    def b(fig, ss):
        ax = fig.add_subplot(ss)
        T = C.total_with_layer
        ax.barh(y, 100 * C.layer / T, height=0.66, color=GOLD, edgecolor=INK, lw=0.7, label="Between soil layers")
        ax.barh(y, 100 * C.control_same_layer / T, left=100 * C.layer / T, height=0.66, color=PGREEN, edgecolor=INK, lw=0.7, label="Between controls in one layer")
        ax.set_yticks(y)
        ax.set_yticklabels([])
        ax.set_ylim(len(y) - 0.4, -0.6)
        ax.set_xlim(0, 60)
        clean_axis(ax, xlabel="Share of total variance (%)", y=False)
        outside_legend(ax, above=True, pad_pt=6, ncol=1, labelspacing=0.25, handletextpad=0.4)

    D = pd.read_csv(RES / "shared_control_error.csv").set_index("indicator").reindex(INDICATORS)

    def c(fig, ss):
        ax = fig.add_subplot(ss)
        k = D.gain_measured.notna().to_numpy()
        ax.hlines(y[k], D.gain_error_free[k], D.gain_measured[k], color=INK, lw=1.2, zorder=1)
        ax.scatter(D.gain_measured[k], y[k], s=78, color=ROLE["shared"], edgecolors=INK, lw=0.7, zorder=3, label="Measured response")
        ax.scatter(D.gain_error_free[k], y[k], s=78, color="white", edgecolors=INK, lw=0.9, zorder=3, label="Response without control error")
        ax.set_yticks(y)
        ax.set_yticklabels([])
        ax.set_ylim(len(y) - 0.4, -0.6)
        ax.set_xlim(-0.03, 0.56)
        clean_axis(ax, xlabel="Expected gain in $\\it{R}^2$", y=False)
        ax.set_xticks([0, 0.2, 0.4])
        outside_legend(ax, above=True, pad_pt=6, ncol=1, labelspacing=0.25, handletextpad=0.4)
    fig = publication_figure((17.5, 8.6))
    aligned(fig, [1, 1, 0.9], (a, b, c))
    return save(fig, FIG / "FigS5_control_variance", "FigS5_control_variance")


def S6():
    R = pd.read_csv(RES / "sensitivity.csv")
    D = [("all", "All records", BLUE), ("no agroforestry", "Without agroforestry", TEAL), ("cover crops only", "Cover crops only", GOLD), ("repeats kept", "Repeats kept", VIOLET)]

    def a(fig, ss):
        g = ss.subgridspec(1, 4, wspace=0.10)
        rng = np.random.default_rng(SEED)
        for k, (pr, pa, t, lab) in enumerate((("forest alone", "holdout", "record", "Records withheld"), ("forest alone", "holdout", "study", "Studies withheld"),
                                              ("mean", "years", "years", "Other site-years"), ("mean", "pair", "arms", "Same control"))):
            ax = fig.add_subplot(g[k])
            zero_line(ax)
            r = R[(R.prior == pr) & (R.panel == pa) & (R.tier == t)]
            strip(ax, [r.R2[r.data == d].clip(lower=-0.58) for d, *_ in D], [c for *_, c in D], rng, size=46)
            ax.set_ylim(-0.62, 0.85)
            clean_axis(ax, ylabel="$\\it{R}^2$" if k == 0 else None, x=False)
            ax.set_yticks([-0.6, -0.3, 0, 0.3, 0.6])
            ax.set_xticks(range(4))
            ax.set_xticklabels([l for _, l, _ in D], rotation=40, ha="right", rotation_mode="anchor")
            ax.tick_params(labelleft=k == 0)
            ax.set_title(lab, fontsize=13, pad=6)
    fig = publication_figure((17, 7.4))
    draw_panel(fig, fig.add_gridspec(1, 1, left=0.03, right=0.985, top=0.985, bottom=0.02)[0], "a", a)
    return save(fig, FIG / "FigS6_subsets", "FigS6_subsets")


def S7():
    X = pd.read_csv(RES / "external_metrics.csv")
    X = X[X.tag == "external_mean"]
    IND = [i for i in INDICATORS if i in set(X.indicator)]
    cols = [("every", "prior", "No\nrecord"), ("years", "prior", "No\nrecord"), ("years", "year1", "One\nsite-year"), ("years", "past", "Earlier\nyears"), ("years", "years", "All\nsite-years"),
            ("pair", "prior", "No\nrecord"), ("pair", "block1", "One\nrecord"), ("pair", "blocks", "All\nrecords"), ("pair", "arm1", "One\nrecord"), ("pair", "arms", "All\nrecords")]
    T = X.set_index(["panel", "tier", "indicator"]).R2
    Z = np.array([[T.get((p, t, i), np.nan) for p, t, _ in cols] for i in IND])
    x = np.r_[0, 1.35 + np.arange(4), 5.7 + np.arange(5)]

    def a(fig, ss):
        ax = fig.add_subplot(ss)
        heat(ax, Z, x, [LABEL[i] for i in IND], [c for *_, c in cols], below=1)
        bracket(ax, x[0], x[0], "All records")
        bracket(ax, x[2], x[4], "Other site-years")
        bracket(ax, x[6], x[7], "Other control")
        bracket(ax, x[8], x[9], "Same control")
    fig = publication_figure((15.5, 7.0))
    draw_panel(fig, fig.add_gridspec(1, 1, left=0.03, right=0.985, top=0.985, bottom=0.02)[0], "a", a)
    return save(fig, FIG / "FigS7_added_studies", "FigS7_added_studies")


if __name__ == "__main__":
    for k in sys.argv[1:] or ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]:
        print(k, {a: b for a, b in globals()[k]().items() if a != "alignment"})
