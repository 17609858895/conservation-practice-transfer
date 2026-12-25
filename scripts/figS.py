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
from figkit import (BLUE, GOLD, INK, MAUVE, MUTED, PGREEN, ROLE, ROSE, TEAL, VIOLET, arrow, clean_axis, draw_panel, outside_legend,  # noqa: E402
                    print_figure, print_grid, print_setup, rounded_box, save, strip, zero_line)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

print_setup()
CMAP = LinearSegmentedColormap.from_list("d", [BLUE, "#FFFFFF", ROSE])
UNITS = ["record", "control group", "site-year", "study"]
BAR = dict(height=0.66, edgecolor=INK, lw=0.45)
DOT = dict(edgecolors=INK, lw=0.45, zorder=3)
KEY = dict(above=True, pad_pt=3, ncol=1, labelspacing=0.2, handlelength=1.0, handletextpad=0.35)


def fmt(v):
    return "–" if not np.isfinite(v) else f"{v:.2f}".replace("-0.00", "0.00").replace("-", "−")


def heat(ax, Z, x, rows, cols, vmax=0.7, below=None):
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            v = Z[i, j]
            c = "#EEF0F2" if not np.isfinite(v) else CMAP(np.clip((v + vmax) / (2 * vmax), 0, 1))
            ax.add_patch(Rectangle((x[j] - 0.5, i - 0.5), 1, 1, facecolor=c, edgecolor="white", lw=1.0, gid="palette_blend"))
            ax.text(x[j], i + 0.04, f"< −{below:g}" if below and np.isfinite(v) and v < -below else fmt(v), ha="center", va="center", fontsize=8)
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
    ax.plot([x0 - 0.44, x1 + 0.44], [-0.68] * 2, color=INK, lw=0.7, clip_on=False)
    ax.text((x0 + x1) / 2, -0.84, t, ha="center", va="bottom", fontsize=8)


def rows_axis(ax, y, names=None):
    ax.set_yticks(y)
    ax.set_ylim(len(y) - 0.4, -0.6)
    ax.set_yticklabels(names if names is not None else [])


def aligned(fig, widths, draws):
    """Panels in one registered block, so that their rows stay on one line."""
    def block(f, ss):
        g = ss.subgridspec(1, len(widths), width_ratios=widths, wspace=0.13)
        extra = []
        for k, d in enumerate(draws):
            before = set(f.axes)
            d(f, g[k])
            if k:
                extra.append(("abc"[k], [x for x in f.axes if x not in before], "a"))
        f._extra_letters = extra
    draw_panel(fig, print_grid(fig, [1])[0], "a", block)


def S1():
    F = pd.read_csv(RES / "data_flow.csv")
    Q = pd.read_csv(RES / "quantity_classes.csv")
    text = ["Rows of the second release", "Control–treatment pairs with positive means", "Measured quantity matches one of 15 indicators",
            "Response ratio within the plausible range", "Duplicate studies joined, repeats removed"]

    def a(fig, ss):
        """Coordinates are points at printed size."""
        ax = fig.add_subplot(ss)
        ax.set_gid("fixed_aspect")
        ax.set_xlim(0, 401)
        ax.set_ylim(0, 136)
        ax.set_aspect("equal")
        ax.axis("off")
        cols = (("First release", "dev", 262), ("Added studies", "added", 350))
        for t, _, x in cols:
            ax.text(x, 130, t, ha="center", va="center", fontsize=8)
        for i, (t, r) in enumerate(zip(text, F.itertuples())):
            y = 107 - 26.5 * i
            rounded_box(ax, (0.5, y), 400, 16, "", [PGREEN, "white", "white", "white", TEAL][i], radius=3, lw=0.7)
            ax.text(8, y + 7.6, t, ha="left", va="center", fontsize=8, zorder=5)
            for _, k, x in cols:
                ax.text(x, y + 7.6, f"{getattr(r, k):,} ({getattr(r, k + '_studies')} studies)", ha="center", va="center", fontsize=8, zorder=5)
            if i < 4:
                arrow(ax, (200, y - 0.6), (200, y - 9.8), lw=0.8, mutation=7)

    def b(fig, ss):
        ax = fig.add_subplot(ss)
        p = Q.assign(kept=Q.indicator != "(excluded)").groupby(["group", "kept"]).n.sum().unstack(fill_value=0)
        order = ["Yield", "Biomass", "SOC", "N", "P", "K", "pH", "BD", "Aggregation", "SWC", "MBC", "Erosion", "Runoff", "Leaching"]
        nm = {**LABEL, "N": "Soil N", "P": "Soil P", "K": "Soil K", "Leaching": "Leaching"}
        p = p.reindex(order)
        y = np.arange(len(p))
        s = 100 * p[False] / p.sum(axis=1)
        ax.barh(y, s, color=GOLD, **BAR)
        for i, (v, n) in enumerate(zip(s, p[False])):
            ax.text(v + 0.5, i + 0.03, f"{n:,}", va="center", ha="left", fontsize=8)
        rows_axis(ax, y, [nm[i] for i in p.index])
        ax.set_xlim(0, 43)
        clean_axis(ax, xlabel="Pairs that measure another quantity (%)", y=False)
        ax.set_xticks([0, 10, 20, 30, 40])
    fig = print_figure(114)
    gs = print_grid(fig, [136, 170])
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
        for k, dy, c, lab in (("sy1", -0.26, TEAL, "Other site-years"), ("cg1", 0, PGREEN, "Other control in the site-year"), ("arm", 0.26, ROSE, "Same control")):
            ax.barh(y + dy, 100 * T[k], height=0.26, color=c, edgecolor=INK, lw=0.4, label=lab)
        rows_axis(ax, y, [LABEL[i] for i in T.indicator])
        ax.set_xlim(0, 100)
        clean_axis(ax, xlabel="Records with further\nrecords (%)", y=False)
        ax.set_xticks([0, 25, 50, 75, 100])
        outside_legend(ax, **KEY)

    def b(fig, ss):
        ax = fig.add_subplot(ss)
        for k, c, lab in (("cg", PGREEN, "Control groups"), ("arms", ROSE, "Treatments")):
            ax.scatter(T[k], y, s=27, color=c, label=lab, **DOT)
        rows_axis(ax, y)
        ax.set_xlim(0.8, 5.8)
        clean_axis(ax, xlabel="Mean number", y=False)
        ax.set_xticks([1, 2, 3, 4, 5])
        outside_legend(ax, **{**KEY, "handletextpad": 0.1})

    def c(fig, ss):
        ax = fig.add_subplot(ss)
        ax.barh(y, 100 * T.top, color=BLUE, **BAR)
        rows_axis(ax, y)
        ax.set_xlim(0, 60)
        clean_axis(ax, xlabel="Records in the largest\n10% of studies (%)", y=False)
        ax.set_xticks([0, 20, 40, 60])
    fig = print_figure(94)
    aligned(fig, [1.4, 1, 0.9], (a, b, c))
    return save(fig, FIG / "FigS2_structure", "FigS2_structure")


def S3():
    B = pd.read_csv(RES / "holdout_benchmark.csv")
    order = B[B.unit == "record"].groupby("algorithm").R2.mean().sort_values(ascending=False).index
    Z = np.column_stack([B[(B.indicator == i) & (B.unit == u)].set_index("algorithm").R2.reindex(order) for i in ("Yield", "SOC", "SWC") for u in UNITS])
    x = np.concatenate([np.arange(4) + 4.25 * k for k in range(3)])

    def a(fig, ss):
        ax = fig.add_subplot(ss)
        heat(ax, Z, x, list(order), ["Record", "Control group", "Site-year", "Study"] * 3, below=1)
        for t in ax.get_xticklabels():
            t.set(rotation=40, ha="right", rotation_mode="anchor")
        for k, i in enumerate(("Yield", "SOC", "SWC")):
            bracket(ax, x[4 * k], x[4 * k + 3], LABEL[i])
    fig = print_figure(104)
    draw_panel(fig, print_grid(fig, [1])[0], "a", a)
    return save(fig, FIG / "FigS3_algorithms", "FigS3_algorithms")


def S4():
    S = pd.read_csv(RES / "ladder_summary.csv")
    P = [("mean", "Mean response", MAUVE, "o"), ("regression", "Meta-regression", GOLD, "s"), ("forest", "Random forest", BLUE, "^"), ("lightgbm", "LightGBM", TEAL, "D")]

    def panel(name, tiers, heads, first):
        def f(fig, ss):
            ax = fig.add_subplot(ss)
            zero_line(ax)
            for k, (t, lab, c, mk) in enumerate(P):
                d = S[(S.tag == t) & (S.panel == name)].set_index("tier").reindex([x for x, _ in tiers])
                xs = np.arange(len(tiers)) + 0.2 * (k - 1.5)
                ax.vlines(xs, d.lo, d.hi, color=INK, lw=0.7, zorder=2)
                ax.scatter(xs, d.median_R2, s=21 if mk == "D" else 25, marker=mk, color=c, label=lab, **DOT)
            for x, t in heads:
                ax.text(x, 0.79, t, ha="center", va="center", fontsize=8)
            ax.set_xlim(-0.5, len(tiers) - 0.5)
            ax.set_ylim(-0.25, 0.85)
            clean_axis(ax, ylabel="Median $\\it{R}$² in withheld studies" if first else None, x=False)
            ax.set_xticks(range(len(tiers)))
            ax.set_xticklabels([l for _, l in tiers])
            ax.set_yticks([-0.2, 0, 0.2, 0.4, 0.6])
            if first:
                ax.legend(loc="upper left", bbox_to_anchor=(0, 0.9), handletextpad=0.1, labelspacing=0.2, borderaxespad=0.1)
            else:
                ax.tick_params(labelleft=False)
        return f
    fig = print_figure(66)
    gs = print_grid(fig, [1])[0].subgridspec(1, 2, width_ratios=[1, 1.02], wspace=0.05)
    draw_panel(fig, gs[0], "a", panel("years", [("prior", "No\nrecord"), ("year1", "One\nsite-year"), ("past", "Earlier\nyears"), ("years", "All\nsite-years")],
                                      [(2, "Other site-years")], True))
    draw_panel(fig, gs[1], "b", panel("pair", [("prior", "No\nrecord"), ("block1", "One\nrecord"), ("blocks", "All\nrecords"), ("arm1", "One\nrecord"), ("arms", "All\nrecords")],
                                      [(1.5, "Other control"), (3.5, "Same control")], False))
    return save(fig, FIG / "FigS4_predictors", "FigS4_predictors")


def S5():
    C = pd.read_csv(RES / "check_control.csv").set_index("indicator").reindex(INDICATORS)
    y = np.arange(len(C))
    tot = C[["arm", "control_group", "site_year", "study"]].sum(axis=1)

    def a(fig, ss):
        ax = fig.add_subplot(ss)
        k = C.studies_sd >= 5
        ax.barh(y, 100 * C.control_group / tot, color=PGREEN, label="Between control groups", **BAR)
        ax.scatter((100 * C.control_sampling_mean / tot)[k], y[k], s=26, color=ROSE, label="Sampling variance", **DOT)
        rows_axis(ax, y, [LABEL[i] for i in C.index])
        ax.set_xlim(0, 50)
        clean_axis(ax, xlabel="Share of variance (%)", y=False)
        ax.set_xticks([0, 20, 40])
        outside_legend(ax, **KEY)

    def b(fig, ss):
        ax = fig.add_subplot(ss)
        T = C.total_with_layer
        ax.barh(y, 100 * C.layer / T, color=GOLD, label="Between soil layers", **BAR)
        ax.barh(y, 100 * C.control_same_layer / T, left=100 * C.layer / T, color=PGREEN, label="Controls in one layer", **BAR)
        rows_axis(ax, y)
        ax.set_xlim(0, 60)
        clean_axis(ax, xlabel="Share of variance (%)", y=False)
        ax.set_xticks([0, 20, 40, 60])
        outside_legend(ax, **KEY)

    D = pd.read_csv(RES / "shared_control_error.csv").set_index("indicator").reindex(INDICATORS)

    def c(fig, ss):
        ax = fig.add_subplot(ss)
        k = D.gain_measured.notna().to_numpy()
        ax.hlines(y[k], D.gain_error_free[k], D.gain_measured[k], color=MUTED, lw=0.7, zorder=1)
        ax.scatter(D.gain_measured[k], y[k], s=26, color=ROLE["shared"], label="Measured response", **DOT)
        ax.scatter(D.gain_error_free[k], y[k], s=26, color="white", label="Without control error", **DOT)
        rows_axis(ax, y)
        ax.set_xlim(-0.03, 0.54)
        clean_axis(ax, xlabel="Expected gain in $\\it{R}$²", y=False)
        ax.set_xticks([0, 0.2, 0.4])
        outside_legend(ax, **{**KEY, "handletextpad": 0.1})
    fig = print_figure(80)
    aligned(fig, [1, 1, 1], (a, b, c))
    return save(fig, FIG / "FigS5_control_variance", "FigS5_control_variance")


def S6():
    R = pd.read_csv(RES / "sensitivity.csv")
    D = [("all", "All records", BLUE), ("no agroforestry", "Without agroforestry", TEAL), ("cover crops only", "Cover crops only", GOLD), ("repeats kept", "Repeats kept", VIOLET)]

    def a(fig, ss):
        """Left column, random forest; right column, mean response with local records."""
        g = ss.subgridspec(2, 2, wspace=0.05, hspace=0.24)
        rng = np.random.default_rng(SEED)
        for (r0, c0), (pr, pa, t, lab) in zip(((0, 0), (1, 0), (0, 1), (1, 1)),
                                              (("forest alone", "holdout", "record", "Random forest, records withheld"), ("forest alone", "holdout", "study", "Random forest, studies withheld"),
                                               ("mean", "years", "years", "Mean response, other site-years"), ("mean", "pair", "arms", "Mean response, same control"))):
            ax = fig.add_subplot(g[r0, c0])
            zero_line(ax, False)
            r = R[(R.prior == pr) & (R.panel == pa) & (R.tier == t)]
            strip(ax, [r.R2[r.data == d] for d, *_ in D], [c for *_, c in D], rng, size=19, horizontal=True)
            ax.set_xlim(-0.66, 0.76)
            clean_axis(ax, xlabel="$\\it{R}$²" if r0 else None, y=False)
            ax.set_xticks([-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6])
            ax.set_yticks(range(4))
            ax.set_yticklabels([l for _, l, _ in D] if c0 == 0 else [])
            ax.tick_params(labelbottom=r0 == 1)
            ax.set_title(lab, fontsize=8, pad=3)
    fig = print_figure(82)
    draw_panel(fig, print_grid(fig, [1])[0], "a", a)
    return save(fig, FIG / "FigS6_subsets", "FigS6_subsets")


def S7():
    X = pd.read_csv(RES / "external_metrics.csv")
    X = X[X.tag == "external_mean"]
    IND = [i for i in INDICATORS if i in set(X.indicator)]
    cols = [("every", "prior", "No\nrecord"), ("years", "prior", "No\nrecord"), ("years", "year1", "One\nsite-year"), ("years", "past", "Earlier\nyears"), ("years", "years", "All\nsite-years"),
            ("pair", "prior", "No\nrecord"), ("pair", "block1", "One\nrecord"), ("pair", "blocks", "All\nrecords"), ("pair", "arm1", "One\nrecord"), ("pair", "arms", "All\nrecords")]
    T = X.set_index(["panel", "tier", "indicator"]).R2
    Z = np.array([[T.get((p, t, i), np.nan) for p, t, _ in cols] for i in IND])
    x = np.r_[0, 1.25 + np.arange(4), 5.5 + np.arange(5)]

    def a(fig, ss):
        ax = fig.add_subplot(ss)
        heat(ax, Z, x, [LABEL[i] for i in IND], [c for *_, c in cols], below=1)
        bracket(ax, x[0], x[0], "All records")
        bracket(ax, x[2], x[4], "Other site-years")
        bracket(ax, x[6], x[7], "Other control")
        bracket(ax, x[8], x[9], "Same control")
    fig = print_figure(56)
    draw_panel(fig, print_grid(fig, [1])[0], "a", a)
    return save(fig, FIG / "FigS7_added_studies", "FigS7_added_studies")


if __name__ == "__main__":
    for k in sys.argv[1:] or ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]:
        print(k, {a: b for a, b in globals()[k]().items() if a != "alignment"})
