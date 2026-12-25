"""Fig. 1 | Studies, responses and the nested structure of the records.

a  study map with three regional zooms        b  records per indicator
c  mean response                              d  variance shares
e  nesting of records, and the records of its own study that a new treatment can draw on
Run: python scripts/fig1.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import FIG, INDICATORS, LABEL, PROC, RES  # noqa: E402
from figkit import (BLUE, INK, MUTED, PGREEN, ROLE, ROSE, TEAL, basemap, clean_axis, draw_panel, map_proj, outside_legend,  # noqa: E402
                    print_figure, print_grid, print_setup, rounded_box, save, zoom_map)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

print_setup()
STEM, FOLDER = "Fig1_studies_and_structure", FIG / "Fig1_studies_and_structure"
A = pd.read_csv(PROC / "effects.csv", low_memory=False)
V = pd.read_csv(RES / "variance_components.csv").set_index("indicator").reindex(INDICATORS)
LABELS, Y = [LABEL[i] for i in INDICATORS], np.arange(len(INDICATORS))
PRACTICES = ["Cover crop", "Organic", "Residue return", "No/reduced tillage", "Agroforestry", "Other"]


def studies():
    d = A.dropna(subset=["Latitude", "Longitude"])
    s = d.groupby("cluster").agg(lat=("Latitude", "mean"), lon=("Longitude", "mean"), n=("lnRR", "size"), part=("part", "first"),
                                 practice=("Practice", lambda x: x.value_counts().index[0]))
    s["x"], s["y"] = map_proj(s.lon, s.lat)
    return s.sort_values("n", ascending=False)


def means():
    return pd.read_csv(RES / "mean_response.csv")


ST, MU = studies(), means()


def points(ax, scale=1.0):
    for pr in PRACTICES:
        for part, mk in (("dev", "o"), ("added", "^")):
            s = ST[(ST.practice == pr) & (ST.part == part)]
            ax.scatter(s.x, s.y, s=(3.2 + 1.25 * np.sqrt(s.n)) * scale * (1.15 if mk == "^" else 1), color=ROLE[pr], marker=mk,
                       edgecolors=INK, linewidths=0.3, zorder=4, alpha=0.92)


def draw_a(fig, ss):
    g = ss.subgridspec(1, 2, width_ratios=[4.7, 1], wspace=0.05)
    ax = fig.add_subplot(g[0])
    basemap(ax)
    points(ax, 1.1)
    zoom = g[1].subgridspec(3, 1, hspace=0.32)
    for k, (name, ext) in enumerate([("North America", (-104, -70, 28, 49)), ("Tropical Africa", (-16, 42, -19, 15)),
                                     ("East Asia", (99, 126, 21, 44))]):
        z = fig.add_subplot(zoom[k])
        x0, x1, y0, y1 = zoom_map(z, ext)
        points(z, 1.4)
        z.text(0, 1.02, name, transform=z.transAxes, ha="left", va="bottom", fontsize=8)
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=MUTED, lw=0.6, zorder=5)
    style = dict(handletextpad=0.1, labelspacing=0.22, borderaxespad=0, handlelength=1.4)
    h = [Line2D([], [], marker="o", ls="", ms=4.6, mfc=ROLE[p], mec=INK, mew=0.4, label=p) for p in PRACTICES]
    ax.add_artist(ax.legend(handles=h, loc="lower left", bbox_to_anchor=(-0.01, 0.0), **style))
    n = ST.part.value_counts()
    h = [Line2D([], [], marker=m, ls="", ms=4.6, mfc="white", mec=INK, mew=0.5, label=f"{t} ({n[p]})")
         for m, p, t in (("o", "dev", "First-release studies"), ("^", "added", "Added studies"))]
    ax.legend(handles=h, loc="lower right", bbox_to_anchor=(0.85, 0.0), **style)


def rows_axis(ax, names):
    ax.set_yticks(Y)
    ax.set_yticklabels(LABELS)
    ax.set_ylim(len(Y) - 0.4, -0.6)
    ax.tick_params(labelleft=names)


def draw_bcd(fig, ss):
    g = ss.subgridspec(1, 3, width_ratios=[1, 1.05, 1.25], wspace=0.13)
    a, b, c = (fig.add_subplot(g[i]) for i in range(3))
    bar = dict(edgecolor=INK, lw=0.45, height=0.66)
    key = dict(above=True, pad_pt=3, columnspacing=0.8, handlelength=1.0, handletextpad=0.35, labelspacing=0.2)
    n = A.groupby(["indicator", "part"]).size().unstack(fill_value=0).reindex(INDICATORS)
    a.barh(Y, n.dev, color=ROLE["dev"], label="First release", **bar)
    a.barh(Y, n.added, left=n.dev, color=ROLE["added"], label="Added studies", **bar)
    rows_axis(a, True)
    a.set_xlim(0, 3600)
    clean_axis(a, xlabel="Records", y=False, n=4)
    a.set_xticks([0, 1500, 3000])
    a.set_xticklabels(["0", "1,500", "3,000"])
    outside_legend(a, ncol=1, **key)

    pct = lambda v: 100 * (np.exp(v) - 1)  # noqa: E731
    b.axvline(0, color=INK, lw=0.6, ls=(0, (4, 3)), zorder=1)
    for part, dy in (("dev", -0.17), ("added", 0.17)):
        m = MU[MU.part == part].set_index("indicator").reindex(INDICATORS)
        lo, hi = pct(m["mean"] - 1.96 * m.se), pct(m["mean"] + 1.96 * m.se)
        b.hlines(Y + dy, lo, hi, color=INK, lw=0.65, zorder=2)
        b.scatter(pct(m["mean"]), Y + dy, s=17, color=ROLE[part], edgecolors=INK, lw=0.45, zorder=3, marker="o" if part == "dev" else "^",
                  label="First release" if part == "dev" else "Added studies")
    b.set_xlim(-88, 48)
    clean_axis(b, xlabel="Mean response (%)", y=False, n=4)
    rows_axis(b, False)
    b.set_xticks([-80, -40, 0, 40])
    outside_legend(b, ncol=1, **{**key, "handletextpad": 0.1})

    left = np.zeros(len(Y))
    for k, lab in (("study", "Study"), ("site-year", "Site-year"), ("control group", "Control group"), ("treatment", "Treatment")):
        c.barh(Y, V[k], left=left, color=ROLE[k], label=lab, **bar)
        left += V[k].to_numpy()
    c.set_xlim(0, 1.0001)
    clean_axis(c, xlabel="Share of variance", y=False, n=3)
    rows_axis(c, False)
    c.set_xticks([0, 0.5, 1])
    c.set_xticklabels(["0", "0.5", "1"])
    outside_legend(c, ncol=2, **key)
    fig._extra_letters = getattr(fig, "_extra_letters", []) + [("c", [b], "b"), ("d", [c], "b")]


def plot_box(ax, x, y, w, h, face, text, lw=0.6):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=INK, lw=lw, zorder=4))
    ax.text(x + w / 2, y + h / 2 - 0.4, text, ha="center", va="center", fontsize=8, zorder=5)


def draw_e(fig, ss):
    """A study with two site-years; one plot is the target, the others are coloured by what they share with it.

    Coordinates are points at printed size."""
    ax = fig.add_subplot(ss)
    ax.set_gid("fixed_aspect")
    ax.set_xlim(0, 401)
    ax.set_ylim(0, 130)
    ax.set_aspect("equal")
    ax.axis("off")
    grey, w, h, gap = "#D9DCE0", 54, 17, 5
    box = dict(radius=3, lw=0.7)
    rounded_box(ax, (0.4, 38), 400.2, 91.6, "", "white", **box)
    ax.text(7, 121.5, "One study", ha="left", va="center", fontsize=8)
    rounded_box(ax, (6, 43), 246, 71, "", "#EEF0F2", **box)               # site-year of the target, two control groups
    ax.text(12, 107, "Site-year of the target", ha="left", va="center", fontsize=8)
    rounded_box(ax, (260, 43), 135, 71, "", "#EEF0F2", **box)
    ax.text(266, 107, "Other site-year", ha="left", va="center", fontsize=8)
    for y0, lab, tr in ((75.5, "Control A", (("Target", "white"), ("Treatment", ROLE["shared"]), ("Treatment", ROLE["shared"]))),
                        (47.5, "Control B", (("Treatment", ROLE["separate"]),) * 3)):
        ax.add_patch(Rectangle((11, y0), 236, h + 8, facecolor="white", edgecolor=MUTED, lw=0.6, zorder=3.5))
        plot_box(ax, 16, y0 + 4, 49, h, grey, lab)
        for j, (t, f) in enumerate(tr):
            plot_box(ax, 70 + (w + gap) * j, y0 + 4, w, h, f, t, lw=1.3 if t == "Target" else 0.6)
    ax.add_patch(Rectangle((265, 47.5), 125, 53, facecolor="white", edgecolor=MUTED, lw=0.6, zorder=3.5))
    plot_box(ax, 271, 77.5, w, h, grey, "Control")
    for x, y in ((330, 77.5), (271, 53.5), (330, 53.5)):
        plot_box(ax, x, y, w, h, ROLE["years"], "Treatment")
    ax.text(0, 29, "Records available for the target", ha="left", va="center", fontsize=8)
    items = [(BLUE, "No record of the study", "(study withheld)", 0), (TEAL, "Other site-years", "(site-year withheld)", 99),
             (PGREEN, "Same site-year, other control", "(control group withheld)", 189), (ROSE, "Same control", "(record withheld)", 325)]
    for c, t, u, x in items:
        ax.add_patch(Rectangle((x + 0.4, 6), 9, 9, facecolor=c, edgecolor=INK, lw=0.6))
        ax.text(x + 14, 15.6, t, ha="left", va="center", fontsize=8)
        ax.text(x + 14, 5.0, u, ha="left", va="center", fontsize=8)


def combined():
    fig = print_figure(175)
    gs = print_grid(fig, [142, 206, 130], hspace_pt=8)
    draw_panel(fig, gs[0], "a", draw_a)
    draw_panel(fig, gs[1], "b", draw_bcd)
    draw_panel(fig, gs[2], "e", draw_e)
    return save(fig, FOLDER, STEM)


if __name__ == "__main__":
    print({k: v for k, v in combined().items() if k != "alignment"})
