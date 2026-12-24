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
from _blup import NestedREML  # noqa: E402
from figkit import (BLUE, GOLD, INK, MUTED, PGREEN, PINK, ROLE, ROSE, TEAL, arrow, basemap, clean_axis, draw_panel,  # noqa: E402
                    map_proj, outside_legend, publication_figure, rounded_box, save, setup, standalone, write_sub_readme, zoom_map)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

setup()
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
            ax.scatter(s.x, s.y, s=(12 + 5.0 * np.sqrt(s.n)) * scale * (1.15 if mk == "^" else 1), color=ROLE[pr], marker=mk,
                       edgecolors=INK, linewidths=0.5, zorder=4, alpha=0.92)


def draw_a(fig, ss):
    g = ss.subgridspec(1, 2, width_ratios=[4.3, 1], wspace=0.09)
    ax = fig.add_subplot(g[0])
    basemap(ax)
    points(ax, 1.1)
    zoom = g[1].subgridspec(3, 1, hspace=0.23)
    for k, (name, ext) in enumerate([("North America", (-104, -70, 28, 49)), ("Sub-Saharan Africa", (-16, 42, -19, 15)),
                                     ("East Asia", (99, 126, 21, 44))]):
        z = fig.add_subplot(zoom[k])
        x0, x1, y0, y1 = zoom_map(z, ext)
        points(z, 1.4)
        z.text(0, 1.02, name, transform=z.transAxes, ha="left", va="bottom", fontsize=13)
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=MUTED, lw=0.9, zorder=5)
    h = [Line2D([], [], marker="o", ls="", ms=9, mfc=ROLE[p], mec=INK, mew=0.5, label=p) for p in PRACTICES]
    ax.add_artist(ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0, 0.0), handletextpad=0.2, labelspacing=0.32, borderaxespad=0))
    n = ST.part.value_counts()
    h = [Line2D([], [], marker=m, ls="", ms=9, mfc="white", mec=INK, mew=0.8, label=f"{t} ({n[p]})")
         for m, p, t in (("o", "dev", "First-release studies"), ("^", "added", "Added studies"))]
    ax.legend(handles=h, loc="lower right", bbox_to_anchor=(0.835, 0.0), handletextpad=0.2, labelspacing=0.32, borderaxespad=0)


def rows_axis(ax, names):
    ax.set_yticks(Y)
    ax.set_yticklabels(LABELS)
    ax.set_ylim(len(Y) - 0.4, -0.6)
    ax.tick_params(labelleft=names)


def draw_bcd(fig, ss):
    g = ss.subgridspec(1, 3, width_ratios=[1, 1.05, 1.3], wspace=0.10)
    a, b, c = (fig.add_subplot(g[i]) for i in range(3))
    n = A.groupby(["indicator", "part"]).size().unstack(fill_value=0).reindex(INDICATORS)
    a.barh(Y, n.dev, color=ROLE["dev"], edgecolor=INK, lw=0.7, height=0.66, label="First release")
    a.barh(Y, n.added, left=n.dev, color=ROLE["added"], edgecolor=INK, lw=0.7, height=0.66, label="Added")
    rows_axis(a, True)
    a.set_xlim(0, 3600)
    clean_axis(a, xlabel="Records", y=False, n=4)
    a.set_xticks([0, 1500, 3000])
    a.set_xticklabels(["0", "1,500", "3,000"])
    outside_legend(a, above=True, pad_pt=8, ncol=2, columnspacing=0.7, handlelength=1.0, handletextpad=0.3)

    pct = lambda v: 100 * (np.exp(v) - 1)  # noqa: E731
    b.axvline(0, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=1)
    for part, dy in (("dev", -0.17), ("added", 0.17)):
        m = MU[MU.part == part].set_index("indicator").reindex(INDICATORS)
        lo, hi = pct(m["mean"] - 1.96 * m.se), pct(m["mean"] + 1.96 * m.se)
        b.hlines(Y + dy, lo, hi, color=INK, lw=1.2, zorder=2)
        b.scatter(pct(m["mean"]), Y + dy, s=54, color=ROLE[part], edgecolors=INK, lw=0.6, zorder=3, marker="o" if part == "dev" else "^")
    b.set_xlim(-88, 48)
    clean_axis(b, xlabel="Mean response (%)", y=False, n=4)
    rows_axis(b, False)
    b.set_xticks([-80, -40, 0, 40])

    left = np.zeros(len(Y))
    for k, lab in (("study", "Study"), ("site-year", "Site-year"), ("control group", "Control group"), ("treatment", "Treatment")):
        c.barh(Y, V[k], left=left, color=ROLE[k], edgecolor=INK, lw=0.7, height=0.66, label=lab)
        left += V[k].to_numpy()
    c.set_xlim(0, 1)
    clean_axis(c, xlabel="Share of response variance", y=False, n=3)
    rows_axis(c, False)
    c.set_xticks([0, 0.5, 1])
    c.set_xticklabels(["0", "0.5", "1"])
    outside_legend(c, above=True, pad_pt=8, ncol=4, columnspacing=0.7, handlelength=1.0, handletextpad=0.3)
    fig._extra_letters = getattr(fig, "_extra_letters", []) + [("c", [b], "b"), ("d", [c], "b")]


def plot_box(ax, x, y, w, h, face, text, lw=0.9):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=INK, lw=lw, zorder=4))
    ax.text(x + w / 2, y + h / 2 - 0.03, text, ha="center", va="center", fontsize=13, zorder=5)


def draw_e(fig, ss):
    """A study with two site-years; one plot is the target, the others are coloured by what they share with it."""
    ax = fig.add_subplot(ss)
    ax.set_gid("fixed_aspect")
    ax.set_xlim(0, 24.6)
    ax.set_ylim(0, 6.5)
    ax.set_aspect("equal")
    ax.axis("off")
    grey = "#D9DCE0"
    rounded_box(ax, (0.05, 0.05), 16.15, 6.4, "", "white", radius=0.2)
    ax.text(0.45, 6.02, "One study", ha="left", va="center", fontsize=13)
    # target site-year with two control groups
    rounded_box(ax, (0.4, 0.35), 9.9, 5.2, "", "#EEF0F2", radius=0.2)
    ax.text(0.75, 5.12, "Site-year of the target", ha="left", va="center", fontsize=13)
    rounded_box(ax, (10.6, 0.35), 5.3, 5.2, "", "#EEF0F2", radius=0.2)
    ax.text(10.9, 5.12, "Other site-year", ha="left", va="center", fontsize=13)
    for y0, lab, tr in ((2.72, "Control A", (("Target", "white"), ("Treatment", ROLE["shared"]), ("Treatment", ROLE["shared"]))),
                        (0.62, "Control B", (("Treatment", ROLE["separate"]),) * 3)):
        ax.add_patch(Rectangle((0.65, y0 - 0.02), 9.4, 1.95, facecolor="white", edgecolor=MUTED, lw=0.9, zorder=3.5))
        plot_box(ax, 0.9, y0 + 0.3, 2.1, 1.3, grey, lab)
        for j, (t, f) in enumerate(tr):
            plot_box(ax, 3.2 + 2.25 * j, y0 + 0.3, 2.1, 1.3, f, t, lw=1.9 if t == "Target" else 0.9)
    ax.add_patch(Rectangle((10.85, 0.6), 4.8, 4.05, facecolor="white", edgecolor=MUTED, lw=0.9, zorder=3.5))
    plot_box(ax, 11.05, 3.02, 2.1, 1.3, grey, "Control")
    for (x, y) in ((13.35, 3.02), (11.05, 0.92), (13.35, 0.92)):
        plot_box(ax, x, y, 2.1, 1.3, ROLE["years"], "Treatment")
    items = [(BLUE, "No record of the study", "study withheld"), (TEAL, "Other site-years", "site-year withheld"),
             (PGREEN, "Same site-year, other control", "control group withheld"), (ROSE, "Same control", "record withheld")]
    ax.text(16.65, 6.02, "Records available for the target", ha="left", va="center", fontsize=13)
    for k, (c, t, u) in enumerate(items):
        y = 4.62 - 1.36 * k
        ax.add_patch(Rectangle((16.7, y), 0.8, 0.8, facecolor=c, edgecolor=INK, lw=0.9))
        ax.text(17.75, y + 0.62, t, ha="left", va="center", fontsize=13)
        ax.text(17.75, y + 0.06, u, ha="left", va="center", fontsize=13)


def combined():
    fig = publication_figure((17, 21.2))
    gs = fig.add_gridspec(3, 1, height_ratios=[6.6, 7.6, 4.6], left=0.03, right=0.985, top=0.985, bottom=0.02, hspace=0.09)
    draw_panel(fig, gs[0], "a", draw_a)
    draw_panel(fig, gs[1], "b", draw_bcd)
    draw_panel(fig, gs[2], "e", draw_e)
    return save(fig, FOLDER, STEM)


if __name__ == "__main__":
    print({k: v for k, v in combined().items() if k != "alignment"})
