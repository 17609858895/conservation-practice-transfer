"""Figure kit.

Composition method:
  * every panel is one draw(fig, subplotspec) function, registered with draw_panel();
  * refine_layout() fits the *outer visual bounds* of each panel (tick labels, axis labels,
    legends, colour bars included) into its grid cell, so rows and columns align by what
    the reader sees, not by the plot rectangles;
  * panel letters sit in the outer left gutter, regular weight;
  * standalone() renders each panel again on its own canvas with the same draw function
    (subfigures are not cropped from the combined figure);
  * regular-weight Arial text of at least 13 pt, one palette (nature_new), coast-only
    Robinson world maps on Natural Earth 1:50m land.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import FIG  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import geopandas as gpd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402
from pyproj import Transformer  # noqa: E402
from shapely.geometry import box  # noqa: E402

from ml_publication_style import configure_publication_style, numeric_ticks, style_axis  # noqa: E402,F401
from scientific_palettes import STYLE_COLORS, get_palette  # noqa: E402

INK, MUTED, LIGHT = STYLE_COLORS["ink"], STYLE_COLORS["muted"], STYLE_COLORS["light"]
PAL = get_palette("nature_new")       # rose, blue, pale green, teal, violet, pink, gold, mauve
ROSE, BLUE, PGREEN, TEAL, VIOLET, PINK, GOLD, MAUVE = PAL

# one series-to-colour map for every main and supplementary figure; the colour says which records of the target's
# own study a prediction can use
ROLE = {
    "none": BLUE, "years": TEAL, "separate": PGREEN, "shared": ROSE,
    # held-out units and variance components follow the same scheme
    "study": BLUE, "site-year": TEAL, "control group": PGREEN, "record": ROSE, "treatment": ROSE,
    # practices on maps
    "Cover crop": TEAL, "Agroforestry": GOLD, "No/reduced tillage": BLUE, "Organic": VIOLET, "Residue return": PINK,
    "Other": PGREEN,
    # comparison of estimates
    "within": TEAL, "subgroup": BLUE, "dml": GOLD,
    "dev": BLUE, "added": ROSE,
}
SEQ_ROSE = LinearSegmentedColormap.from_list("pal_rose", ["#FFFFFF", ROSE])
SEQ_TEAL = LinearSegmentedColormap.from_list("pal_teal", ["#FFFFFF", TEAL])
DIV_CMAP = LinearSegmentedColormap.from_list("pal_div", [BLUE, "#FFFFFF", ROSE])
LAND_FACE, LAND_EDGE = "#EEF0F2", "#B7B7B7"
FS = 13.0                                  # minimum text size (pt)
BASEMAP = FIG / "basemap" / "ne_50m_land.geojson"


def setup() -> None:
    configure_publication_style()
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
    plt.rcParams.update({"axes.labelpad": 7, "xtick.major.pad": 5, "ytick.major.pad": 5,
                         "legend.frameon": False, "axes.unicode_minus": True, "font.size": FS, "axes.labelsize": FS,
                         "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
                         "axes.labelweight": "normal", "mathtext.default": "regular",
                         "axes.linewidth": 1.3, "xtick.major.width": 1.2, "ytick.major.width": 1.2,
                         "xtick.major.size": 6, "ytick.major.size": 6})


def publication_figure(figsize):
    """Compact the canvas before drawing; type sizes stay in points."""
    return plt.figure(figsize=np.asarray(figsize) * 0.78)


def clean_axis(ax, xlabel=None, ylabel=None, n=5, x=True, y=True):
    """Open L-shaped axis with visible ticks and regular-weight labels."""
    style_axis(ax, xlabel=xlabel, ylabel=ylabel, tick_size=FS, label_size=FS)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(1.3)
    ax.tick_params(axis="both", which="major", width=1.2, length=6)
    numeric_ticks(ax, x=x, y=y, n=n)


def outside_legend(ax, above=False, pad_pt=52, **kwargs):
    """Legend above or below the axes at a constant physical distance."""
    from matplotlib.transforms import ScaledTranslation
    offset = (pad_pt if above else -pad_pt) / 72
    transform = ax.transAxes + ScaledTranslation(0, offset, ax.figure.dpi_scale_trans)
    return ax.legend(loc="lower center" if above else "upper center", bbox_to_anchor=(0.5, 1 if above else 0),
                     bbox_transform=transform, borderaxespad=0, **kwargs)


# ------------------------------------------------------------------ panel registration
def draw_panel(fig, ss, key, draw):
    before = set(fig.axes)
    draw(fig, ss)
    axes = [ax for ax in fig.axes if ax not in before]
    if not hasattr(fig, "_panel_records"):
        fig._panel_records = []
    fig._panel_records.append(dict(key=key, axes=axes, target=ss.get_position(fig).frozen()))


def _panel_bbox(fig, axes, renderer):
    boxes = [ax.get_tightbbox(renderer) for ax in axes if ax.get_visible()]
    return Bbox.union([b for b in boxes if b is not None]).transformed(fig.transFigure.inverted())


def refine_layout(fig):
    """Fit each panel's outer visual bounds into its cell; maps keep their aspect."""
    fig.canvas.draw()
    for txt in fig.findobj(Text):
        if txt.get_text():
            txt.set_fontsize(max(FS, txt.get_fontsize()))
            txt.set_fontweight("normal")
            if txt.get_gid() != "keep_colour":
                txt.set_color(INK)
    records = getattr(fig, "_panel_records", [])
    for rec in records:
        for ax in rec["axes"]:
            ax.set_axes_locator(None)
    # fixed-aspect panels (maps, schematics): width fills the cell, the row height follows
    for rec in records:
        fixed = [ax for ax in rec["axes"] if ax.get_gid() in ("physical_basemap", "fixed_aspect")]
        if not fixed or len(rec["axes"]) != len(fixed) or len(fixed) != 1:
            continue
        ax, allocated = fixed[0], rec["target"]
        for _ in range(6):
            fig.canvas.draw()
            outer = _panel_bbox(fig, rec["axes"], fig.canvas.get_renderer())
            sx = allocated.width / outer.width
            p = ax.get_position(original=True)
            ax.set_position([allocated.x0 + (p.x0 - outer.x0) * sx, p.y0, p.width * sx, p.height * sx], which="both")
        fig.canvas.draw()
        outer = _panel_bbox(fig, rec["axes"], fig.canvas.get_renderer())
        desired = Bbox.from_extents(allocated.x0, allocated.y1 - outer.height, allocated.x1, allocated.y1)
        for other in records:
            prev = other["target"]
            if abs(prev.y0 - allocated.y0) < 1e-8 and abs(prev.y1 - allocated.y1) < 1e-8:
                other["target"] = Bbox.from_extents(prev.x0, desired.y0, prev.x1, desired.y1)
    report = []
    for rec in records:
        target, axes = rec["target"], rec["axes"]
        for _ in range(18):
            fig.canvas.draw()
            outer = _panel_bbox(fig, axes, fig.canvas.get_renderer())
            err = np.array(outer.extents) - np.array(target.extents)
            if np.max(np.abs(err * np.tile(fig.get_size_inches(), 2) * 72)) < 0.35:
                break
            sx, sy = target.width / outer.width, target.height / outer.height
            for ax in axes:
                p = ax.get_position(original=True)
                ax.set_position([target.x0 + (p.x0 - outer.x0) * sx, target.y0 + (p.y0 - outer.y0) * sy,
                                 p.width * sx, p.height * sy], which="both")
        fig.canvas.draw()
        outer = _panel_bbox(fig, axes, fig.canvas.get_renderer())
        residual = (np.array(outer.extents) - target.extents) * np.tile(fig.get_size_inches(), 2) * 72
        report.append(dict(panel=rec["key"], target=list(target.extents), outer=list(outer.extents),
                           max_residual_pt=float(np.max(np.abs(residual)))))
    return report


def add_panel_letters(fig, report, size=17):
    """Letters in the left gutter of each registered panel.

    A draw function may place several lettered axes in one registered panel (to keep their
    rows aligned); it lists them in fig._extra_letters as (letter, [axes], key of the panel).
    """
    W, _ = fig.get_size_inches() * 72
    tops = {}
    for panel in report:
        x0, _, _, y1 = panel["outer"]
        tops[panel["panel"]] = y1
        fig.text(x0 - 5 / W, y1, panel["panel"], ha="right", va="top", fontsize=size, fontweight="normal",
                 fontfamily="Arial", color=INK, clip_on=False, zorder=100)
    renderer = fig.canvas.get_renderer()
    for letter, axes, key in getattr(fig, "_extra_letters", []):
        box_ = _panel_bbox(fig, axes, renderer)
        fig.text(box_.x0 - 5 / W, tops[key], letter, ha="right", va="top", fontsize=size, fontweight="normal",
                 fontfamily="Arial", color=INK, clip_on=False, zorder=100)


def palette_report(fig) -> list:
    """Colours of drawn artists that are neither palette entries nor structural neutrals."""
    from matplotlib.artist import Artist
    from matplotlib.colors import to_rgba_array
    from matplotlib.lines import Line2D
    approved = [to_rgb(c) for c in PAL]
    neutral = [to_rgb(c) for c in (INK, MUTED, LIGHT, "white", "black", LAND_FACE, LAND_EDGE, "#D9DCE0")]
    bad = set()
    for art in fig.findobj(Artist):
        if not art.get_visible() or isinstance(art, Text) or art.get_gid() in ("palette_blend", "bitmap"):
            continue
        if hasattr(art, "get_array") and art.get_array() is not None:
            continue                                   # numeric colour maps built from the palette
        getters = ["get_facecolor", "get_edgecolor"]
        if isinstance(art, Line2D):
            getters = []
            if art.get_linestyle() not in (None, "None", "", "none"):
                getters.append("get_color")
            if art.get_marker() not in (None, "None", "", "none"):
                getters += ["get_markerfacecolor", "get_markeredgecolor"]
        for getter in getters:
            if not hasattr(art, getter):
                continue
            try:
                cols = to_rgba_array(getattr(art, getter)())
            except (TypeError, ValueError):
                continue
            for rgba in cols:
                if rgba[3] == 0:
                    continue
                if not any(np.allclose(rgba[:3], c, atol=2e-3) for c in approved + neutral):
                    bad.add(tuple(np.round(rgba[:3], 3)))
    return sorted(bad)


def save(fig, folder, stem, letters=True, dpi=600):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    report = refine_layout(fig)
    if letters and (len(report) > 1 or getattr(fig, "_extra_letters", None)):
        add_panel_letters(fig, report)
    qa = FIG / "_qa"
    qa.mkdir(exist_ok=True)
    audit = dict(alignment=report, unexpected_colours=[list(c) for c in palette_report(fig)],
                 min_font_pt=min([t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text()] or [0]))
    (qa / f"{stem}.json").write_text(json.dumps(audit, indent=1), encoding="utf-8")
    meta_png, meta_pdf = {"Software": None}, {"Creator": None, "Producer": None}
    fig.savefig(folder / f"{stem}.png", dpi=dpi, bbox_inches="tight", pad_inches=0.06, facecolor="white",
                metadata=meta_png)
    fig.savefig(folder / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06, facecolor="white", metadata=meta_pdf)
    plt.close(fig)
    return audit


def standalone(folder, stem, letter, size, draw, dpi=600):
    """Render one panel on its own canvas with the same draw function."""
    sub = Path(folder) / "subfigures"
    sub.mkdir(parents=True, exist_ok=True)
    scale = 0.78 if size[0] >= 14 else 0.90
    fig = plt.figure(figsize=np.asarray(size) * scale)
    gs = fig.add_gridspec(1, 1, left=0.03, right=0.97, bottom=0.05, top=0.95)
    draw_panel(fig, gs[0], letter, draw)
    save(fig, sub, f"{stem}_{letter}", letters=False, dpi=dpi)


def write_sub_readme(folder, stem, letters, script):
    lines = ["# Subfigures", "",
             "Each panel is rendered independently on its own canvas by the same drawing function used "
             "for the combined figure (not cropped).", ""]
    lines += [f"- {l}: `{stem}_{l}.png`, `{stem}_{l}.pdf`" for l in letters]
    lines += ["", f"Drawing code: `scripts/{script}`; shared layout, maps and export: `scripts/figkit.py`."]
    (Path(folder) / "subfigures" / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ maps
MAP_CRS = "+proj=robin +lon_0=0 +datum=WGS84 +units=m +no_defs"
_tf_map = Transformer.from_crs("EPSG:4326", MAP_CRS, always_xy=True)
_land = None


def map_proj(lon, lat):
    return _tf_map.transform(np.asarray(lon, float), np.asarray(lat, float))


def land():
    global _land
    if _land is None:
        g = gpd.read_file(BASEMAP)
        g = g[g.geometry.bounds["miny"] > -60]
        geometry = g.geometry.union_all().intersection(box(-180, -58, 180, 84))
        _land = gpd.GeoSeries([geometry], crs="EPSG:4326").to_crs(MAP_CRS)
    return _land


def basemap(ax, extent=None):
    """Coast-only Robinson map; extent = (lon0, lon1, lat0, lat1)."""
    ax.set_gid("physical_basemap")
    land().plot(ax=ax, color=LAND_FACE, edgecolor=LAND_EDGE, linewidth=0.45, zorder=0)
    if extent is not None:
        xs, ys = map_proj([extent[0], extent[1], extent[0], extent[1]], [extent[2], extent[2], extent[3], extent[3]])
        ax.set_xlim(min(xs), max(xs))
        ax.set_ylim(min(ys), max(ys))
    else:
        xs, _ = map_proj([-180, 180], [0, 0])
        ax.set_xlim(xs[0], xs[1])
        _, y0 = map_proj(0, -58)
        _, y1 = map_proj(0, 84)
        ax.set_ylim(y0, y1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_aspect("equal")


def zoom_map(ax, extent, aspect=1.8):
    """Regional zoom with a fixed width/height ratio; returns the projected window."""
    basemap(ax, extent=extent)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    width = max(x1 - x0, (y1 - y0) * aspect)
    height = width / aspect
    ax.set_xlim(xm - width / 2, xm + width / 2)
    ax.set_ylim(ym - height / 2, ym + height / 2)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(MUTED)
        sp.set_linewidth(0.9)
    return xm - width / 2, xm + width / 2, ym - height / 2, ym + height / 2


# ------------------------------------------------------------------ schematic helpers
def rounded_box(ax, xy, w, h, text, color, fontsize=FS, text_color=None, lw=1.1, radius=0.12):
    from matplotlib.patches import FancyBboxPatch
    x, y = xy
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", facecolor=color,
                           edgecolor=INK, linewidth=lw, zorder=3)
    ax.add_patch(patch)
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=text_color or INK,
                zorder=4, linespacing=1.15)
    return patch


def arrow(ax, p0, p1, lw=1.4, rad=0.0, color=None, style="-|>", mutation=14):
    from matplotlib.patches import FancyArrowPatch
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=mutation, linewidth=lw, color=color or INK,
                        connectionstyle=f"arc3,rad={rad}", zorder=5, shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    return a


# ------------------------------------------------------------------ shared drawing helpers
def strip(ax, cols, colours, rng, median=True, size=52, width=0.17, line=False):
    """One column of points per entry of cols, with the median as a bar."""
    med = [np.nanmedian(np.asarray(v, float)) if len(v) else np.nan for v in cols]
    if line:
        ax.plot(range(len(cols)), med, color=INK, lw=1.2, zorder=2)
    for j, (v, c) in enumerate(zip(cols, colours)):
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        ax.scatter(j + rng.uniform(-width, width, len(v)), v, s=size, color=c, edgecolors=INK, lw=0.6, zorder=3)
        if median and len(v):
            ax.plot([j - 0.29, j + 0.29], [med[j]] * 2, color=INK, lw=2.2, zorder=4)
    ax.set_xlim(-0.55, len(cols) - 0.45)
    ax.set_xticks(range(len(cols)))
    return med


def zero_line(ax, horizontal=True):
    (ax.axhline if horizontal else ax.axvline)(0, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=1)
