"""One figure format for the MINT and REWIND paper figures.

Every script that makes a paper figure uses this module, so that all figures share the same
size rules, fonts, panel labels, colours, map frame and export. The same file is in
``MINT/examples/figstyle.py`` and ``REWIND/examples/figstyle.py``; keep the two identical.

Rules (Copernicus / GMD):

* figures are drawn at their printed size: :data:`SINGLE` (one column, 83 mm) or :data:`FULL`
  (full width, 170 mm), never scaled afterwards; height at most :data:`MAX_HEIGHT`;
* one sans-serif family, 7 pt text, 6 pt tick labels and legends;
* no figure title (``suptitle``) and no result in any title; a panel names what it shows with
  :func:`panel_label`, ``(a)``, ``(b)``, ... bold, optionally followed by a short name
  (a city, a case);
* units in parentheses on every axis and colour bar;
* Okabe-Ito colours, with :data:`CITY_COLOURS` the same city in the same colour everywhere;
* gridded fields on discrete colour classes (:func:`discrete`);
* maps through :func:`map_axes`: the grid's Lambert projection, coastlines and borders in grey;
* :func:`save` writes ``<stem>.png`` (300 dpi) and ``<stem>.pdf`` with the page size unchanged.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

MM = 1.0 / 25.4
SINGLE = 83 * MM  #: one column (Copernicus template: 8.3 cm)
FULL = 170 * MM  #: full page width
MAX_HEIGHT = 230 * MM

#: Okabe-Ito, colour-blind safe
BLUE, VERMILLION, GREEN, PURPLE, ORANGE, SKY, YELLOW, BLACK = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#F0E442",
    "#000000",
)
GREY = "#7F7F7F"
CYCLE = [BLUE, VERMILLION, GREEN, PURPLE, ORANGE, SKY, BLACK]

#: observation and model in every comparison with measurements
OBSERVED, MODEL = BLACK, VERMILLION
#: the same city in the same colour in every figure (12 is the most in one figure)
_TWELVE = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9",
    "#000000", "#882255", "#44AA99", "#999933", "#AA4499", "#6699CC",
]  # fmt: skip
CITY_COLOURS = {
    # China
    "Beijing": _TWELVE[0], "Tianjin": _TWELVE[5], "Shijiazhuang": _TWELVE[7],
    "Jinan": _TWELVE[9], "Zhengzhou": _TWELVE[4], "Xi'an": _TWELVE[10],
    "Shenyang": _TWELVE[11], "Shanghai": _TWELVE[1], "Nanjing": _TWELVE[8],
    "Wuhan": _TWELVE[6], "Chengdu": _TWELVE[3], "Guangzhou": _TWELVE[2],
    # United States
    "Los Angeles": _TWELVE[0], "San Francisco": _TWELVE[5], "Las Vegas": _TWELVE[7],
    "Phoenix": _TWELVE[9], "El Paso": _TWELVE[10], "Denver": _TWELVE[4],
    "Houston": _TWELVE[11], "St. Louis": _TWELVE[8], "Indianapolis": _TWELVE[3],
    "Atlanta": _TWELVE[2], "Miami": _TWELVE[3], "Pittsburgh": _TWELVE[2],
    "Washington": _TWELVE[1], "Washington DC": _TWELVE[1], "New York": _TWELVE[6],
}  # fmt: skip

RC = {
    "figure.dpi": 100,
    "figure.facecolor": "white",
    "figure.constrained_layout.use": True,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7,
    "mathtext.fontset": "dejavusans",
    "axes.linewidth": 0.5,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "axes.labelpad": 2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": matplotlib.cycler(color=CYCLE),
    "axes.formatter.use_mathtext": True,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "lines.linewidth": 1.0,
    "lines.markersize": 3,
    "legend.fontsize": 6,
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    "legend.borderaxespad": 0.3,
    "image.interpolation": "nearest",
    "savefig.dpi": 300,
    "savefig.bbox": "standard",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def use():
    """Apply the paper style. Call once before making any figure."""
    plt.rcParams.update(RC)


def figure(width=FULL, height=None, aspect=None, **kwargs):
    """A figure at its printed size: ``width`` in inches (:data:`SINGLE` or :data:`FULL`), and
    ``height`` in inches or ``aspect`` = height / width.
    """
    use()
    if height is None:
        height = width * (aspect if aspect is not None else 0.6)
    if height > MAX_HEIGHT + 1e-9:
        raise ValueError(f"figure height {height / MM:.0f} mm is above {MAX_HEIGHT / MM:.0f} mm")
    return plt.figure(figsize=(width, height), **kwargs)


def panel_label(ax, k, name=None, inside=False, **kwargs):
    """Label panel ``k`` (0 -> ``(a)``) in bold, optionally followed by ``name``.

    ``inside=True`` puts it in the upper-left corner inside the axes (maps, small multiples);
    otherwise it sits just above the upper-left corner.
    """
    text = f"({chr(ord('a') + k)})"
    x, y, va = (0.02, 0.97, "top") if inside else (0.0, 1.02, "bottom")
    t = ax.text(x, y, text, transform=ax.transAxes, fontsize=7, fontweight="bold",
                ha="left", va=va, **kwargs)  # fmt: skip
    if name:
        ax.annotate(f" {name}", xy=(1, 0), xycoords=t, va="bottom", ha="left", fontsize=7,
                    **kwargs)  # fmt: skip
    return t


def discrete(levels, cmap="viridis", extend="neither", under=None, over=None):
    """``(cmap, norm)`` with one colour per class between the round boundaries ``levels``."""
    levels = np.asarray(levels, float)
    ncol = len(levels) - 1 + (extend in ("min", "both")) + (extend in ("max", "both"))
    base = plt.get_cmap(cmap)
    cm = mcolors.ListedColormap(base(np.linspace(0.0, 1.0, ncol)))
    norm = mcolors.BoundaryNorm(levels, ncol, extend=extend)
    if under is not None:
        cm.set_under(under)
    if over is not None:
        cm.set_over(over)
    return cm, norm


def log_levels(lo, hi, per_decade=1):
    """Round boundaries from ``lo`` to ``hi`` (powers of ten), ``per_decade`` classes a decade:
    1 -> 1, 10, 100; 2 -> 1, 3, 10, 30; 3 -> 1, 2, 5, 10.
    """
    steps = {1: [1], 2: [1, 3], 3: [1, 2, 5]}[per_decade]
    out = []
    e = int(np.floor(np.log10(lo)))
    while 10.0**e <= hi * 1.0001:
        out += [s * 10.0**e for s in steps if lo * 0.9999 <= s * 10.0**e <= hi * 1.0001]
        e += 1
    return np.array(out)


def map_projection(lat, lon):
    """The Lambert conformal projection of a WRF grid, from its cell-centre latitude and
    longitude (2-D), for cartopy. The two WRF grids of the paper are known (China 36 km: true
    latitudes 30 and 45, 107E, centre 37N; US 36 km: 33 and 45, 97W, centre 40N); anything else
    gets the mean longitude and the latitude range.
    """
    import cartopy.crs as ccrs

    clon = float(np.mean(lon))
    if 95 < clon < 125:
        return ccrs.LambertConformal(central_longitude=107.0, central_latitude=37.0,
                                     standard_parallels=(30.0, 45.0))  # fmt: skip
    if -110 < clon < -85:
        return ccrs.LambertConformal(central_longitude=-97.0, central_latitude=40.0,
                                     standard_parallels=(33.0, 45.0))  # fmt: skip
    la0, la1 = float(np.min(lat)), float(np.max(lat))
    return ccrs.LambertConformal(central_longitude=clon, central_latitude=0.5 * (la0 + la1),
                                 standard_parallels=(la0 + 0.25 * (la1 - la0),
                                                     la1 - 0.25 * (la1 - la0)))  # fmt: skip


def map_axes(fig, spec, lat, lon):
    """Map axes over the whole grid: its Lambert projection, coastlines and country borders in
    grey, no frame labels. ``spec`` is a subplot spec (``gs[i, j]``). Draw fields with
    ``transform=ccrs.PlateCarree()`` on ``lon``, ``lat``.
    """
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    proj = map_projection(lat, lon)
    ax = fig.add_subplot(spec, projection=proj)
    xy = proj.transform_points(ccrs.PlateCarree(), np.asarray(lon, float), np.asarray(lat, float))
    ax.set_xlim(float(np.nanmin(xy[..., 0])), float(np.nanmax(xy[..., 0])))
    ax.set_ylim(float(np.nanmin(xy[..., 1])), float(np.nanmax(xy[..., 1])))
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.3, edgecolor="0.35", zorder=4)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.25, edgecolor="0.6", zorder=4)
    ax.spines["geo"].set_linewidth(0.5)
    return ax


def receptor_marker(ax, lon, lat, **kwargs):
    """The receptor: a white star with a black edge, the same in every map."""
    import cartopy.crs as ccrs

    ax.plot(lon, lat, marker="*", ms=6, mfc="white", mec="black", mew=0.5, ls="none",
            transform=ccrs.PlateCarree(), zorder=6, **kwargs)  # fmt: skip


def colourbar(fig, mappable, ax, label, **kwargs):
    """A colour bar with ticks on the class boundaries and its label with units."""
    kwargs.setdefault("shrink", 0.9)
    kwargs.setdefault("pad", 0.01)
    cb = fig.colorbar(mappable, ax=ax, **kwargs)
    bounds = getattr(mappable.norm, "boundaries", None)
    if bounds is not None:
        cb.set_ticks(bounds)
        cb.set_ticklabels([f"{v:g}" for v in bounds])
        cb.minorticks_off()
    cb.set_label(label, fontsize=7)
    cb.ax.tick_params(labelsize=6, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)
    return cb


def save(fig, path):
    """Write ``path`` (``.png``, 300 dpi) and the same name with ``.pdf``; the page size is the
    figure size, nothing is cropped.
    """
    stem, _ = os.path.splitext(path)
    os.makedirs(os.path.dirname(stem) or ".", exist_ok=True)
    fig.savefig(stem + ".png", dpi=300)
    fig.savefig(stem + ".pdf")
    plt.close(fig)
    return stem + ".png"
