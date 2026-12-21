"""
An alternative, more compact graphical abstract layout: each card
(INPUT, METHOD, DISCOVERY) keeps only its headline numeric/visual
content and fills the freed space with a real cropped inset of a
supporting figure (a dataset-level error-distribution plot, a parity
plot, and the elasticity-analysis plot, respectively), each embedded
directly with no separate caption.

Saved under its own filename (figures/Final_graphical_abstract.png) --
the existing graphical_abstract_Version1.png and _Version2.png files
are left untouched.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.patches import (FancyBboxPatch, Circle, Polygon, FancyArrowPatch,
                                 Wedge, Rectangle, RegularPolygon, Ellipse)

NAVY = "#1a365d"
NAVY2 = "#2c5282"
TEAL = "#2c7a7b"
TEAL2 = "#38b2ac"
GOLD = "#b7791f"
GOLD2 = "#d69e2e"
RED = "#c53030"
RED2 = "#e53e3e"
GREEN = "#2f855a"
GREEN2 = "#48bb78"
BG = "#eef2f7"
CARD = "#ffffff"
INK = "#1a202c"
GRAY = "#1c2128"
MUTED = "#cbd5e0"
CAPTION_GRAY = "#555555"

fig, ax = plt.subplots(figsize=(19.0, 11.8))
ax.set_xlim(0, 19.0)
ax.set_ylim(0, 11.8)
ax.set_aspect("equal")
ax.axis("off")
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)


def text_width_data(text, fontsize, fontweight="bold"):
    probe = ax.text(0, 0, text, fontsize=fontsize, fontweight=fontweight, alpha=0)
    fig.canvas.draw()
    bbox = probe.get_window_extent(renderer=fig.canvas.get_renderer())
    inv = ax.transData.inverted()
    (x0, _), (x1, _) = inv.transform((bbox.x0, bbox.y0)), inv.transform((bbox.x1, bbox.y1))
    probe.remove()
    return x1 - x0


def shadow_card(xy, w, h, fc=CARD, ec="#d6dde5", lw=1.4, radius=0.22, zorder=2):
    x, y = xy
    sh = FancyBboxPatch((x + 0.09, y - 0.09), w, h,
                         boxstyle=f"round,pad=0,rounding_size={radius}",
                         linewidth=0, facecolor="#9aa7b8", alpha=0.35, zorder=zorder - 0.1)
    ax.add_patch(sh)
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=zorder)
    ax.add_patch(p)


def header_strip(xy, w, color, title, fontsize=13.5):
    x, y = xy
    p = FancyBboxPatch((x, y), w, 0.64, boxstyle="round,pad=0,rounding_size=0.22",
                        linewidth=0, facecolor=color, zorder=3)
    ax.add_patch(p)
    r = Rectangle((x, y), w, 0.32, linewidth=0, facecolor=color, zorder=3)
    ax.add_patch(r)
    fs = fontsize
    while fs > 8.0 and text_width_data(title, fs) > w - 0.5:
        fs -= 0.4
    ax.text(x + w / 2, y + 0.32, title, ha="center", va="center", fontsize=fs,
            fontweight="bold", color="white", zorder=4)


def divider(xy, w, color="#e2e8f0", zorder=5):
    x, y = xy
    ax.plot([x, x + w], [y, y], color=color, linewidth=1.4, zorder=zorder)


def stat_chip(center, w, h, number, label, color, zorder=6, number_fs=13.0):
    cx, cy = center
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                 boxstyle="round,pad=0,rounding_size=0.09",
                                 facecolor="#f7fafc", edgecolor=color, linewidth=1.5,
                                 zorder=zorder))
    fs = number_fs
    while fs > 7.5 and text_width_data(number, fs) > w - 0.15:
        fs -= 0.4
    ax.text(cx, cy + h * 0.14, number, ha="center", va="center", fontsize=fs,
            fontweight="bold", color=color, zorder=zorder + 1)
    ax.text(cx, cy - h * 0.3, label, ha="center", va="center", fontsize=7.4,
            color=GRAY, zorder=zorder + 1, linespacing=1.15)


def fidelity_bars(center, w, h, values, labels, colors, zorder=6, fmt="{:.2f}"):
    cx, cy = center
    n = len(values)
    slot = w / n
    bw = slot * 0.56
    vmax = max(values)
    x0 = cx - w / 2
    base = cy - h / 2
    for i, (v, lab, col) in enumerate(zip(values, labels, colors)):
        bh = h * (v / vmax)
        bx2 = x0 + i * slot + (slot - bw) / 2
        ax.add_patch(Rectangle((bx2, base), bw, bh, facecolor=col, edgecolor="white",
                                linewidth=1.0, zorder=zorder))
        ax.text(bx2 + bw / 2, base + bh + 0.1, fmt.format(v), ha="center", va="bottom",
                fontsize=9.0, fontweight="bold", color=INK, zorder=zorder + 1)
        ax.text(bx2 + bw / 2, base - 0.14, lab, ha="center", va="top",
                fontsize=8.5, fontweight="bold", color=INK, zorder=zorder + 1, linespacing=1.2)


def donut(center, radius, frac, color, zorder=6, label_fs=11.0):
    cx, cy = center
    ax.add_patch(Wedge((cx, cy), radius, 0, 360, width=radius * 0.36,
                        facecolor=MUTED, edgecolor="white", linewidth=1.0, zorder=zorder))
    theta = 360 * frac
    ax.add_patch(Wedge((cx, cy), radius, 90 - theta, 90, width=radius * 0.36,
                        facecolor=color, edgecolor="white", linewidth=1.0, zorder=zorder + 1))
    ax.text(cx, cy, f"{frac * 100:.0f}%", ha="center", va="center", fontsize=label_fs,
            fontweight="bold", color=INK, zorder=zorder + 2)


def positron_icon(center, scale, zorder=6):
    """Small PALS pictogram: a positron (e+) annihilating in a free-volume
    hole, emitting two back-to-back gamma photons."""
    cx, cy = center
    ax.add_patch(Circle((cx, cy), scale * 0.95, facecolor="#f7fafc",
                         edgecolor=NAVY2, linewidth=1.6, zorder=zorder, linestyle="--"))
    ax.add_patch(Circle((cx, cy), scale * 0.22, facecolor=GOLD2,
                         edgecolor="white", linewidth=1.1, zorder=zorder + 1))
    for ang in (35, 215):
        dx = np.cos(np.radians(ang)) * scale * 1.35
        dy = np.sin(np.radians(ang)) * scale * 1.35
        ax.annotate("", xy=(cx + dx, cy + dy), xytext=(cx, cy),
                    arrowprops=dict(arrowstyle="-|>", color=RED2, lw=2.2,
                                     shrinkA=2, shrinkB=0), zorder=zorder + 2)
    ax.text(cx, cy - scale * 1.55, r"$o$-Ps $\rightarrow 2\gamma$", ha="center",
            va="center", fontsize=9.2, color=GRAY, style="italic", zorder=zorder + 2)


def gas_molecule_row(center, scale, zorder=6):
    """Gas-formula labels written INSIDE each circle (white, bold), with
    circles spaced so adjacent markers never overlap but stay close
    together (step chosen to comfortably clear 2x the circle radius)."""
    cx, cy = center
    labels = ["He", "H$_2$", "O$_2$", "N$_2$", "CO$_2$", "CH$_4$"]
    n = len(labels)
    radius = scale * 0.32
    step = scale * 0.80
    xs = (np.arange(n) - (n - 1) / 2) * step
    for x, lab in zip(xs, labels):
        ax.add_patch(Circle((cx + x, cy), radius, facecolor=TEAL2,
                             edgecolor="white", linewidth=1.1, zorder=zorder))
        ax.text(cx + x, cy, lab, ha="center", va="center", fontsize=7.6,
                color="black", fontweight="bold", zorder=zorder + 1)


def network_icon(center, scale, zorder=6):
    cx, cy = center
    layers = [3, 4, 2]
    xoff = np.linspace(-1.1, 1.1, len(layers)) * scale
    coords = []
    for xi, n in zip(xoff, layers):
        ys = np.linspace(-0.9, 0.9, n) * scale
        coords.append([(cx + xi, cy + y) for y in ys])
    for a, b in zip(coords[:-1], coords[1:]):
        for (x0, y0) in a:
            for (x1, y1) in b:
                ax.plot([x0, x1], [y0, y1], color=MUTED, linewidth=0.8, zorder=zorder)
    colors_cycle = [NAVY2, TEAL2, GOLD2]
    for layer, col in zip(coords, colors_cycle):
        for (x, y) in layer:
            ax.add_patch(Circle((x, y), scale * 0.16, facecolor=col, edgecolor="white",
                                 linewidth=1.0, zorder=zorder + 1))


def flow_arrow(p0, p1, color=NAVY, lw=3.6, zorder=5):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=22, linewidth=lw,
                         color=color, zorder=zorder, shrinkA=4, shrinkB=4,
                         connectionstyle="arc3,rad=0.0")
    ax.add_patch(a)


def inset_image(cx, cy, w, h, path, zorder=6, border_color=MUTED):
    """Embed an already-rendered PNG (a cropped main-text/SI figure),
    centered at (cx, cy), scaled to the given width/height, with a thin
    light-gray border so it reads as a distinct inset."""
    img = plt.imread(path)
    extent = [cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2]
    ax.imshow(img, extent=extent, zorder=zorder, aspect="auto", interpolation="bilinear")
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False,
                            edgecolor=border_color, linewidth=1.3, zorder=zorder + 1))


def body_text(cx, y, text, fontsize=8.6, color=CAPTION_GRAY, va="top", style="normal"):
    ax.text(cx, y, text, ha="center", va=va, fontsize=fontsize, color=color,
            style=style, zorder=7)


# ------------------------------------------------------------------ crops
def _crop(src, box, out):
    Image.open(src).crop(box).save(out)


_crop("figures/sensitivity_elasticity.png", (0, 90, 1300, 1100), "figures/_crop_elasticity.png")
_crop("figures/parity_plots_classical_1.png", (0, 0, 880, 800), "figures/_crop_parity.png")
_crop("figures/cumulative_error_distribution.png", (0, 120, 1479, 1178), "figures/_crop_cumerror.png")

# ------------------------------------------------------------------ layout
# Title
ax.text(9.5, 11.35, "FREE-VOLUME HOLES AS PREDICTORS OF POLYMER GAS PERMEABILITY",
        ha="center", va="center", fontsize=18.0, fontweight="bold", color=NAVY)
ax.plot([2.0, 17.0], [10.93, 10.93], color=GOLD2, linewidth=2.4, solid_capstyle="round")

py, ph = 0.6, 9.95
margin, gap = 0.35, 0.95
pw = (19.0 - 2 * margin - 2 * gap) / 3
p1x = margin
p2x = p1x + pw + gap
p3x = p2x + pw + gap

# ============================================================ Panel 1: INPUT
shadow_card((p1x, py), pw, ph)
header_strip((p1x, py + ph - 0.64), pw, NAVY, "INPUT: LITERATURE-COMPILED PALS DATASET")

positron_icon((p1x + pw / 2, py + 8.35), 0.62)
ax.text(p1x + pw / 2, py + 6.95,
        "423 measurements, 115 polymer/source/\natmosphere combinations, 20 source papers",
        ha="center", va="center", fontsize=10.3, color=GRAY, style="italic", linespacing=1.3)

divider((p1x + 0.4, py + 6.35), pw - 0.8)
ax.text(p1x + pw / 2, py + 6.0, "14 polymer families, 8 permeant gases",
        ha="center", fontsize=10.3, color=INK, fontweight="bold")
gas_molecule_row((p1x + pw / 2, py + 5.25), 1.0)

divider((p1x + 0.4, py + 4.55), pw - 0.8)
ax.text(p1x + pw / 2, py + 4.05,
        "Each record pairs PALS free-volume observables\n"
        r"($\tau_3$, $I_3$, $R_3$, FFV) with a measured gas"
        "\npermeability and its measurement protocol",
        ha="center", va="center", fontsize=9.4, color=GRAY, linespacing=1.4)

divider((p1x + 0.4, py + 3.55), pw - 0.8)
inset_image(p1x + pw / 2, py + 2.10, 3.63, 2.60, "figures/_crop_cumerror.png")

# =========================================================== Panel 2: METHOD
shadow_card((p2x, py), pw, ph)
header_strip((p2x, py + ph - 0.64), pw, TEAL, "METHOD: A 23-MODEL ML BENCHMARK")

network_icon((p2x + pw / 2, py + 8.3), 0.85)
ax.text(p2x + pw / 2, py + 6.95,
        "18 classical/ensemble + 5 neural-network families,\nunder polymer-level grouped 5-fold CV",
        ha="center", va="center", fontsize=9.9, color=GRAY, style="italic", linespacing=1.3)

divider((p2x + 0.4, py + 6.35), pw - 0.8)
ax.text(p2x + pw / 2, py + 6.0, r"Benchmark $R^2$ ($\log_{10}$ Barrer scale)",
        ha="center", fontsize=10.3, color=INK, fontweight="bold")
fidelity_bars((p2x + pw / 2, py + 4.6), pw - 0.9, 1.3,
              [0.945, 0.944, 0.942, 0.941],
              ["DeepEns.", "CatBoost", "XGBoost", "LightGBM"],
              [GOLD2, NAVY2, TEAL2, NAVY2], fmt="{:.3f}")

divider((p2x + 0.4, py + 3.3), pw - 0.8)
inset_image(p2x + pw / 2, py + 1.95, 2.64, 2.40, "figures/_crop_parity.png")

# ========================================================= Panel 3: DISCOVERY
shadow_card((p3x, py), pw, ph)
header_strip((p3x, py + ph - 0.64), pw, GOLD, "DISCOVERY: FREE VOLUME PREDICTS PERMEABILITY")

ax.text(p3x + pw / 2, py + 8.3, "Top attributed descriptors (SHAP)",
        ha="center", fontsize=10.3, color=INK, fontweight="bold")
donut((p3x + pw / 2 - pw * 0.27, py + 7.0), 0.58, 0.48, GOLD2, label_fs=12.0)
donut((p3x + pw / 2 + pw * 0.27, py + 7.0), 0.58, 0.34, TEAL2, label_fs=12.0)
ax.text(p3x + pw / 2 - pw * 0.27, py + 6.1, "gas kinetic\ndiameter", ha="center", va="top",
        fontsize=8.8, color=GRAY, linespacing=1.2)
ax.text(p3x + pw / 2 + pw * 0.27, py + 6.1, "polymer family\n(PIM)", ha="center", va="top",
        fontsize=8.8, color=GRAY, linespacing=1.2)

divider((p3x + 0.4, py + 5.45), pw - 0.8)
ax.text(p3x + pw / 2, py + 5.1, r"PALS observables $\tau_3$, $R_3$, FFV",
        ha="center", fontsize=10.1, color=INK, fontweight="bold")
ax.text(p3x + pw / 2, py + 4.45,
        "rank consistently among the next most\ninfluential features across CatBoost,\nXGBoost, and RandomForest (Spearman ρ 0.63-0.74)",
        ha="center", va="center", fontsize=9.1, color=GRAY, linespacing=1.4)

divider((p3x + 0.4, py + 3.45), pw - 0.8)
inset_image(p3x + pw / 2, py + 2.03, 3.28, 2.55, "figures/_crop_elasticity.png")

# Flow arrows
flow_arrow((p1x + pw + 0.08, py + ph - 3.45), (p2x - 0.08, py + ph - 3.45), color=NAVY)
flow_arrow((p2x + pw + 0.08, py + ph - 3.45), (p3x - 0.08, py + ph - 3.45), color=TEAL)

# Bottom ribbon
ax.add_patch(FancyBboxPatch((0.35, 0.05), 18.3, 0.56, boxstyle="round,pad=0,rounding_size=0.18",
                             facecolor=NAVY, linewidth=0, zorder=4))
ax.text(9.5, 0.33,
        "Positron-annihilation free-volume descriptors predict gas permeability (R²=0.94) across 14 polymer families and 8 gases",
        ha="center", va="center", fontsize=10.6, color="white", fontweight="bold", zorder=5)

ax.add_patch(Rectangle((0.06, 0.06), 19.0 - 0.12, 11.8 - 0.12, fill=False,
                        edgecolor="black", linewidth=3.2, zorder=1000))

fig.savefig("figures/Final_graphical_abstract.png", dpi=280, bbox_inches="tight", facecolor=BG)
print("wrote figures/Final_graphical_abstract.png")
