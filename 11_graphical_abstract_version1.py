import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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


def header_strip(xy, w, color, title, fontsize=12.0):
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
                fontsize=7.8, fontweight="bold", color=INK, zorder=zorder + 1)
        ax.text(bx2 + bw / 2, base - 0.14, lab, ha="center", va="top",
                fontsize=7.3, fontweight="bold", color=INK, zorder=zorder + 1, linespacing=1.2)


def check_badge(center, scale, color=GREEN, zorder=8):
    cx, cy = center
    ax.add_patch(Circle((cx, cy), scale, facecolor=color, edgecolor="white",
                         linewidth=2.0, zorder=zorder))
    ax.plot([cx - scale * 0.45, cx - scale * 0.1, cx + scale * 0.5],
            [cy - scale * 0.02, cy - scale * 0.4, cy + scale * 0.35],
            color="white", linewidth=3.2, solid_capstyle="round",
            solid_joinstyle="round", zorder=zorder + 1)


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
            va="center", fontsize=8.0, color=GRAY, style="italic", zorder=zorder + 2)


def polymer_chain(center, scale, zorder=6):
    cx, cy = center
    n = 7
    xs = np.linspace(-1.35, 1.35, n) * scale
    ys = np.array([0.42 if i % 2 == 0 else -0.42 for i in range(n)]) * scale
    pts = list(zip(cx + xs, cy + ys))
    for i in range(len(pts) - 1):
        ax.plot([pts[i][0], pts[i + 1][0]], [pts[i][1], pts[i + 1][1]],
                 color=NAVY2, linewidth=3.2, zorder=zorder, solid_capstyle="round")
    for i, (x, y) in enumerate(pts):
        col = GOLD2 if i % 2 == 0 else TEAL2
        ax.add_patch(Circle((x, y), scale * 0.22, facecolor=col, edgecolor="white",
                             linewidth=1.3, zorder=zorder + 1))


def gas_molecule_row(center, scale, zorder=6):
    cx, cy = center
    labels = ["He", "H$_2$", "O$_2$", "N$_2$", "CO$_2$", "CH$_4$"]
    n = len(labels)
    xs = np.linspace(-2.6, 2.6, n) * scale * 0.55
    for x, lab in zip(xs, labels):
        ax.add_patch(Circle((cx + x, cy), scale * 0.34, facecolor=TEAL2,
                             edgecolor="white", linewidth=1.1, zorder=zorder))
        ax.text(cx + x, cy - scale * 0.68, lab, ha="center", va="top", fontsize=7.4,
                color=GRAY, fontweight="bold", zorder=zorder + 1)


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

# Panel 1: INPUT
shadow_card((p1x, py), pw, ph)
header_strip((p1x, py + ph - 0.64), pw, NAVY, "INPUT: LITERATURE-COMPILED PALS DATASET")

positron_icon((p1x + pw / 2, py + 8.35), 0.62)
ax.text(p1x + pw / 2, py + 6.95,
        "423 measurements, 115 polymer/source/\natmosphere combinations, 20 source papers",
        ha="center", va="center", fontsize=9.0, color=GRAY, style="italic", linespacing=1.3)

divider((p1x + 0.4, py + 6.35), pw - 0.8)
ax.text(p1x + pw / 2, py + 6.0, "14 polymer families, 8 permeant gases",
        ha="center", fontsize=9.0, color=INK, fontweight="bold")
gas_molecule_row((p1x + pw / 2, py + 5.0), 1.0)

divider((p1x + 0.4, py + 3.95), pw - 0.8)
ax.text(p1x + pw / 2, py + 3.6, "Composition dominated by two families",
        ha="center", fontsize=9.0, color=INK, fontweight="bold")
stat_chip((p1x + pw / 2 - pw * 0.24, py + 2.65), pw * 0.4, 1.05, "57%",
          "Polyimide\n(241 rows)", NAVY2)
stat_chip((p1x + pw / 2 + pw * 0.24, py + 2.65), pw * 0.4, 1.05, "23%",
          "PIM\n(99 rows)", TEAL2)

divider((p1x + 0.4, py + 1.5), pw - 0.8)
ax.text(p1x + pw / 2, py + 0.9,
        "Each record pairs PALS free-volume observables\n"
        r"($\tau_3$, $I_3$, $R_3$, FFV) with a measured gas"
        "\npermeability and its measurement protocol",
        ha="center", va="center", fontsize=8.1, color=GRAY, linespacing=1.4)

# Panel 2: METHOD
shadow_card((p2x, py), pw, ph)
header_strip((p2x, py + ph - 0.64), pw, TEAL, "METHOD: A 23-MODEL ML BENCHMARK")

network_icon((p2x + pw / 2, py + 8.3), 0.85)
ax.text(p2x + pw / 2, py + 6.95,
        "18 classical/ensemble + 5 neural-network families,\nunder polymer-level grouped 5-fold CV",
        ha="center", va="center", fontsize=8.6, color=GRAY, style="italic", linespacing=1.3)

divider((p2x + 0.4, py + 6.35), pw - 0.8)
ax.text(p2x + pw / 2, py + 6.0, r"Benchmark $R^2$ ($\log_{10}$ Barrer scale)",
        ha="center", fontsize=9.0, color=INK, fontweight="bold")
fidelity_bars((p2x + pw / 2, py + 4.6), pw - 0.9, 1.3,
              [0.945, 0.944, 0.942, 0.941],
              ["DeepEns.", "CatBoost", "XGBoost", "LightGBM"],
              [GOLD2, NAVY2, TEAL2, NAVY2], fmt="{:.3f}")

divider((p2x + 0.4, py + 3.1), pw - 0.8)
ax.text(p2x + pw / 2, py + 2.75, "Source-level cluster-bootstrap 95% CI",
        ha="center", fontsize=8.8, color=INK, fontweight="bold")
stat_chip((p2x + pw / 2, py + 1.75), pw * 0.62, 1.05, "0.884 - 0.972",
          "best model (DeepEnsemble, 5xMLP)", GOLD)

divider((p2x + 0.4, py + 0.95), pw - 0.8)
ax.text(p2x + pw / 2, py + 0.5,
        "Even plain linear regression reaches R²=0.72,\nconsistent with free-volume theory's\napproximately log-linear form",
        ha="center", va="center", fontsize=7.8, color=GRAY, linespacing=1.4, style="italic")

# Panel 3: DISCOVERY
shadow_card((p3x, py), pw, ph)
header_strip((p3x, py + ph - 0.64), pw, GOLD, "DISCOVERY: FREE VOLUME PREDICTS PERMEABILITY")

check_badge((p3x + pw / 2 - pw * 0.28, py + 8.4), 0.32, GREEN)
check_badge((p3x + pw / 2 + pw * 0.28, py + 8.4), 0.32, GREEN)
ax.text(p3x + pw / 2 - pw * 0.28, py + 7.8, "Strong within-family\naccuracy", ha="center", va="top",
        fontsize=8.0, color=INK, fontweight="bold", linespacing=1.25)
ax.text(p3x + pw / 2 + pw * 0.28, py + 7.8, "Rich attribution +\nuncertainty suite", ha="center", va="top",
        fontsize=8.0, color=INK, fontweight="bold", linespacing=1.25)

divider((p3x + 0.4, py + 6.75), pw - 0.8)
ax.text(p3x + pw / 2, py + 6.4, "Top attributed descriptors (SHAP)",
        ha="center", fontsize=9.0, color=INK, fontweight="bold")
donut((p3x + pw / 2 - pw * 0.27, py + 5.2), 0.58, 0.48, GOLD2, label_fs=10.5)
donut((p3x + pw / 2 + pw * 0.27, py + 5.2), 0.58, 0.34, TEAL2, label_fs=10.5)
ax.text(p3x + pw / 2 - pw * 0.27, py + 4.3, "gas kinetic\ndiameter", ha="center", va="top",
        fontsize=7.6, color=GRAY, linespacing=1.2)
ax.text(p3x + pw / 2 + pw * 0.27, py + 4.3, "polymer family\n(PIM)", ha="center", va="top",
        fontsize=7.6, color=GRAY, linespacing=1.2)

divider((p3x + 0.4, py + 3.55), pw - 0.8)
ax.text(p3x + pw / 2, py + 3.2, r"PALS observables $\tau_3$, $R_3$, FFV",
        ha="center", fontsize=8.8, color=INK, fontweight="bold")
ax.text(p3x + pw / 2, py + 2.55,
        "rank consistently among the next most\ninfluential features across CatBoost,\nXGBoost, and RandomForest (Spearman ρ 0.63-0.74)",
        ha="center", va="center", fontsize=7.9, color=GRAY, linespacing=1.4)

divider((p3x + 0.4, py + 1.55), pw - 0.8)
ax.text(p3x + pw / 2, py + 0.95,
        "A full uncertainty-quantification, sensitivity,\nablation, and robustness suite accompanies\nevery benchmark number reported",
        ha="center", va="center", fontsize=7.9, color=GRAY, linespacing=1.4, style="italic")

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

fig.savefig("figures/graphical_abstract_Version1.png", dpi=280, bbox_inches="tight", facecolor=BG)
print("wrote figures/graphical_abstract_Version1.png")
