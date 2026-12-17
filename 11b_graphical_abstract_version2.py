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
    while fs > 7.0 and text_width_data(number, fs) > w - 0.15:
        fs -= 0.4
    ax.text(cx, cy + h * 0.14, number, ha="center", va="center", fontsize=fs,
            fontweight="bold", color=color, zorder=zorder + 1)
    ax.text(cx, cy - h * 0.3, label, ha="center", va="center", fontsize=7.4,
            color=GRAY, zorder=zorder + 1, linespacing=1.15)


def positron_icon(center, scale, zorder=6):
    cx, cy = center
    ax.add_patch(Circle((cx, cy), scale * 0.95, facecolor="#f7fafc",
                         edgecolor=NAVY2, linewidth=1.6, zorder=zorder, linestyle="--"))
    ax.add_patch(Circle((cx, cy), scale * 0.22, facecolor=GOLD2,
                         edgecolor="white", linewidth=1.1, zorder=zorder + 1))
    for ang in (35, 215):
        dx = np.cos(np.radians(ang)) * scale * 1.35
        dy = np.sin(np.radians(ang)) * scale * 1.35
        ax.annotate("", xy=(cx + dx, cy + dy), xytext=(cx, cy),
                    arrowprops=dict(arrowstyle="-|>", color=RED2, lw=2.0,
                                     shrinkA=2, shrinkB=0), zorder=zorder + 2)


def donut(center, radius, frac, color, zorder=6, label_fs=11.0):
    cx, cy = center
    ax.add_patch(Wedge((cx, cy), radius, 0, 360, width=radius * 0.36,
                        facecolor=MUTED, edgecolor="white", linewidth=1.0, zorder=zorder))
    theta = 360 * frac
    ax.add_patch(Wedge((cx, cy), radius, 90 - theta, 90, width=radius * 0.36,
                        facecolor=color, edgecolor="white", linewidth=1.0, zorder=zorder + 1))
    ax.text(cx, cy, f"{frac * 100:.0f}%", ha="center", va="center", fontsize=label_fs,
            fontweight="bold", color=INK, zorder=zorder + 2)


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
                fontsize=7.2, fontweight="bold", color=INK, zorder=zorder + 1)
        ax.text(bx2 + bw / 2, base - 0.14, lab, ha="center", va="top",
                fontsize=6.8, fontweight="bold", color=INK, zorder=zorder + 1, linespacing=1.15)


def check_badge(center, scale, color=GREEN, zorder=8):
    cx, cy = center
    ax.add_patch(Circle((cx, cy), scale, facecolor=color, edgecolor="white",
                         linewidth=2.0, zorder=zorder))
    ax.plot([cx - scale * 0.45, cx - scale * 0.1, cx + scale * 0.5],
            [cy - scale * 0.02, cy - scale * 0.4, cy + scale * 0.35],
            color="white", linewidth=3.2, solid_capstyle="round",
            solid_joinstyle="round", zorder=zorder + 1)


def network_icon(center, scale, zorder=6):
    cx, cy = center
    layers = [3, 4, 2]
    xoff = np.linspace(-1.0, 1.0, len(layers)) * scale
    coords = []
    for xi, n in zip(xoff, layers):
        ys = np.linspace(-0.8, 0.8, n) * scale
        coords.append([(cx + xi, cy + y) for y in ys])
    for a, b in zip(coords[:-1], coords[1:]):
        for (x0, y0) in a:
            for (x1, y1) in b:
                ax.plot([x0, x1], [y0, y1], color=MUTED, linewidth=0.8, zorder=zorder)
    colors_cycle = [NAVY2, TEAL2, GOLD2]
    for layer, col in zip(coords, colors_cycle):
        for (x, y) in layer:
            ax.add_patch(Circle((x, y), scale * 0.15, facecolor=col, edgecolor="white",
                                 linewidth=1.0, zorder=zorder + 1))


# Title
ax.text(9.5, 11.35, "FREE-VOLUME HOLES AS PREDICTORS OF POLYMER GAS PERMEABILITY",
        ha="center", va="center", fontsize=17.5, fontweight="bold", color=NAVY)
ax.plot([2.2, 16.8], [10.93, 10.93], color=GOLD2, linewidth=2.4, solid_capstyle="round")

margin = 0.35
content_top = 10.75
py = 0.6
band_h = 3.4
vgap = 0.5
row_h = content_top - band_h - vgap - py
band_y = py + row_h + vgap
band_w = 19.0 - 2 * margin
bx = margin

hgap = 0.6
card_w = (band_w - hgap) / 2
m_x = margin
d_x = margin + card_w + hgap

# Top band: INPUT
shadow_card((bx, band_y), band_w, band_h)
header_strip((bx, band_y + band_h - 0.64), band_w, NAVY, "INPUT: LITERATURE-COMPILED PALS DATASET")

sub_margin, sub_gap = 0.4, 0.35
sub_w = (band_w - 2 * sub_margin - 2 * sub_gap) / 3
c1 = bx + sub_margin + sub_w / 2
c2 = c1 + sub_w + sub_gap
c3 = c2 + sub_w + sub_gap

positron_icon((c1, band_y + 1.95), 0.5)
ax.text(c1, band_y + 0.75,
        "423 measurements, 115 polymer/source/\natmosphere combinations, 20 source\npapers, 14 families, 8 gases",
        ha="center", va="center", fontsize=7.9, color=GRAY, style="italic", linespacing=1.3)

ax.plot([c1 + sub_w / 2 + sub_gap / 2, c1 + sub_w / 2 + sub_gap / 2],
        [band_y + 0.3, band_y + band_h - 0.84], color="#e2e8f0", linewidth=1.4, zorder=5)
ax.plot([c2 + sub_w / 2 + sub_gap / 2, c2 + sub_w / 2 + sub_gap / 2],
        [band_y + 0.3, band_y + band_h - 0.84], color="#e2e8f0", linewidth=1.4, zorder=5)

ax.text(c2, band_y + band_h - 1.0, "Composition by family",
        ha="center", fontsize=7.9, color=INK, fontweight="bold")
donut((c2 - sub_w * 0.22, band_y + 1.3), 0.52, 0.57, NAVY2, label_fs=9.0)
donut((c2 + sub_w * 0.22, band_y + 1.3), 0.52, 0.23, TEAL2, label_fs=9.0)
ax.text(c2 - sub_w * 0.22, band_y + 0.55, "Polyimide", ha="center", fontsize=7.2, color=GRAY)
ax.text(c2 + sub_w * 0.22, band_y + 0.55, "PIM", ha="center", fontsize=7.2, color=GRAY)

ax.text(c3, band_y + 1.1,
        r"Each record pairs PALS observables"
        "\n"
        r"($\tau_3$, $I_3$, $R_3$, FFV) with a measured"
        "\ngas permeability and protocol\n(fitting program, atmosphere)",
        ha="center", va="center", fontsize=7.6, color=GRAY, linespacing=1.3)

# Lower-left card: METHOD
shadow_card((m_x, py), card_w, row_h)
header_strip((m_x, py + row_h - 0.64), card_w, TEAL, "METHOD: A 23-MODEL ML BENCHMARK")

m_top = py + row_h
icon_y = m_top - 0.64 - 0.85
network_icon((m_x + card_w / 2, icon_y), 0.75)
label_y = icon_y - 0.85
ax.text(m_x + card_w / 2, label_y,
        "18 classical/ensemble + 5 neural-network families,\npolymer-level grouped 5-fold cross-validation",
        ha="center", va="top", fontsize=8.1, color=INK, fontweight="bold", linespacing=1.2)

div1_y = label_y - 1.0
divider((m_x + 0.4, div1_y), card_w - 0.8)

chip_w, chip_h = card_w * 0.44, 0.85
row1_y = div1_y - 0.6
ax.text(m_x + card_w / 2, div1_y + 0.3, r"Benchmark $R^2$ ($\log_{10}$ Barrer)",
        ha="center", fontsize=8.1, color=INK, fontweight="bold")
stat_chip((m_x + card_w * 0.27, row1_y), chip_w, chip_h, "0.945", "DeepEnsemble (5xMLP)", GOLD)
stat_chip((m_x + card_w * 0.73, row1_y), chip_w, chip_h, "0.944", "CatBoost", NAVY2)

div2_y = row1_y - 0.55
divider((m_x + 0.4, div2_y), card_w - 0.8)
row2_y = div2_y - 0.55
stat_chip((m_x + card_w * 0.27, row2_y), chip_w, chip_h, "0.884-0.972",
          "source-level bootstrap 95% CI", GOLD)
stat_chip((m_x + card_w * 0.73, row2_y), chip_w, chip_h, "0.72",
          "plain linear regression R²", TEAL)

div3_y = row2_y - 0.5
text_y = div3_y - 0.3
divider((m_x + 0.4, div3_y), card_w - 0.8)
ax.text(m_x + card_w / 2, text_y,
        "A log-linear floor this high is exactly what\nfree-volume theory predicts for glassy-polymer transport",
        ha="center", va="center", fontsize=7.7, color=GRAY, linespacing=1.35, style="italic")

# Lower-right card: DISCOVERY
shadow_card((d_x, py), card_w, row_h)
header_strip((d_x, py + row_h - 0.64), card_w, GOLD, "DISCOVERY: FREE VOLUME PREDICTS PERMEABILITY")

d_top = py + row_h
d_head1_y = d_top - 0.64 - 0.5
check_badge((d_x + card_w / 2 - card_w * 0.26, d_head1_y), 0.3, GREEN)
check_badge((d_x + card_w / 2 + card_w * 0.26, d_head1_y), 0.3, GREEN)
ax.text(d_x + card_w / 2 - card_w * 0.26, d_head1_y - 0.55,
        "Strong within-family\naccuracy", ha="center", va="top", fontsize=7.9,
        color=INK, fontweight="bold", linespacing=1.2)
ax.text(d_x + card_w / 2 + card_w * 0.26, d_head1_y - 0.55,
        "Rich attribution +\nUQ suite", ha="center", va="top", fontsize=7.9,
        color=INK, fontweight="bold", linespacing=1.2)

d_div2_y = d_head1_y - 1.35
divider((d_x + 0.4, d_div2_y), card_w - 0.8)

d_head2_y = d_div2_y - 0.4
row_y2 = d_head2_y - 0.95
ax.text(d_x + card_w / 2, d_head2_y, "Top attributed descriptors (SHAP)",
        ha="center", fontsize=8.5, color=INK, fontweight="bold")
stat_chip((d_x + card_w * 0.27, row_y2), chip_w, chip_h, "gas diam.",
          "kinetic diameter, top-ranked feature", GOLD)
stat_chip((d_x + card_w * 0.73, row_y2), chip_w, chip_h, r"$\tau_3$, $R_3$, FFV",
          "PALS observables rank next", TEAL)

d_div3_y = row_y2 - 0.55
d_text_y = d_div3_y - 0.45
divider((d_x + 0.4, d_div3_y), card_w - 0.8)
ax.text(d_x + card_w / 2, d_text_y,
        "Tree ensembles agree closely on feature ranking\n(Spearman ρ 0.63-0.74); a full sensitivity, ablation,\nand uncertainty suite accompanies every result",
        ha="center", va="center", fontsize=7.6, color=GRAY, linespacing=1.3, style="italic")

# Forked flow arrows
fork_origin = (9.5, band_y - 0.04)
a1 = FancyArrowPatch(fork_origin, (m_x + card_w / 2, py + row_h + 0.06),
                      arrowstyle="-|>", mutation_scale=20, linewidth=3.2,
                      color=NAVY, zorder=5, shrinkA=2, shrinkB=5,
                      connectionstyle="arc3,rad=0.0")
a2 = FancyArrowPatch(fork_origin, (d_x + card_w / 2, py + row_h + 0.06),
                      arrowstyle="-|>", mutation_scale=20, linewidth=3.2,
                      color=TEAL, zorder=5, shrinkA=2, shrinkB=5,
                      connectionstyle="arc3,rad=0.0")
ax.add_patch(a1)
ax.add_patch(a2)

# Bottom ribbon
ax.add_patch(FancyBboxPatch((0.35, 0.05), 18.3, 0.56, boxstyle="round,pad=0,rounding_size=0.18",
                             facecolor=NAVY, linewidth=0, zorder=4))
ax.text(9.5, 0.33,
        "Positron-annihilation free-volume descriptors predict gas permeability (R²=0.94) across 14 polymer families and 8 gases",
        ha="center", va="center", fontsize=10.6, color="white", fontweight="bold", zorder=5)

ax.add_patch(Rectangle((0.06, 0.06), 19.0 - 0.12, 11.8 - 0.12, fill=False,
                        edgecolor="black", linewidth=3.2, zorder=1000))

fig.savefig("figures/graphical_abstract_Version2.png", dpi=280,
            bbox_inches="tight", facecolor=BG)
print("wrote figures/graphical_abstract_Version2.png")
