"""
Study-design schematic figure: a simple, clean box-and-arrow pipeline
diagram summarizing the four stages of this project (literature
compilation, feature construction, ML benchmark, validation regimes).

Pure drawing script -- reads only small summary numbers already computed
elsewhere (no retraining), so it runs directly in a few seconds.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent))
from label_lib import harsh_color

BASE = Path(__file__).resolve().parent
FIG = BASE / "figures"

raw_df = pd.read_csv(BASE / "data" / "pals_permeability_MODELING_READY.csv", dtype=str, keep_default_na=False)
n_rows = len(raw_df)
n_families = raw_df["polymer_family"].nunique()
n_sources = raw_df["source_doi"].nunique()
n_gases = raw_df["gas"].nunique()

STAGE_COLOR = ["#2d7dd2", "#f4a261", "#2ecc71", "#9b5de5"]

def rounded_box(ax, xy, w, h, color, title, lines, title_fs=12.5, body_fs=10.5):
    x, y = xy
    box = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                  linewidth=1.3, edgecolor=harsh_color(color, target_lightness=0.30),
                                  facecolor=harsh_color(color, target_lightness=0.92, min_saturation=0.35),
                                  zorder=2)
    ax.add_patch(box)
    header = mpatches.FancyBboxPatch((x, y + h - h * 0.30), w, h * 0.30,
                                     boxstyle="round,pad=0.0,rounding_size=0.12",
                                     linewidth=0, facecolor=harsh_color(color), zorder=3)
    ax.add_patch(header)
    ax.text(x + w / 2, y + h - h * 0.15, title, ha="center", va="center",
           fontsize=title_fs, fontweight="bold", color="white", zorder=4)
    body_top = y + h - h * 0.38
    line_gap = (h * 0.62) / max(len(lines), 1)
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, body_top - i * line_gap, ln, ha="center", va="top",
               fontsize=body_fs, color="#1a202c", zorder=4)

def arrow(ax, p0, p1, color="#1a202c"):
    ax.annotate("", xy=p1, xytext=p0,
               arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2,
                               shrinkA=2, shrinkB=2, mutation_scale=22, connectionstyle="arc3,rad=0.0"))

fig, ax = plt.subplots(figsize=(14, 6.2))
ax.set_xlim(0, 19); ax.set_ylim(0, 7.2); ax.axis("off")

box_w, box_h = 3.9, 5.4
gap = 0.85
x0 = 0.3
xs = [x0 + i * (box_w + gap) for i in range(4)]
y0 = 0.9

rounded_box(ax, (xs[0], y0), box_w, box_h, STAGE_COLOR[0], "1. Literature compilation",
           [f"{n_sources} independent literature sources", f"{n_families} polymer families",
            f"{n_rows} rows (polymer x gas", "x atmosphere)", "every value: real,", "published PALS + Pperm data"])
rounded_box(ax, (xs[1], y0), box_w, box_h, STAGE_COLOR[1], "2. Feature construction",
           [r"PALS: $\tau_3,\tau_4,I_3,I_4,R_3,R_4$,", "FFV", "Protocol: fitting program,",
            "lifetime model, atmosphere", "(treated as real inputs,", "not confounds to remove)", f"{n_gases} gases as categorical"])
rounded_box(ax, (xs[2], y0), box_w, box_h, STAGE_COLOR[2], "3. ML benchmark",
           ["23 model families:", "18 classical/ensemble +", "5 neural-network-family",
            "Group-aware 5-fold CV", "(grouped by polymer sample)", "Source-level cluster", "bootstrap for CIs"])
rounded_box(ax, (xs[3], y0), box_w, box_h, STAGE_COLOR[3], "4. Validation regimes",
           ["Polymer-level grouped CV", "(headline performance)", "Strict source-level", "held-out CV (leakage check)",
            "Cross-family (OOD)", "transfer test", "(train one family,", "test another)"])

for i in range(3):
    arrow(ax, (xs[i] + box_w + 0.08, y0 + box_h / 2), (xs[i + 1] - 0.08, y0 + box_h / 2))

ax.text(9.5, 6.9, "Study design: from literature-compiled PALS free-volume data to a multi-model gas-permeability benchmark",
       ha="center", va="top", fontsize=13.5, fontweight="bold", color="#1a202c")

rect = mpatches.FancyBboxPatch((0.05, 0.05), 18.9, 7.1, boxstyle="round,pad=0.0,rounding_size=0.05",
                               linewidth=1.4, edgecolor="#1a202c", facecolor="none", zorder=10)
ax.add_patch(rect)

fig.tight_layout()
fig.savefig(FIG / "study_design_schematic.png", dpi=220)
plt.close(fig)
print("wrote figures/study_design_schematic.png")
