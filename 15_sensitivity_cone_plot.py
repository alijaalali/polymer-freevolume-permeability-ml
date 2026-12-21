"""
3D cone-spike rendering of the global Sobol sensitivity indices: one
cone per feature/index-type cell, spiking up from a flat floor plane
with its tip exactly at the value, each cone's color giving its index
type (first-order S1 vs. total-order ST, given once in a legend).
Feature-name labels are real, axis-attached x-tick labels (rotated),
not floating text placed by hand near the floor.

Pure post-processing of the already-saved Sobol sensitivity CSV
(models/sensitivity_sobol_approx.csv) -- no retraining.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text as mtext
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.patches as mpatches
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent))
from label_lib import clean_label

BASE = Path("/glade/work/ajalali/33 - PALS-FreeVolume-GasPermeability-ML-project")
MODELS = BASE / "models"
FIG = BASE / "figures"

N_FEATURES = 8
X_SPACING = 2.9
S1_COLOR = "#2166ac"
ST_COLOR = "#b2182b"
LABEL_ROTATION = -55

SHORT_LABEL = {
    "gas_kinetic_diameter_A": "Gas kinetic diameter",
    "polymer_family_PIM": "Family: PIM",
    "R3_angstrom_value": "$R_3$ hole radius",
    "R4_angstrom_value_was_missing": "$R_4$ radius (missing flag)",
    "lifetime_component_model_clean_4-component": "Lifetime model",
    "R4_angstrom_value": "$R_4$ radius",
    "polymer_family_Polyimide": "Family: Polyimide",
    "FFV_percent_value": "Fractional free volume",
}


def _cone(ax, x0, y0, z0, height, radius=0.30, n_theta=48, color="#4393c3", alpha=0.92, zorder=5):
    """Draw one 3D cone: circular base at z0, apex at z0+height."""
    theta = np.linspace(0, 2 * np.pi, n_theta)
    xs = x0 + radius * np.cos(theta)
    ys = y0 + radius * np.sin(theta)
    apex = (x0, y0, z0 + height)
    side_faces = [[(xs[i], ys[i], z0), (xs[i + 1], ys[i + 1], z0), apex]
                  for i in range(n_theta - 1)]
    base_face = [(xs[i], ys[i], z0) for i in range(n_theta)]
    poly = Poly3DCollection(side_faces + [base_face], facecolor=color,
                             edgecolor="#333333", linewidths=0.15, alpha=alpha,
                             zorder=zorder)
    ax.add_collection3d(poly)


def main():
    df = pd.read_csv(MODELS / "sensitivity_sobol_approx.csv")
    df = df.sort_values("ST_total_order", ascending=False).head(N_FEATURES).reset_index(drop=True)
    feat_labels = [SHORT_LABEL.get(f, clean_label(f)) for f in df["feature"]]

    fig = plt.figure(figsize=(13.0, 9.0))
    ax = fig.add_subplot(111, projection="3d")
    ax.computed_zorder = False

    n = len(df)
    x_pos = [i * X_SPACING for i in range(n)]
    xx, yy = np.meshgrid([-1.1, x_pos[-1] + 1.1], [-0.8, 1.8])
    ax.plot_surface(xx, yy, np.zeros_like(xx), color="#dddddd", alpha=0.3, zorder=0)

    y_pos = {"S1": 0, "ST": 1}
    s1_vals, st_vals = [], []
    for i, row in df.iterrows():
        xi = x_pos[i]
        s1_val, st_val = max(row["S1_first_order"], 0.0), max(row["ST_total_order"], 0.0)
        s1_vals.append(s1_val); st_vals.append(st_val)
        _cone(ax, xi, y_pos["S1"], 0.0, s1_val, color=S1_COLOR)
        _cone(ax, xi, y_pos["ST"], 0.0, st_val, color=ST_COLOR)

    zmax = max(max(s1_vals), max(st_vals)) + 0.08
    ax.set_xlim(-1.1, x_pos[-1] + 1.1)
    ax.set_ylim(-0.8, 1.8)
    ax.set_zlim(0, zmax)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(feat_labels, fontsize=10.5, rotation=LABEL_ROTATION, ha="left")
    ax.tick_params(axis="x", pad=0)
    ax.set_yticks([])
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("none")
    ax.set_zlabel("Sobol sensitivity index", labelpad=10, fontsize=11)
    ax.tick_params(axis="z", labelsize=9.5)
    ax.set_title(f"Global Sobol sensitivity, top {n} features\n(first-order vs. total-order index)", pad=0, fontsize=13)
    ax.view_init(elev=20, azim=-60)

    handles = [mpatches.Patch(color=S1_COLOR, label="First-order index $S_1$"),
               mpatches.Patch(color=ST_COLOR, label="Total-order index $S_T$")]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 0.95), fontsize=13.5, frameon=False)
    fig.tight_layout()

    # Tip-value labels, placed as genuine 2D Text artists at the already-
    # projected screen position of each cone's apex, so their `rotation`
    # is honored exactly (a plain ax.text(x,y,z,...) 3D-text call ignores
    # `rotation`) and reads at the same angle as the x-tick labels below.
    fig.canvas.draw()
    for i in range(n):
        xi = x_pos[i]
        for val, y, color in ((s1_vals[i], y_pos["S1"], S1_COLOR), (st_vals[i], y_pos["ST"], ST_COLOR)):
            if val < 0.02:
                continue
            tx, ty, _ = proj3d._scale_proj_transform(
                np.array([xi]), np.array([float(y)]), np.array([val + 0.02 * zmax]), ax)
            label = mtext.Text(tx[0], ty[0], f"{val:.2f}", rotation=LABEL_ROTATION, ha="left", va="bottom",
                                fontsize=12.0, fontweight="bold", color=color, transform=ax.transData, zorder=10)
            ax.add_artist(label)

    fig.savefig(FIG / "sensitivity_cone_plot.png", dpi=220)
    plt.close(fig)
    print("wrote figures/sensitivity_cone_plot.png")


if __name__ == "__main__":
    main()
