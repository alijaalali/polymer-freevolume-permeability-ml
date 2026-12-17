"""Regenerate partial_dependence_top5.png and shap_importance_top15.png with
clean (no-underscore) labels, correct panel layout (PDP: 2-per-row, last
odd panel centered/full-width; single curve -> black), consistent with the
rest of the figure set. Refits the same dedicated CatBoost holdout model
used in 05_core_additions.py (fast, <1s)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import partial_dependence
import catboost as cb
import shap

import sys
sys.path.insert(0, str(Path(__file__).parent))
from features_lib import load_clean, build_features, BASE
from label_lib import R2, LOG10, PRETTY, GAS_SUBSCRIPT, gas_label, clean_label, clean_value

FIG = BASE / "figures"
BLACK = "#1a1a1a"
PALETTE = ["#2d7dd2", "#e84855", "#2ecc71", "#f4a261", "#9b5de5"]

def make_grid(n, panel_size=(4.5, 4)):
    ncols = 2
    n_full_rows = n // 2
    has_odd = n % 2 == 1
    n_rows = n_full_rows + (1 if has_odd else 0)
    fig = plt.figure(figsize=(panel_size[0] * ncols, panel_size[1] * n_rows))
    gs = GridSpec(n_rows, ncols, figure=fig)
    axes = []
    for r in range(n_full_rows):
        for c in range(ncols):
            axes.append(fig.add_subplot(gs[r, c]))
    if has_odd:
        axes.append(fig.add_subplot(gs[n_full_rows, :]))
    return fig, axes

df_strict = load_clean("strict")
X_df, y, groups, source_groups, feature_names, df_full = build_features(df_strict)
X = X_df.values.astype(float)

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
train_idx, test_idx = next(gss.split(X, y, groups=groups))
scaler = StandardScaler()
X_tr = scaler.fit_transform(X[train_idx])
y_tr = y[train_idx]

model = cb.CatBoostRegressor(n_estimators=400, depth=5, learning_rate=0.05, random_seed=0, verbose=False)
model.fit(X_tr, y_tr)

# ---------------- SHAP (clean labels, single panel) ----------------
X_te = scaler.transform(X[test_idx])
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_te)
mean_abs_shap = np.abs(shap_values).mean(axis=0)
shap_imp = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs_shap}).sort_values(
    "mean_abs_shap", ascending=False).head(15)

fig, ax = plt.subplots(figsize=(8, 6.5))
ax.barh([clean_label(f) for f in shap_imp["feature"]][::-1], shap_imp["mean_abs_shap"][::-1], color="#2d7dd2")
ax.set_xlabel(f"Mean absolute SHAP value ({LOG10} Barrer)")
ax.set_title("SHAP feature importance (top 15)")
fig.tight_layout(); fig.savefig(FIG / "shap_importance_top15.png", dpi=200); plt.close(fig)
print("Regenerated shap_importance_top15.png with clean labels.")

# ---------------- Partial dependence (2-per-row, last centered, black) ----------------
pdp_features = ["gas_kinetic_diameter_A", "R3_angstrom_value", "R4_angstrom_value",
                "tau3_ns_value", "FFV_percent_value"]
pdp_features = [f for f in pdp_features if f in feature_names]
fig, axes = make_grid(len(pdp_features), panel_size=(5, 4.5))
X_tr_arr = X_tr
for ax, feat in zip(axes, pdp_features):
    idx = feature_names.index(feat)
    pd_result = partial_dependence(model, X_tr_arr, [idx], kind="average", grid_resolution=30)
    # grid is in STANDARDIZED units; convert back to original units for a readable x-axis
    col_mean, col_std = X[:, idx].mean(), X[:, idx].std()
    grid_orig = pd_result["grid_values"][0] * (col_std if col_std > 0 else 1.0) + col_mean
    ax.plot(grid_orig, pd_result["average"][0], color="#1a1a1a", linewidth=2)
    ax.set_xlabel(clean_label(feat))
    ax.set_ylabel(f"{LOG10} permeability (Barrer)")
    ax.set_title(clean_label(feat))
fig.suptitle("Partial dependence (top 5 features)", y=1.02)
fig.tight_layout(); fig.savefig(FIG / "partial_dependence_top5.png", dpi=200, bbox_inches="tight"); plt.close(fig)
print("Regenerated partial_dependence_top5.png with clean labels, black curves, 2-per-row + centered layout.")
