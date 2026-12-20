"""
SHAP pairwise feature-interaction-value heatmap, top-10 features by mean
|SHAP value|, for the best tree-based model (CatBoost) -- the same
headline attribution model already used for shap_importance_top15.png.
Refits the identical dedicated CatBoost holdout model used in
07b_fix_pdp_and_shap.py (fast, <1s), then extends it to pairwise
interaction form, restricted to this one model family because SHAP
interaction values are a TreeExplainer-specific capability (the overall
best model, a 5-member deep ensemble, has no equivalent native
interaction decomposition).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
import catboost as cb
import shap

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from features_lib import load_clean, build_features
from label_lib import clean_label

BASE = Path(__file__).resolve().parent
MODELS_DIR = BASE / "models"
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

df_strict = load_clean("strict")
X_df, y, groups, paper_groups, feature_names, df_full = build_features(df_strict)
X = X_df.values.astype(float)

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
train_idx, test_idx = next(gss.split(X, y, groups=groups))
scaler = StandardScaler()
X_tr = scaler.fit_transform(X[train_idx])
y_tr = y[train_idx]
X_te = scaler.transform(X[test_idx])

model = cb.CatBoostRegressor(n_estimators=400, depth=5, learning_rate=0.05, random_seed=0, verbose=False)
model.fit(X_tr, y_tr)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_te)
mean_abs_shap = np.abs(shap_values).mean(axis=0)
top10_idx = np.argsort(mean_abs_shap)[::-1][:10]
top10 = [feature_names[i] for i in top10_idx]

interaction_values = explainer.shap_interaction_values(X_te)  # (n, p, p)
inter_sub = interaction_values[:, top10_idx, :][:, :, top10_idx]
mean_abs_inter = np.abs(inter_sub).mean(axis=0)

labels = [clean_label(f) for f in top10]
inter_df = pd.DataFrame(mean_abs_inter, index=labels, columns=labels)
inter_df.to_csv(MODELS_DIR / "shap_interaction_top10.csv")
print(inter_df.round(3).to_string())

fig, ax = plt.subplots(figsize=(11.5, 10.0))
im = ax.imshow(mean_abs_inter, cmap="viridis")
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=11)
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=11)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, f"{mean_abs_inter[i, j]:.3f}", ha="center", va="center", fontsize=10,
                color="white" if mean_abs_inter[i, j] < mean_abs_inter.max() * 0.6 else "black")
cbar = fig.colorbar(im, ax=ax, label="Mean |SHAP interaction value|", fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=11)
cbar.set_label("Mean |SHAP interaction value|", fontsize=12)
ax.set_title(f"SHAP pairwise feature-interaction strength, top-10 features\n"
             f"CatBoost, held-out test split ($n$={len(test_idx)})", fontsize=13)
fig.tight_layout()
fig.savefig(FIG_DIR / "shap_interaction_top10.png", dpi=200, bbox_inches="tight")
print("saved figures/shap_interaction_top10.png")
