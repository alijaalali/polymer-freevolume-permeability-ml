"""
Cross-model feature-importance agreement check: do different model
families agree on which features matter for predicting permeability from
PALS/free-volume descriptors?

The existing SHAP/permutation-importance analysis (05_core_additions.py)
used ONE model (CatBoost) for interpretation. This script fits four
models spanning genuinely distinct families -- tree boosting (CatBoost,
XGBoost), tree bagging (RandomForest), and a neural network (sklearn
MLPRegressor) -- on the SAME 80/20 group-aware holdout split used there,
computes permutation importance for each, and reports pairwise agreement
(Spearman rank correlation over the full importance vector, and top-10
feature-set Jaccard overlap).

Lightweight (four model fits + permutation importance on a 423-row
dataset, well under a minute) -- runs directly in a few seconds, same as
the "quick refit" steps in 07b_fix_pdp_and_shap.py.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
import catboost as cb
import xgboost as xgb

import sys
sys.path.insert(0, str(Path(__file__).parent))
from features_lib import load_clean, build_features, BASE

MODELS_DIR = BASE / "models"

df_strict = load_clean("strict")
X_df, y, groups, source_groups, feature_names, df_full = build_features(df_strict)
X = X_df.values.astype(float)

# Same split as the dedicated CatBoost interpretation fit in
# 05_core_additions.py, for an apples-to-apples comparison.
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
train_idx, test_idx = next(gss.split(X, y, groups=groups))
scaler = StandardScaler()
X_tr = scaler.fit_transform(X[train_idx]); X_te = scaler.transform(X[test_idx])
y_tr, y_te = y[train_idx], y[test_idx]

models = {
    "CatBoost": cb.CatBoostRegressor(n_estimators=400, depth=5, learning_rate=0.05, random_seed=0, verbose=False),
    "XGBoost": xgb.XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05, random_state=0, verbosity=0),
    "RandomForest": RandomForestRegressor(n_estimators=400, max_depth=8, random_state=0, n_jobs=-1),
    "ANN (MLP)": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=2000, random_state=0, early_stopping=True),
}

importances, r2s = {}, {}
for name, model in models.items():
    model.fit(X_tr, y_tr)
    r2s[name] = float(model.score(X_te, y_te))
    perm = permutation_importance(model, X_te, y_te, n_repeats=20, random_state=0, scoring="r2")
    importances[name] = perm.importances_mean
    print(f"{name}: holdout R2={r2s[name]:.3f}")

imp_df = pd.DataFrame(importances, index=feature_names)
imp_df.index.name = "feature"
imp_df.to_csv(MODELS_DIR / "cross_model_feature_importance.csv")

model_names = list(models.keys())
agree_rows = []
for i in range(len(model_names)):
    for j in range(i + 1, len(model_names)):
        a, b = model_names[i], model_names[j]
        rho, p = spearmanr(imp_df[a], imp_df[b])
        top10_a = set(imp_df[a].sort_values(ascending=False).head(10).index)
        top10_b = set(imp_df[b].sort_values(ascending=False).head(10).index)
        jaccard = len(top10_a & top10_b) / len(top10_a | top10_b)
        agree_rows.append(dict(model_a=a, model_b=b, spearman_rho=rho, spearman_p=p,
                                top10_jaccard=jaccard, R2_a=r2s[a], R2_b=r2s[b]))
agree_df = pd.DataFrame(agree_rows)
agree_df.to_csv(MODELS_DIR / "cross_model_feature_agreement.csv", index=False)
print("\n=== Pairwise cross-model feature-importance agreement ===")
print(agree_df.to_string(index=False))

# Full symmetric Spearman matrix, for a heatmap.
mat = pd.DataFrame(np.eye(len(model_names)), index=model_names, columns=model_names)
jac_mat = pd.DataFrame(np.eye(len(model_names)), index=model_names, columns=model_names)
for _, row in agree_df.iterrows():
    mat.loc[row["model_a"], row["model_b"]] = row["spearman_rho"]
    mat.loc[row["model_b"], row["model_a"]] = row["spearman_rho"]
    jac_mat.loc[row["model_a"], row["model_b"]] = row["top10_jaccard"]
    jac_mat.loc[row["model_b"], row["model_a"]] = row["top10_jaccard"]
mat.to_csv(MODELS_DIR / "cross_model_feature_agreement_matrix.csv")
jac_mat.to_csv(MODELS_DIR / "cross_model_feature_agreement_jaccard_matrix.csv")

# Top-10 features per model, side by side, for a human-readable table.
top10_table = pd.DataFrame({name: imp_df[name].sort_values(ascending=False).head(10).index.tolist()
                             for name in model_names})
top10_table.index = [f"Rank {i+1}" for i in range(10)]
top10_table.to_csv(MODELS_DIR / "cross_model_top10_features.csv")

with open(MODELS_DIR / "cross_model_feature_agreement_summary.json", "w") as f:
    json.dump({"model_holdout_R2": r2s,
                "mean_spearman_rho": float(agree_df["spearman_rho"].mean()),
                "mean_top10_jaccard": float(agree_df["top10_jaccard"].mean())}, f, indent=2)

print(f"\nMean pairwise Spearman rho: {agree_df['spearman_rho'].mean():.3f}")
print(f"Mean pairwise top-10 Jaccard overlap: {agree_df['top10_jaccard'].mean():.3f}")
