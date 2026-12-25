"""
The main benchmark (04_train_benchmark.py) reports fixed-hyperparameter CV
performance for all 23 model families, with no hyperparameter tuning. For
the top-4 competing families (CatBoost, XGBoost, LightGBM, DeepEnsemble_5xMLP)
this script adds a proper nested grouped cross-validation:

  outer loop:  GroupKFold(5), groups = source_doi || polymer_name  (identical
               grouping to 04_train_benchmark.py, for direct comparability)
  inner loop:  GroupKFold(3) computed WITHIN each outer-training fold only
               (never touches the outer test fold) -- used purely to select
               the best hyperparameter combo from a small fixed grid, then
               that combo is refit on the FULL outer-training fold and
               evaluated once on the untouched outer test fold.

This gives an honest, leakage-free estimate of what each model's performance
would be if hyperparameters were tuned per the standard nested-CV discipline,
instead of the hand-picked fixed values used in the main benchmark.

Also performs a paired source-paper cluster bootstrap (same 2000-resample
pattern as the bottom of 04_train_benchmark.py, but PAIRED: each bootstrap
draw's SAME resampled papers are used to score every model, so the
differences between models on that draw are a true paired comparison, not
two independently-resampled CIs) for CatBoost vs XGBoost, CatBoost vs
DeepEnsemble, XGBoost vs DeepEnsemble (and LightGBM pairs) on R2.

Outputs:
  models/nested_cv_oof_predictions.csv
  models/nested_cv_best_hyperparams_per_fold.json
  tables/table_nested_cv_results.csv / .md
  tables/table_paired_model_comparison.md

No new atomistic/simulation calculations -- this is pure re-analysis of the
existing modeling-ready CSV with the existing feature pipeline.
"""
import json
import itertools
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import torch
import torch.nn as nn

torch.manual_seed(0)
np.random.seed(0)

base = Path(__file__).resolve().parent
df = pd.read_csv(base / "data" / "pals_permeability_MODELING_READY.csv", dtype=str, keep_default_na=False)

# ---------------- Reconstruct features exactly as in 04_train_benchmark.py ----------------
numeric_feature_cols_raw = [
    "tau3_ns_value", "I3_percent_value", "tau4_ns_value", "I4_percent_value",
    "R3_angstrom_value", "R4_angstrom_value", "FFV_percent_value",
    "PALS_temperature_C_value", "permeability_temperature_C_value",
    "permeability_pressure_atm_value", "gas_kinetic_diameter_A",
]
for c in numeric_feature_cols_raw:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["log10_permeability_barrer"] = pd.to_numeric(df["log10_permeability_barrer"], errors="coerce")
df = df.dropna(subset=["log10_permeability_barrer"]).reset_index(drop=True)

binary_flag_cols = ["has_6FDA","has_CF3_or_fluorinated","has_triptycene","has_spiro_contorted",
                    "is_thermally_rearranged","has_sulfone","has_silicon","is_crosslinked","is_aged_or_treated"]
for c in binary_flag_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

categorical_cols = ["polymer_family", "fitting_program_clean", "lifetime_component_model_clean",
                    "measurement_atmosphere_clean", "FFV_method_clean", "gas"]

X_num = df[numeric_feature_cols_raw].copy()
for c in numeric_feature_cols_raw:
    miss = X_num[c].isna()
    df[c + "_was_missing"] = miss.astype(int)
    if miss.any():
        X_num[c] = X_num[c].fillna(X_num[c].median())
missing_ind_cols = [c + "_was_missing" for c in numeric_feature_cols_raw]

X_cat = pd.get_dummies(df[categorical_cols], prefix=categorical_cols, dummy_na=False)

X = pd.concat([X_num.reset_index(drop=True),
               df[missing_ind_cols].reset_index(drop=True),
               df[binary_flag_cols].reset_index(drop=True),
               X_cat.reset_index(drop=True)], axis=1)
X = X.values.astype(float)
y = df["log10_permeability_barrer"].values.astype(float)

groups = (df["source_doi"].astype(str) + "||" + df["polymer_name"].astype(str)).values
paper_groups = df["source_doi"].astype(str).values

print(f"Dataset: {len(df)} rows, {X.shape[1]} features, "
      f"{len(np.unique(groups))} distinct (paper, polymer) groups, "
      f"{len(np.unique(paper_groups))} distinct papers")

N_OUTER = 5
N_INNER = 3

# ======================= DeepEnsemble (reused exactly from 04_train_benchmark.py) =======================
class PlainANN(nn.Module):
    def __init__(self, d_in, width=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, width), nn.ReLU(),
            nn.Linear(width, width // 2), nn.ReLU(),
            nn.Linear(width // 2, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

def train_deep_ensemble(X_train, y_train, X_val, d_in, width=64, epochs=300, weight_decay=1e-4,
                         lr=1e-3, n_members=5):
    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32)
    Xv = torch.tensor(X_val, dtype=torch.float32)
    preds = []
    for m in range(n_members):
        torch.manual_seed(m)
        model = PlainANN(d_in, width=width)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.MSELoss()
        model.train()
        for ep in range(epochs):
            opt.zero_grad()
            pred = model(Xt)
            loss = loss_fn(pred, yt)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            preds.append(model(Xv).numpy())
    return np.mean(preds, axis=0)

# ======================= Small, real hyperparameter grids (per model) =======================
CATBOOST_GRID = [dict(depth=d, learning_rate=lr, n_estimators=n)
                  for d in (4, 5, 6) for lr in (0.03, 0.05, 0.1) for n in (300, 400, 600)]
XGBOOST_GRID = [dict(max_depth=d, learning_rate=lr, n_estimators=n)
                 for d in (4, 5, 6) for lr in (0.03, 0.05, 0.1) for n in (300, 400, 600)]
LIGHTGBM_GRID = [dict(max_depth=d, learning_rate=lr, n_estimators=n)
                  for d in (4, 5, 6) for lr in (0.03, 0.05, 0.1) for n in (300, 400, 600)]
DEEPENSEMBLE_GRID = [
    dict(width=64, epochs=300, weight_decay=1e-4),
    dict(width=64, epochs=200, weight_decay=1e-3),
    dict(width=32, epochs=300, weight_decay=1e-4),
    dict(width=128, epochs=200, weight_decay=1e-4),
]

def fit_predict_catboost(params, X_tr, y_tr, X_te):
    m = cb.CatBoostRegressor(n_estimators=params["n_estimators"], depth=params["depth"],
                              learning_rate=params["learning_rate"], random_seed=0, verbose=False)
    m.fit(X_tr, y_tr)
    return m.predict(X_te)

def fit_predict_xgboost(params, X_tr, y_tr, X_te):
    m = xgb.XGBRegressor(n_estimators=params["n_estimators"], max_depth=params["max_depth"],
                          learning_rate=params["learning_rate"], subsample=0.8, colsample_bytree=0.8,
                          random_state=0, verbosity=0)
    m.fit(X_tr, y_tr)
    return m.predict(X_te)

def fit_predict_lightgbm(params, X_tr, y_tr, X_te):
    m = lgb.LGBMRegressor(n_estimators=params["n_estimators"], max_depth=params["max_depth"],
                           learning_rate=params["learning_rate"], subsample=0.8, colsample_bytree=0.8,
                           min_child_samples=5, random_state=0, verbosity=-1)
    m.fit(X_tr, y_tr)
    return m.predict(X_te)

def fit_predict_deepensemble(params, X_tr, y_tr, X_te, d_in):
    return train_deep_ensemble(X_tr, y_tr, X_te, d_in, width=params["width"],
                                epochs=params["epochs"], weight_decay=params["weight_decay"])

MODEL_SPECS = {
    "CatBoost": (CATBOOST_GRID, fit_predict_catboost),
    "XGBoost": (XGBOOST_GRID, fit_predict_xgboost),
    "LightGBM": (LIGHTGBM_GRID, fit_predict_lightgbm),
    "DeepEnsemble_5xMLP": (DEEPENSEMBLE_GRID, None),  # handled specially (needs d_in)
}

def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

# ======================= Nested CV =======================
gkf_outer = GroupKFold(n_splits=N_OUTER)
oof_preds = {name: np.full(len(y), np.nan) for name in MODEL_SPECS}
best_hparams_log = {name: [] for name in MODEL_SPECS}

for fold_i, (train_idx, test_idx) in enumerate(gkf_outer.split(X, y, groups=groups)):
    print(f"\n=== Outer fold {fold_i+1}/{N_OUTER}: train={len(train_idx)}, test={len(test_idx)} ===")
    X_train_outer_raw = X[train_idx]
    y_train_outer = y[train_idx]
    groups_train_outer = groups[train_idx]
    X_test_outer_raw = X[test_idx]
    y_test_outer = y[test_idx]

    n_inner_groups = len(np.unique(groups_train_outer))
    n_inner_splits = min(N_INNER, n_inner_groups)
    gkf_inner = GroupKFold(n_splits=n_inner_splits)

    for model_name, (grid, fit_fn) in MODEL_SPECS.items():
        print(f"  -- inner-CV hyperparameter selection for {model_name} ({len(grid)} combos) --")
        inner_scores = []
        for combo in grid:
            inner_oof = np.full(len(y_train_outer), np.nan)
            for inner_tr_idx, inner_val_idx in gkf_inner.split(X_train_outer_raw, y_train_outer,
                                                                 groups=groups_train_outer):
                scaler_in = StandardScaler()
                Xi_tr = scaler_in.fit_transform(X_train_outer_raw[inner_tr_idx])
                Xi_val = scaler_in.transform(X_train_outer_raw[inner_val_idx])
                yi_tr = y_train_outer[inner_tr_idx]
                if model_name == "DeepEnsemble_5xMLP":
                    pred = fit_predict_deepensemble(combo, Xi_tr, yi_tr, Xi_val, Xi_tr.shape[1])
                else:
                    pred = fit_fn(combo, Xi_tr, yi_tr, Xi_val)
                inner_oof[inner_val_idx] = pred
            valid = ~np.isnan(inner_oof)
            score = r2_score(y_train_outer[valid], inner_oof[valid])
            inner_scores.append(score)

        best_idx = int(np.nanargmax(inner_scores))
        best_combo = grid[best_idx]
        best_hparams_log[model_name].append({"outer_fold": fold_i, "best_params": best_combo,
                                               "inner_R2": float(inner_scores[best_idx])})
        print(f"     best combo for {model_name}: {best_combo} (inner R2={inner_scores[best_idx]:.4f})")

        # Refit on FULL outer-training fold with the selected combo; evaluate on outer test fold.
        scaler_out = StandardScaler()
        Xo_tr = scaler_out.fit_transform(X_train_outer_raw)
        Xo_te = scaler_out.transform(X_test_outer_raw)
        if model_name == "DeepEnsemble_5xMLP":
            pred_outer = fit_predict_deepensemble(best_combo, Xo_tr, y_train_outer, Xo_te, Xo_tr.shape[1])
        else:
            pred_outer = MODEL_SPECS[model_name][1](best_combo, Xo_tr, y_train_outer, Xo_te)
        oof_preds[model_name][test_idx] = pred_outer

with open(base / "models" / "nested_cv_best_hyperparams_per_fold.json", "w") as f:
    json.dump(best_hparams_log, f, indent=2)

# ======================= Aggregate nested-CV OOF metrics =======================
def compute_metrics(y_true, y_pred):
    resid = y_true - y_pred
    mae = np.mean(np.abs(resid))
    rmse = np.sqrt(np.mean(resid ** 2))
    r2 = r2_score(y_true, y_pred)
    return dict(R2=r2, MAE=mae, RMSE=rmse)

summary_rows = []
for name, preds in oof_preds.items():
    valid = ~np.isnan(preds)
    m = compute_metrics(y[valid], preds[valid])
    m["model"] = name
    m["n_valid"] = int(valid.sum())
    summary_rows.append(m)

nested_summary = pd.DataFrame(summary_rows).sort_values("R2", ascending=False)
tables_dir = base / "tables"
tables_dir.mkdir(exist_ok=True)
nested_summary.to_csv(tables_dir / "table_nested_cv_results.csv", index=False)

# Compare against the existing (non-nested, fixed-hyperparameter) benchmark numbers
nonnested = pd.read_csv(base / "models" / "benchmark_summary_log10scale.csv")
nonnested = nonnested.set_index("model")

md = ["# Nested grouped cross-validation results\n",
      "Outer: GroupKFold(5) on (source_doi, polymer_name). Inner: GroupKFold(3) within each "
      "outer-training fold only, used to select hyperparameters from a small fixed grid "
      "(27 combos for CatBoost/XGBoost/LightGBM; 4 combos for DeepEnsemble_5xMLP), then refit on "
      "the full outer-training fold and evaluated once on the untouched outer test fold.\n",
      "| Model | Nested R2 | Nested MAE | Nested RMSE | Non-nested R2 (fixed hyperparams) | "
      "Non-nested MAE | Delta R2 |",
      "|---|---|---|---|---|---|---|"]
for _, row in nested_summary.iterrows():
    name = row["model"]
    nn_r2 = nonnested.loc[name, "R2"]
    nn_mae = nonnested.loc[name, "MAE"]
    md.append(f"| {name} | {row['R2']:.4f} | {row['MAE']:.4f} | {row['RMSE']:.4f} | "
              f"{nn_r2:.4f} | {nn_mae:.4f} | {row['R2'] - nn_r2:+.4f} |")
(tables_dir / "table_nested_cv_results.md").write_text("\n".join(md) + "\n")
print("\n=== Nested CV summary ===")
print(nested_summary.to_string(index=False))

# Save OOF predictions
oof_df = pd.DataFrame(oof_preds)
oof_df["y_true_log10"] = y
oof_df["source_doi"] = paper_groups
oof_df["polymer_name"] = df["polymer_name"].values
oof_df["gas"] = df["gas"].values
oof_df.to_csv(base / "models" / "nested_cv_oof_predictions.csv", index=False)

# ======================= Paired source-paper cluster bootstrap on nested-CV OOF predictions =======================
model_names = list(MODEL_SPECS.keys())
rng = np.random.default_rng(0)
unique_papers = np.unique(paper_groups)
N_BOOT = 2000

# Precompute, for each model, a dict paper -> (y_true, y_pred) rows (using valid nested OOF preds)
valid_mask_all = np.all([~np.isnan(oof_preds[m]) for m in model_names], axis=0)
boot_base = pd.DataFrame({"paper": paper_groups[valid_mask_all], "y_true": y[valid_mask_all]})
for m in model_names:
    boot_base[m] = oof_preds[m][valid_mask_all]

paper_to_rowidx = {p: np.where(boot_base["paper"].values == p)[0] for p in unique_papers}

boot_r2 = {m: [] for m in model_names}
for b in range(N_BOOT):
    sampled_papers = rng.choice(unique_papers, size=len(unique_papers), replace=True)
    idx = np.concatenate([paper_to_rowidx[p] for p in sampled_papers])
    y_true_b = boot_base["y_true"].values[idx]
    ss_tot = np.sum((y_true_b - y_true_b.mean()) ** 2)
    for m in model_names:
        y_pred_b = boot_base[m].values[idx]
        ss_res = np.sum((y_true_b - y_pred_b) ** 2)
        boot_r2[m].append(1 - ss_res / ss_tot if ss_tot > 0 else np.nan)

boot_r2_arr = {m: np.array(v) for m, v in boot_r2.items()}

md2 = ["# Paired source-paper cluster-bootstrap model comparison\n",
       "Same 2000-resample source-paper cluster bootstrap as the main benchmark "
       "(04_train_benchmark.py), but PAIRED: every bootstrap draw's resampled set of papers is "
       "used to score every model on that SAME draw, so the reported difference-in-R2 CIs are a "
       "true paired comparison (not two independently resampled CIs naively subtracted).\n",
       "Scores computed on the nested-CV out-of-fold predictions.\n",
       "| Model | Point R2 | 95% CI (R2) |",
       "|---|---|---|"]
for m in model_names:
    lo, hi = np.percentile(boot_r2_arr[m], [2.5, 97.5])
    point = nested_summary.set_index("model").loc[m, "R2"]
    md2.append(f"| {m} | {point:.4f} | [{lo:.4f}, {hi:.4f}] |")

md2.append("\n## Pairwise paired differences (model A - model B), same bootstrap draws\n")
md2.append("| Pair | Mean Delta R2 | 95% CI (Delta R2) | Excludes zero? |")
md2.append("|---|---|---|---|")
pairs = list(itertools.combinations(model_names, 2))
pairwise_results = {}
for a, b in pairs:
    diff = boot_r2_arr[a] - boot_r2_arr[b]
    lo, hi = np.percentile(diff, [2.5, 97.5])
    excludes_zero = (lo > 0) or (hi < 0)
    pairwise_results[f"{a}_vs_{b}"] = {"mean_diff": float(diff.mean()), "ci_lo": float(lo),
                                         "ci_hi": float(hi), "excludes_zero": bool(excludes_zero)}
    verdict = "YES (distinguishable)" if excludes_zero else "no (not distinguishable)"
    md2.append(f"| {a} vs {b} | {diff.mean():+.4f} | [{lo:+.4f}, {hi:+.4f}] | {verdict} |")

(tables_dir / "table_paired_model_comparison.md").write_text("\n".join(md2) + "\n")

with open(base / "models" / "paired_bootstrap_comparison.json", "w") as f:
    json.dump(pairwise_results, f, indent=2)

print("\n=== Paired bootstrap pairwise comparison ===")
for k, v in pairwise_results.items():
    print(f"  {k}: mean_diff={v['mean_diff']:+.4f}, 95% CI=[{v['ci_lo']:+.4f}, {v['ci_hi']:+.4f}], "
          f"excludes_zero={v['excludes_zero']}")

print("\nDone. Wrote: nested_cv_oof_predictions.csv, nested_cv_best_hyperparams_per_fold.json, "
      "table_nested_cv_results.csv/.md, table_paired_model_comparison.md, "
      "paired_bootstrap_comparison.json")
