"""
Core supplementary analyses built on top of the main benchmark:
 1. Barrer-scale metrics for every model (MAPE/SMAPE deliberately omitted --
    on a log10-transformed target near zero they are not interpretable, so
    they are excluded from every reported summary).
 2. Per-gas performance breakdown.
 3. SHAP + permutation importance + partial dependence plots (CatBoost,
    single group-aware 80/20 holdout fit dedicated to interpretation).
 4. Applicability-domain (Williams plot: leverage vs standardized residual).
 5. Secondary analysis: does the free-volume CHARACTERIZATION METHOD itself
    (PALS vs Bondi vs simulation vs density) bias the apparent
    permeability relationship? (broad 484-row dataset)
 6. Subgroup / slice analysis (family, protocol, atmosphere, decade).
 7. Error / failure-mode analysis (worst predictions, inspected by hand).
 8. Data-leakage / confounder check: polymer-level vs strict SOURCE-level
    held-out CV, to quantify how much (if any) of the headline performance
    could come from a model recognizing a literature source's protocol
    fingerprint rather than learning real structure-property relationships.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance, partial_dependence
import catboost as cb
import shap

import sys
sys.path.insert(0, str(Path(__file__).parent))
from features_lib import load_clean, build_features, BASE

FIG = BASE / "figures"
FIG.mkdir(exist_ok=True)
MODELS_DIR = BASE / "models"

def compute_metrics(y_true, y_pred, y_train_for_mase):
    resid = y_true - y_pred
    mae = np.mean(np.abs(resid))
    rmse = np.sqrt(np.mean(resid ** 2))
    ss_res = np.sum(resid ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    mad = np.median(np.abs(resid))
    naive_mae = np.mean(np.abs(np.diff(np.sort(y_train_for_mase))))
    naive_mae = naive_mae if naive_mae > 0 else 1e-9
    mase_v = mae / naive_mae
    return dict(R2=r2, MAE=mae, RMSE=rmse, MASE=mase_v, MAD=mad)

# =================================================================
# 1. BARRER-SCALE METRICS for every model (from existing OOF predictions)
# =================================================================
oof = pd.read_csv(MODELS_DIR / "oof_predictions_all_models.csv")
model_cols = [c for c in oof.columns if c not in ("y_true_log10", "source_doi", "polymer_name", "gas")]
y_true_log10 = oof["y_true_log10"].values
y_true_barrer = 10 ** y_true_log10

barrer_rows, log10_rows = [], []
for m in model_cols:
    pred_log10 = oof[m].values
    valid = ~np.isnan(pred_log10)
    if valid.sum() == 0:
        continue
    pred_barrer = 10 ** pred_log10
    mb = compute_metrics(y_true_barrer[valid], pred_barrer[valid], y_true_barrer[valid])
    mb["model"] = m; mb["n_valid"] = int(valid.sum())
    barrer_rows.append(mb)
    ml = compute_metrics(y_true_log10[valid], pred_log10[valid], y_true_log10[valid])
    ml["model"] = m; ml["n_valid"] = int(valid.sum())
    log10_rows.append(ml)

barrer_df = pd.DataFrame(barrer_rows).sort_values("R2", ascending=False)
log10_df = pd.DataFrame(log10_rows).sort_values("R2", ascending=False)
barrer_df.to_csv(MODELS_DIR / "benchmark_summary_BARRERscale.csv", index=False)
log10_df.to_csv(MODELS_DIR / "benchmark_summary_log10scale_NO_MAPE.csv", index=False)
print("=== Barrer-scale summary (top 5) ===")
print(barrer_df.head(5).to_string(index=False))

# =================================================================
# 2. PER-GAS BREAKDOWN (top 3 models by log10 R2)
# =================================================================
top3 = log10_df.head(3)["model"].tolist()
gas_rows = []
for m in top3:
    pred = oof[m].values
    valid = ~np.isnan(pred)
    sub = oof.loc[valid, ["gas"]].copy()
    sub["y_true_log10"] = y_true_log10[valid]
    sub["pred_log10"] = pred[valid]
    for gas, g in sub.groupby("gas"):
        if len(g) < 4:
            continue
        met = compute_metrics(g["y_true_log10"].values, g["pred_log10"].values, g["y_true_log10"].values)
        met_b = compute_metrics(10 ** g["y_true_log10"].values, 10 ** g["pred_log10"].values, 10 ** g["y_true_log10"].values)
        gas_rows.append(dict(model=m, gas=gas, n=len(g), R2_log10=met["R2"], MAE_log10=met["MAE"],
                              R2_barrer=met_b["R2"], MAE_barrer=met_b["MAE"]))
gas_df = pd.DataFrame(gas_rows)
gas_df.to_csv(MODELS_DIR / "per_gas_breakdown.csv", index=False)
print("\n=== Per-gas breakdown (top 3 models) ===")
print(gas_df.to_string(index=False))

# =================================================================
# 3-4-7-8. Dedicated CatBoost fit for SHAP / permutation importance / PDP /
#          Williams-plot AD / error analysis / leakage check
# =================================================================
df_strict = load_clean("strict")
X_df, y, groups, source_groups, feature_names, df_full = build_features(df_strict)
X = X_df.values.astype(float)

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
train_idx, test_idx = next(gss.split(X, y, groups=groups))
scaler = StandardScaler()
X_tr = scaler.fit_transform(X[train_idx]); X_te = scaler.transform(X[test_idx])
y_tr, y_te = y[train_idx], y[test_idx]

model = cb.CatBoostRegressor(n_estimators=400, depth=5, learning_rate=0.05, random_seed=0, verbose=False)
model.fit(X_tr, y_tr)
pred_te = model.predict(X_te)
holdout_metrics = compute_metrics(y_te, pred_te, y_tr)
print(f"\nDedicated CatBoost 80/20 group-holdout fit (for SHAP/PDP/AD/error analysis): R2={holdout_metrics['R2']:.3f}")

# ---- SHAP ----
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_te)
mean_abs_shap = np.abs(shap_values).mean(axis=0)
shap_imp = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs_shap}).sort_values(
    "mean_abs_shap", ascending=False)
shap_imp.to_csv(MODELS_DIR / "shap_feature_importance.csv", index=False)
print("\n=== Top 15 SHAP features ===")
print(shap_imp.head(15).to_string(index=False))

plt.figure(figsize=(7, 6))
top_n = shap_imp.head(15)
plt.barh(top_n["feature"][::-1], top_n["mean_abs_shap"][::-1], color="#2d7dd2")
plt.xlabel("mean |SHAP value| (log10 Barrer)")
plt.title("CatBoost SHAP feature importance (top 15)")
plt.tight_layout()
plt.savefig(FIG / "shap_importance_top15.png", dpi=200)
plt.close()

# ---- Permutation importance (on held-out test fold) ----
perm = permutation_importance(model, X_te, y_te, n_repeats=30, random_state=0, scoring="r2")
perm_df = pd.DataFrame({"feature": feature_names, "perm_importance_mean": perm.importances_mean,
                        "perm_importance_std": perm.importances_std}).sort_values(
    "perm_importance_mean", ascending=False)
perm_df.to_csv(MODELS_DIR / "permutation_importance.csv", index=False)
print("\n=== Top 10 permutation-importance features ===")
print(perm_df.head(10).to_string(index=False))

# ---- Partial dependence plots (top 5 SHAP features that are continuous numeric) ----
numeric_candidates = [f for f in shap_imp["feature"] if f in
                       ["tau3_ns_value","I3_percent_value","tau4_ns_value","I4_percent_value",
                        "R3_angstrom_value","R4_angstrom_value","FFV_percent_value",
                        "gas_kinetic_diameter_A","PALS_temperature_C_value"]]
pdp_features = numeric_candidates[:5]
fig, axes = plt.subplots(1, len(pdp_features), figsize=(4 * len(pdp_features), 4))
if len(pdp_features) == 1:
    axes = [axes]
X_tr_df = pd.DataFrame(X_tr, columns=feature_names)
for ax, feat in zip(axes, pdp_features):
    idx = feature_names.index(feat)
    pd_result = partial_dependence(model, X_tr_df.values, [idx], kind="average", grid_resolution=30)
    ax.plot(pd_result["grid_values"][0], pd_result["average"][0])
    ax.set_xlabel(feat); ax.set_ylabel("log10(Barrer)")
plt.tight_layout()
plt.savefig(FIG / "partial_dependence_top5.png", dpi=200)
plt.close()
print(f"\nPDP computed for: {pdp_features}")

# =================================================================
# 4. APPLICABILITY DOMAIN -- Williams plot (leverage vs standardized residual)
# =================================================================
X_full_std = StandardScaler().fit_transform(X)
# Hat matrix leverage using full (train) design matrix, pseudo-inverse for stability
XtX_inv = np.linalg.pinv(X_full_std.T @ X_full_std)
leverage = np.einsum("ij,jk,ik->i", X_full_std, XtX_inv, X_full_std)
p = X_full_std.shape[1]; n = X_full_std.shape[0]
h_star = 3 * p / n

best_oof_model = log10_df.iloc[0]["model"]
oof_best = oof[best_oof_model].values
resid_all = y_true_log10 - oof_best
valid_resid = ~np.isnan(resid_all)
std_resid = np.full(len(y_true_log10), np.nan)
std_resid[valid_resid] = (resid_all[valid_resid] - np.nanmean(resid_all)) / np.nanstd(resid_all)

ad_df = pd.DataFrame({"polymer_name": df_full["polymer_name"], "source_doi": df_full["source_doi"],
                      "gas": df_full["gas"], "leverage": leverage, "h_star": h_star,
                      "std_residual": std_resid, "model_used": best_oof_model})
ad_df["outside_AD"] = (ad_df["leverage"] > h_star) | (ad_df["std_residual"].abs() > 3)
ad_df.to_csv(MODELS_DIR / "applicability_domain_williams.csv", index=False)
print(f"\n=== Applicability domain (Williams plot, h* = {h_star:.3f}) ===")
print(f"Points outside AD: {ad_df['outside_AD'].sum()} / {len(ad_df)}")

plt.figure(figsize=(7, 6))
colors = np.where(ad_df["outside_AD"], "crimson", "#2d7dd2")
plt.scatter(ad_df["leverage"], ad_df["std_residual"], c=colors, alpha=0.7, edgecolor="k", linewidth=0.3)
plt.axvline(h_star, color="gray", linestyle="--", label=f"h* = {h_star:.3f}")
plt.axhline(3, color="gray", linestyle=":"); plt.axhline(-3, color="gray", linestyle=":")
plt.xlabel("Leverage (hat value)"); plt.ylabel("Standardized residual")
plt.title(f"Williams plot -- applicability domain ({best_oof_model})")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "williams_plot_AD.png", dpi=200)
plt.close()

# =================================================================
# 5. SECONDARY ANALYSIS -- does FFV characterization METHOD itself bias the relationship?
# =================================================================
df_broad = load_clean("broad")
Xb_df, yb, groupsb, source_groupsb, feat_b, df_broad_full = build_features(df_broad)
Xb = Xb_df.values.astype(float)

method_results = []
for method_name, subset_df in df_broad_full.groupby("FFV_method_clean"):
    if len(subset_df) < 20 or subset_df["source_doi"].nunique() < 2:
        continue
    sub_idx = subset_df.index.values
    Xs = Xb[sub_idx]; ys = yb[sub_idx]; gs = groupsb[sub_idx]
    if len(np.unique(gs)) < 5:
        continue
    gkf2 = GroupKFold(n_splits=min(5, len(np.unique(gs))))
    preds = np.full(len(ys), np.nan)
    for tr, te in gkf2.split(Xs, ys, groups=gs):
        sc = StandardScaler(); Xtr2 = sc.fit_transform(Xs[tr]); Xte2 = sc.transform(Xs[te])
        m2 = cb.CatBoostRegressor(n_estimators=300, depth=4, learning_rate=0.05, random_seed=0, verbose=False)
        m2.fit(Xtr2, ys[tr])
        preds[te] = m2.predict(Xte2)
    valid2 = ~np.isnan(preds)
    met = compute_metrics(ys[valid2], preds[valid2], ys[valid2])
    method_results.append(dict(FFV_method=method_name, n_rows=len(ys), n_sources=subset_df["source_doi"].nunique(),
                                R2=met["R2"], MAE=met["MAE"]))

# Also: fit the FULL broad-dataset model (all methods pooled, FFV_method_clean as a one-hot feature)
gkf_full = GroupKFold(n_splits=5)
preds_full = np.full(len(yb), np.nan)
for tr, te in gkf_full.split(Xb, yb, groups=groupsb):
    sc = StandardScaler(); Xtr2 = sc.fit_transform(Xb[tr]); Xte2 = sc.transform(Xb[te])
    m3 = cb.CatBoostRegressor(n_estimators=400, depth=5, learning_rate=0.05, random_seed=0, verbose=False)
    m3.fit(Xtr2, yb[tr])
    preds_full[te] = m3.predict(Xte2)
valid3 = ~np.isnan(preds_full)
pooled_metrics = compute_metrics(yb[valid3], preds_full[valid3], yb[valid3])
method_results.append(dict(FFV_method="ALL_POOLED_with_method_as_feature", n_rows=len(yb),
                            n_sources=df_broad_full["source_doi"].nunique(),
                            R2=pooled_metrics["R2"], MAE=pooled_metrics["MAE"]))
method_df = pd.DataFrame(method_results)
method_df.to_csv(MODELS_DIR / "ffv_method_bias_analysis.csv", index=False)
print("\n=== FFV-method-bias secondary analysis (broad dataset) ===")
print(method_df.to_string(index=False))

# Is FFV_method_clean itself an important feature in the pooled model? (shap on final fold's model)
explainer_b = shap.TreeExplainer(m3)
Xb_last_te = StandardScaler().fit(Xb[tr]).transform(Xb[te])
shap_b = explainer_b.shap_values(Xb_last_te)
mean_abs_shap_b = np.abs(shap_b).mean(axis=0)
method_feat_mask = [f.startswith("FFV_method_clean_") for f in feat_b]
method_feat_importance = float(np.sum(mean_abs_shap_b[method_feat_mask])) if any(method_feat_mask) else 0.0
total_importance = float(np.sum(mean_abs_shap_b))
print(f"\nFFV_method_clean one-hot features' combined SHAP importance share: "
      f"{method_feat_importance / total_importance * 100:.1f}% of total (pooled broad-data model)")

# =================================================================
# 6. SUBGROUP / SLICE ANALYSIS
# =================================================================
oof_best_df = pd.DataFrame({
    "polymer_family": df_full["polymer_family"], "lifetime_component_model_clean": df_full["lifetime_component_model_clean"],
    "measurement_atmosphere_clean": df_full["measurement_atmosphere_clean"],
    "source_citation": df_full["source_citation"],
    "y_true": y_true_log10, "y_pred": oof_best})
import re as _re
def extract_year(s):
    m = _re.search(r"(19|20)\d{2}", str(s))
    return int(m.group(0)) if m else np.nan
oof_best_df["year"] = oof_best_df["source_citation"].map(extract_year)
oof_best_df["decade"] = (oof_best_df["year"] // 10 * 10)

slice_rows = []
for slicer in ["polymer_family", "lifetime_component_model_clean", "measurement_atmosphere_clean", "decade"]:
    for val, g in oof_best_df.groupby(slicer):
        valid_g = g.dropna(subset=["y_true", "y_pred"])
        if len(valid_g) < 5:
            continue
        met = compute_metrics(valid_g["y_true"].values, valid_g["y_pred"].values, valid_g["y_true"].values)
        slice_rows.append(dict(slice_type=slicer, slice_value=val, n=len(valid_g), R2=met["R2"], MAE=met["MAE"]))
slice_df = pd.DataFrame(slice_rows)
slice_df.to_csv(MODELS_DIR / "subgroup_slice_analysis.csv", index=False)
print("\n=== Subgroup/slice analysis (best model, log10 scale) ===")
print(slice_df.to_string(index=False))

# =================================================================
# 7. ERROR / FAILURE-MODE ANALYSIS
# =================================================================
err_df = pd.DataFrame({
    "polymer_name": df_full["polymer_name"], "polymer_family": df_full["polymer_family"],
    "gas": df_full["gas"], "source_doi": df_full["source_doi"],
    "y_true_log10": y_true_log10, "y_pred_log10": oof_best})
err_df["abs_resid_log10"] = (err_df["y_true_log10"] - err_df["y_pred_log10"]).abs()
err_df = err_df.sort_values("abs_resid_log10", ascending=False)
err_df.head(20).to_csv(MODELS_DIR / "worst_predictions_top20.csv", index=False)
print("\n=== Worst 20 predictions (log10-Barrer absolute residual) ===")
print(err_df.head(20).to_string(index=False))
print("\nWorst-prediction family distribution:")
print(err_df.head(20)["polymer_family"].value_counts().to_string())

# =================================================================
# 8. DATA-LEAKAGE / CONFOUNDER CHECK -- strict source-level holdout vs polymer-level
# =================================================================
gkf_source = GroupKFold(n_splits=5)
preds_source_level = np.full(len(y), np.nan)
for tr, te in gkf_source.split(X, y, groups=source_groups):
    sc = StandardScaler(); Xtr2 = sc.fit_transform(X[tr]); Xte2 = sc.transform(X[te])
    m4 = cb.CatBoostRegressor(n_estimators=400, depth=5, learning_rate=0.05, random_seed=0, verbose=False)
    m4.fit(Xtr2, y[tr])
    preds_source_level[te] = m4.predict(Xte2)
valid4 = ~np.isnan(preds_source_level)
source_level_metrics = compute_metrics(y[valid4], preds_source_level[valid4], y[valid4])

# the equivalent CatBoost under the main polymer-level grouping (for apples-to-apples comparison)
oof_catboost_polymer_level = oof["CatBoost"].values
valid5 = ~np.isnan(oof_catboost_polymer_level)
polymer_level_metrics = compute_metrics(y_true_log10[valid5], oof_catboost_polymer_level[valid5], y_true_log10[valid5])

leakage_check = dict(
    polymer_level_R2=polymer_level_metrics["R2"],
    strict_source_level_R2=source_level_metrics["R2"],
    gap=polymer_level_metrics["R2"] - source_level_metrics["R2"],
    n_sources=int(len(np.unique(source_groups))),
    n_polymer_groups=int(len(np.unique(groups))),
)
with open(MODELS_DIR / "leakage_confounder_check.json", "w") as f:
    json.dump(leakage_check, f, indent=2)
print(f"\n=== Data-leakage / confounder check (CatBoost) ===")
print(f"Polymer-level grouped CV (same-source samples can appear in both train/test): "
      f"R2 = {leakage_check['polymer_level_R2']:.3f}")
print(f"Strict SOURCE-level held-out CV (entire literature sources held out): "
      f"R2 = {leakage_check['strict_source_level_R2']:.3f}")
print(f"Gap = {leakage_check['gap']:.3f} "
      f"({'small/negligible -- little evidence of a source-identity shortcut' if leakage_check['gap'] < 0.05 else 'notable -- some source-identity leakage likely present'})")

print("\nAll core additions complete.")
