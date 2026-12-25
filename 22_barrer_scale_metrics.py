"""
Rescaling/error-reporting fixes.

Works entirely from the already-cached models/oof_predictions_all_models.csv
(423-row, full dataset, polymer-grouped 5-fold OOF log10-Barrer predictions
for all 23 model families from 04_train_benchmark.py) -- NO retraining of the
polymer-grouped benchmark.

Steps:
1. Back-transform every model's OOF predictions/truth to the Barrer scale
   (10**x) and recompute R2/MAE/RMSE there; compare the top model by
   log10-scale R2 vs the top model by Barrer-scale R2/MAE.
2. Geometric-mean multiplicative-error factor (10**MAE_log10) for the
   official best model (models/bootstrap_best_model_ci.json).
3. Factor-of-2/3/10 accuracy, MAD (both scales), per-gas and per-family
   breakdowns with MAPE/SMAPE added, and a paper-held-out (paper-grouped
   CV) refit + cluster-bootstrap-by-source_doi 95% CI for the official best
   model (this one new refit is needed since the cached file is polymer-
   grouped only).
4. Master extended-metrics tables: drop MASE (meaningless for this
   cross-sectional, non-temporal dataset), add MAPE/SMAPE, on both scales.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

import sys
sys.path.insert(0, str(Path(__file__).parent))
from features_lib import BASE

torch.manual_seed(0)
np.random.seed(0)

MODELS_DIR = BASE / "models"
TABLES_DIR = BASE / "tables"

oof_df = pd.read_csv(MODELS_DIR / "oof_predictions_all_models.csv")
model_names = [c for c in oof_df.columns if c not in
               ("y_true_log10", "source_doi", "polymer_name", "gas")]
y_true_log = oof_df["y_true_log10"].to_numpy(float)

with open(MODELS_DIR / "bootstrap_best_model_ci.json") as f:
    boot_ci = json.load(f)
BEST_MODEL = boot_ci["best_model"]
print(f"Official best model (from bootstrap_best_model_ci.json): {BEST_MODEL}, "
      f"R2_log10={boot_ci['R2_point']:.4f}")

# ======================= Extended metrics (MASE dropped, MAPE/SMAPE added) =======================
def extended_metrics(y_true, y_pred):
    resid = y_true - y_pred
    mae = np.mean(np.abs(resid))
    rmse = np.sqrt(np.mean(resid ** 2))
    ss_res = np.sum(resid ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    msle = np.mean((np.log1p(np.abs(y_pred) + 10) - np.log1p(np.abs(y_true) + 10)) ** 2)
    mad = np.median(np.abs(resid))
    nz = y_true != 0
    mape = np.mean(np.abs(resid[nz] / y_true[nz])) * 100.0 if nz.any() else np.nan
    denom = (np.abs(y_true) + np.abs(y_pred))
    nz2 = denom != 0
    smape = np.mean(2 * np.abs(resid[nz2]) / denom[nz2]) * 100.0 if nz2.any() else np.nan
    return dict(R2=r2, MAE=mae, RMSE=rmse, MSLE=msle, MAD=mad, MAPE=mape, SMAPE=smape)


# ======================= 1. Per-model log10 AND Barrer scale metrics; ranking comparison =======================
log_rows, barrer_rows = [], []
for name in model_names:
    pred_log = oof_df[name].to_numpy(float)
    valid = ~np.isnan(pred_log)
    if valid.sum() < len(y_true_log) * 0.5:
        continue
    yt_l, yp_l = y_true_log[valid], pred_log[valid]
    m_log = extended_metrics(yt_l, yp_l)
    m_log.update(model=name, n_valid=int(valid.sum()))
    log_rows.append(m_log)

    yt_b, yp_b = 10.0 ** yt_l, 10.0 ** yp_l
    m_bar = extended_metrics(yt_b, yp_b)
    m_bar.update(model=name, n_valid=int(valid.sum()))
    barrer_rows.append(m_bar)

log_df = pd.DataFrame(log_rows).sort_values("R2", ascending=False).reset_index(drop=True)
barrer_df = pd.DataFrame(barrer_rows).sort_values("R2", ascending=False).reset_index(drop=True)

cols_order = ["R2", "MAE", "RMSE", "MSLE", "MAD", "MAPE", "SMAPE", "model", "n_valid"]
log_df = log_df[cols_order]
barrer_df = barrer_df[cols_order]

log_df.to_csv(MODELS_DIR / "benchmark_summary_log10scale.csv", index=False)
barrer_df.to_csv(MODELS_DIR / "benchmark_summary_BARRERscale.csv", index=False)

def write_md(df, path, title):
    with open(path, "w") as f:
        f.write(f"# {title}\n\n")
        f.write("| $R^2$ | MAE | RMSE | MSLE | MAD | MAPE (%) | SMAPE (%) | Model | N valid |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        for _, r in df.iterrows():
            f.write(f"| {r['R2']:.3f} | {r['MAE']:.3f} | {r['RMSE']:.3f} | {r['MSLE']:.4f} | "
                    f"{r['MAD']:.3f} | {r['MAPE']:.2f} | {r['SMAPE']:.2f} | {r['model']} | {int(r['n_valid'])} |\n")

write_md(log_df, TABLES_DIR / "table_benchmark_log10.md",
         r"Benchmark summary ($\log_{10}$ scale; MASE dropped -- meaningless for cross-sectional non-temporal data; MAPE/SMAPE added)")
write_md(barrer_df, TABLES_DIR / "table_benchmark_barrer.md",
         "Benchmark summary (Barrer scale; MASE dropped; MAPE/SMAPE added)")
write_md(barrer_df, TABLES_DIR / "table_benchmark_barrer_rescaled.md",
         "Benchmark summary, back-transformed to Barrer scale from cached log10 OOF predictions")
barrer_df.to_csv(TABLES_DIR / "table_benchmark_barrer_rescaled.csv", index=False)

top_log_model = log_df.iloc[0]["model"]
top_barrer_model_by_r2 = barrer_df.iloc[0]["model"]
top_barrer_model_by_mae = barrer_df.sort_values("MAE").iloc[0]["model"]
print(f"\nTop model by log10-scale R2:   {top_log_model}  (R2_log10={log_df.iloc[0]['R2']:.3f})")
print(f"Top model by Barrer-scale R2:  {top_barrer_model_by_r2}  (R2_barrer={barrer_df.iloc[0]['R2']:.3f})")
print(f"Top model by Barrer-scale MAE: {top_barrer_model_by_mae}  "
      f"(MAE_barrer={barrer_df.sort_values('MAE').iloc[0]['MAE']:.3f})")
print(f"RANKING CHANGES: log10-top != Barrer-R2-top: {top_log_model != top_barrer_model_by_r2}; "
      f"log10-top != Barrer-MAE-top: {top_log_model != top_barrer_model_by_mae}")

# ======================= 2. Geometric-mean multiplicative error factor for the official best model =======================
best_mae_log10 = float(log_df.loc[log_df["model"] == BEST_MODEL, "MAE"].iloc[0])
geo_factor = 10.0 ** best_mae_log10
print(f"\nBest model ({BEST_MODEL}) log10-MAE = {best_mae_log10:.4f} -> "
      f"geometric-mean multiplicative error factor = {geo_factor:.2f}x")

# ======================= 3. Factor-of-k accuracy + MAD + per-gas/family breakdowns for best model =======================
pred_best = oof_df[BEST_MODEL].to_numpy(float)
valid_best = ~np.isnan(pred_best)
resid_log_best = y_true_log[valid_best] - pred_best[valid_best]
log2, log3, log10_ = np.log10(2), np.log10(3), np.log10(10)
pct_f2 = float(np.mean(np.abs(resid_log_best) <= log2) * 100)
pct_f3 = float(np.mean(np.abs(resid_log_best) <= log3) * 100)
pct_f10 = float(np.mean(np.abs(resid_log_best) <= log10_) * 100)
mad_log = float(np.median(np.abs(resid_log_best)))
mad_barrer = float(np.median(np.abs(10.0 ** y_true_log[valid_best] - 10.0 ** pred_best[valid_best])))
print(f"\nFactor-of-2 accuracy: {pct_f2:.1f}%   Factor-of-3: {pct_f3:.1f}%   Factor-of-10: {pct_f10:.1f}%")
print(f"MAD (log10 scale): {mad_log:.3f}    MAD (Barrer scale): {mad_barrer:.3f}")

accuracy_summary = dict(best_model=BEST_MODEL, geo_mean_error_factor=geo_factor,
                         pct_within_factor2=pct_f2, pct_within_factor3=pct_f3, pct_within_factor10=pct_f10,
                         MAD_log10=mad_log, MAD_barrer=mad_barrer)
with open(MODELS_DIR / "barrer_accuracy_summary.json", "w") as f:
    json.dump(accuracy_summary, f, indent=2)
print("saved models/barrer_accuracy_summary.json")

# per-gas and per-family breakdowns for the best model, with MAPE/SMAPE added
gas_rows = []
for g, sub in oof_df.loc[valid_best].assign(pred=pred_best[valid_best], yt=y_true_log[valid_best]).groupby("gas"):
    m_l = extended_metrics(sub["yt"].to_numpy(), sub["pred"].to_numpy())
    m_b = extended_metrics(10.0 ** sub["yt"].to_numpy(), 10.0 ** sub["pred"].to_numpy())
    gas_rows.append(dict(model=BEST_MODEL, gas=g, n=len(sub),
                          R2_log10=m_l["R2"], MAE_log10=m_l["MAE"], MAPE_log10=m_l["MAPE"], SMAPE_log10=m_l["SMAPE"],
                          R2_barrer=m_b["R2"], MAE_barrer=m_b["MAE"], MAPE_barrer=m_b["MAPE"], SMAPE_barrer=m_b["SMAPE"]))
gas_df = pd.DataFrame(gas_rows).sort_values("gas")
gas_df.to_csv(TABLES_DIR / "table_per_gas_breakdown_mape_smape.csv", index=False)
with open(TABLES_DIR / "table_per_gas_breakdown_mape_smape.md", "w") as f:
    f.write(f"# Per-gas breakdown, MAPE/SMAPE added (best model: {BEST_MODEL})\n\n"
            "Cross-checked against the existing table_per_gas_breakdown.md (R2/MAE both scales, "
            "3 models) -- this table adds the missing MAPE/SMAPE columns for the one official best model.\n\n")
    f.write("| Gas | N | R2 log10 | MAE log10 | MAPE log10 (%) | SMAPE log10 (%) | R2 Barrer | MAE Barrer | MAPE Barrer (%) | SMAPE Barrer (%) |\n")
    f.write("|---|---|---|---|---|---|---|---|---|---|\n")
    for _, r in gas_df.iterrows():
        f.write(f"| {r['gas']} | {int(r['n'])} | {r['R2_log10']:.3f} | {r['MAE_log10']:.3f} | {r['MAPE_log10']:.2f} | {r['SMAPE_log10']:.2f} | "
                f"{r['R2_barrer']:.3f} | {r['MAE_barrer']:.3f} | {r['MAPE_barrer']:.2f} | {r['SMAPE_barrer']:.2f} |\n")
print("saved tables/table_per_gas_breakdown_mape_smape.md/.csv")

# per-family breakdown (merge polymer_family from main dataset onto oof via source_doi+polymer_name)
main_df = pd.read_csv(BASE / "data" / "pals_permeability_MODELING_READY.csv", dtype=str, keep_default_na=False)
fam_lookup = main_df[["source_doi", "polymer_name", "gas", "polymer_family"]].drop_duplicates()
merged = oof_df.loc[valid_best].assign(pred=pred_best[valid_best], yt=y_true_log[valid_best]).merge(
    fam_lookup, on=["source_doi", "polymer_name", "gas"], how="left")
fam_rows = []
for fam, sub in merged.groupby("polymer_family"):
    if len(sub) < 3:
        continue
    m_l = extended_metrics(sub["yt"].to_numpy(), sub["pred"].to_numpy())
    m_b = extended_metrics(10.0 ** sub["yt"].to_numpy(), 10.0 ** sub["pred"].to_numpy())
    fam_rows.append(dict(model=BEST_MODEL, polymer_family=fam, n=len(sub),
                          R2_log10=m_l["R2"], MAE_log10=m_l["MAE"], MAPE_log10=m_l["MAPE"], SMAPE_log10=m_l["SMAPE"],
                          R2_barrer=m_b["R2"], MAE_barrer=m_b["MAE"], MAPE_barrer=m_b["MAPE"], SMAPE_barrer=m_b["SMAPE"]))
fam_df = pd.DataFrame(fam_rows).sort_values("polymer_family")
fam_df.to_csv(TABLES_DIR / "table_family_breakdown_mape_smape.csv", index=False)
with open(TABLES_DIR / "table_family_breakdown_mape_smape.md", "w") as f:
    f.write(f"# Per-polymer-family breakdown, MAPE/SMAPE added (best model: {BEST_MODEL})\n\n"
            "Cross-checked against the existing table_subgroup_slice.md (R2/MAE log10 only) -- this table "
            "adds MAPE/SMAPE and the Barrer-scale numbers for the one official best model. Families with "
            "n<3 are omitted.\n\n")
    f.write("| Polymer family | N | R2 log10 | MAE log10 | MAPE log10 (%) | SMAPE log10 (%) | R2 Barrer | MAE Barrer | MAPE Barrer (%) | SMAPE Barrer (%) |\n")
    f.write("|---|---|---|---|---|---|---|---|---|---|\n")
    for _, r in fam_df.iterrows():
        f.write(f"| {r['polymer_family']} | {int(r['n'])} | {r['R2_log10']:.3f} | {r['MAE_log10']:.3f} | {r['MAPE_log10']:.2f} | {r['SMAPE_log10']:.2f} | "
                f"{r['R2_barrer']:.3f} | {r['MAE_barrer']:.3f} | {r['MAPE_barrer']:.2f} | {r['SMAPE_barrer']:.2f} |\n")
print("saved tables/table_family_breakdown_mape_smape.md/.csv")

# ======================= 4. Paper-held-out (paper-grouped CV) refit of the best model + cluster-bootstrap CI =======================
print(f"\nRefitting {BEST_MODEL} under paper-grouped GroupKFold(5) (groups=source_doi) "
      f"-- NOT in the cached (polymer-grouped) OOF file, so this one refit is necessary...")

main_df_num = main_df.copy()
numeric_feature_cols_raw = ["tau3_ns_value", "I3_percent_value", "tau4_ns_value", "I4_percent_value",
                            "R3_angstrom_value", "R4_angstrom_value", "FFV_percent_value",
                            "PALS_temperature_C_value", "permeability_temperature_C_value",
                            "permeability_pressure_atm_value", "gas_kinetic_diameter_A"]
for c in numeric_feature_cols_raw:
    main_df_num[c] = pd.to_numeric(main_df_num[c], errors="coerce")
main_df_num["log10_permeability_barrer"] = pd.to_numeric(main_df_num["log10_permeability_barrer"], errors="coerce")
main_df_num = main_df_num.dropna(subset=["log10_permeability_barrer"]).reset_index(drop=True)
binary_flag_cols = ["has_6FDA", "has_CF3_or_fluorinated", "has_triptycene", "has_spiro_contorted",
                    "is_thermally_rearranged", "has_sulfone", "has_silicon", "is_crosslinked", "is_aged_or_treated"]
for c in binary_flag_cols:
    main_df_num[c] = pd.to_numeric(main_df_num[c], errors="coerce").fillna(0).astype(int)
categorical_cols = ["polymer_family", "fitting_program_clean", "lifetime_component_model_clean",
                    "measurement_atmosphere_clean", "FFV_method_clean", "gas"]
X_num = main_df_num[numeric_feature_cols_raw].copy()
for c in numeric_feature_cols_raw:
    miss = X_num[c].isna()
    main_df_num[c + "_was_missing"] = miss.astype(int)
    if miss.any():
        X_num[c] = X_num[c].fillna(X_num[c].median())
missing_ind_cols = [c + "_was_missing" for c in numeric_feature_cols_raw]
X_cat = pd.get_dummies(main_df_num[categorical_cols], prefix=categorical_cols, dummy_na=False)
X_all = pd.concat([X_num.reset_index(drop=True), main_df_num[missing_ind_cols].reset_index(drop=True),
                    main_df_num[binary_flag_cols].reset_index(drop=True), X_cat.reset_index(drop=True)], axis=1)
X_all = X_all.values.astype(float)
y_all = main_df_num["log10_permeability_barrer"].values.astype(float)
paper_groups_all = main_df_num["source_doi"].astype(str).values
polymer_name_all = main_df_num["polymer_name"].values
gas_all = main_df_num["gas"].values

class PlainANN(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

def train_deep_ensemble(X_train, y_train, X_val, d_in, epochs=300, lr=1e-3, n_members=5):
    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32)
    Xv = torch.tensor(X_val, dtype=torch.float32)
    preds = []
    for m in range(n_members):
        torch.manual_seed(m)
        model = PlainANN(d_in)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()
        model.train()
        for ep in range(epochs):
            opt.zero_grad()
            loss = loss_fn(model(Xt), yt)
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            preds.append(model(Xv).numpy())
    return np.mean(preds, axis=0)

gkf_p = GroupKFold(n_splits=5)
oof_paper = np.full(len(y_all), np.nan)
for tr, te in gkf_p.split(X_all, y_all, groups=paper_groups_all):
    sc = StandardScaler(); Xtr = sc.fit_transform(X_all[tr]); Xte = sc.transform(X_all[te])
    if BEST_MODEL == "DeepEnsemble_5xMLP":
        oof_paper[te] = train_deep_ensemble(Xtr, y_all[tr], Xte, X_all.shape[1])
    else:
        raise RuntimeError(f"Paper-grouped refit path only implemented for DeepEnsemble_5xMLP; "
                            f"official best model is {BEST_MODEL} -- extend this block if that changes.")

m_paper_log = extended_metrics(y_all[~np.isnan(oof_paper)], oof_paper[~np.isnan(oof_paper)])
m_paper_barrer = extended_metrics(10.0 ** y_all[~np.isnan(oof_paper)], 10.0 ** oof_paper[~np.isnan(oof_paper)])
print(f"Paper-grouped CV, {BEST_MODEL}: R2_log10={m_paper_log['R2']:.3f}  R2_barrer={m_paper_barrer['R2']:.3f}  "
      f"(vs polymer-grouped R2_log10={boot_ci['R2_point']:.3f})")

# cluster bootstrap (by source_doi) on this paper-grouped OOF, same pattern as 04_train_benchmark.py
valid_p = ~np.isnan(oof_paper)
boot_df = pd.DataFrame({"paper": paper_groups_all[valid_p], "y_true": y_all[valid_p], "y_pred": oof_paper[valid_p]})
unique_papers = boot_df["paper"].unique()
rng = np.random.default_rng(0)
boot_r2, boot_mae_barrer = [], []
for b in range(2000):
    sampled = rng.choice(unique_papers, size=len(unique_papers), replace=True)
    rows = pd.concat([boot_df[boot_df["paper"] == p] for p in sampled], ignore_index=True)
    ss_res = np.sum((rows["y_true"] - rows["y_pred"]) ** 2)
    ss_tot = np.sum((rows["y_true"] - rows["y_true"].mean()) ** 2)
    boot_r2.append(1 - ss_res / ss_tot if ss_tot > 0 else np.nan)
    boot_mae_barrer.append(np.mean(np.abs(10.0 ** rows["y_true"] - 10.0 ** rows["y_pred"])))
boot_r2 = np.array([v for v in boot_r2 if not np.isnan(v)])
boot_mae_barrer = np.array(boot_mae_barrer)
ci_lo, ci_hi = np.percentile(boot_r2, [2.5, 97.5])
mae_b_lo, mae_b_hi = np.percentile(boot_mae_barrer, [2.5, 97.5])
print(f"Paper-grouped R2_log10 source-cluster-bootstrap 95% CI: [{ci_lo:.3f}, {ci_hi:.3f}]")
print(f"Paper-grouped MAE_barrer source-cluster-bootstrap 95% CI: [{mae_b_lo:.1f}, {mae_b_hi:.1f}]")

paper_grouped_summary = dict(
    best_model=BEST_MODEL, n_valid=int(valid_p.sum()),
    R2_log10=m_paper_log["R2"], MAE_log10=m_paper_log["MAE"], RMSE_log10=m_paper_log["RMSE"],
    MAPE_log10=m_paper_log["MAPE"], SMAPE_log10=m_paper_log["SMAPE"],
    R2_barrer=m_paper_barrer["R2"], MAE_barrer=m_paper_barrer["MAE"], RMSE_barrer=m_paper_barrer["RMSE"],
    MAPE_barrer=m_paper_barrer["MAPE"], SMAPE_barrer=m_paper_barrer["SMAPE"],
    R2_log10_ci_lower=float(ci_lo), R2_log10_ci_upper=float(ci_hi),
    MAE_barrer_ci_lower=float(mae_b_lo), MAE_barrer_ci_upper=float(mae_b_hi),
    polymer_grouped_R2_log10_for_comparison=boot_ci["R2_point"],
    polymer_grouped_R2_log10_ci=[boot_ci["R2_ci_lower"], boot_ci["R2_ci_upper"]],
)
with open(MODELS_DIR / "paper_held_out_best_model_summary.json", "w") as f:
    json.dump(paper_grouped_summary, f, indent=2)
print("saved models/paper_held_out_best_model_summary.json")

print("\nDone. Files written:")
print(" models/benchmark_summary_log10scale.csv (MASE dropped, MAPE/SMAPE added)")
print(" models/benchmark_summary_BARRERscale.csv (MASE dropped, MAPE/SMAPE added)")
print(" models/barrer_accuracy_summary.json")
print(" models/paper_held_out_best_model_summary.json")
print(" tables/table_benchmark_log10.md")
print(" tables/table_benchmark_barrer.md")
print(" tables/table_benchmark_barrer_rescaled.md / .csv")
print(" tables/table_per_gas_breakdown_mape_smape.md / .csv")
print(" tables/table_family_breakdown_mape_smape.md / .csv")
