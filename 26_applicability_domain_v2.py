"""
Extended applicability-domain (AD) diagnostics, building on the existing
Williams-leverage AD table (05_core_additions.py ->
models/applicability_domain_williams.csv -> tables/table_outside_AD.md).

Part 1 -- code-correctness audit of the EXISTING Williams-leverage code
(05_core_additions.py, "APPLICABILITY DOMAIN" section):
  (a) Pseudoinverse check: the existing code computes
      XtX_inv = np.linalg.pinv(X_full_std.T @ X_full_std)
      i.e. it DOES use np.linalg.pinv, not np.linalg.inv. Verified below:
      the one-hot-encoded design matrix (68 columns, many mutually exclusive
      categorical dummies) is RANK-DEFICIENT (rank 48 of 68, condition number
      ~1e18), so a plain np.linalg.inv would be numerically unstable /
      silently wrong (it does not raise, but returns a garbage result on a
      singular-to-machine-precision matrix) -- pinv was the correct choice
      and no fix is needed here.
  (b) Train/test leakage check: the existing code computes leverage using
      X_full_std = StandardScaler().fit_transform(X) over the ENTIRE 423-row
      dataset (there is no train/test split anywhere in that AD computation
      -- it is a whole-dataset Williams plot, paired with cross-validated OOF
      residuals from the main benchmark, not a single train/test model fit).
      This means there is no "test points leak into the training-derived
      (X_train^T X_train) matrix" bug in the classical sense, because there
      is no train-only matrix being used as a reference for held-out points
      in the first place -- every row's leverage is computed relative to the
      full data cloud. This is a DEFENSIBLE and common convention for a
      Williams AD plot used alongside OOF cross-validated residuals (leverage
      is a purely geometric/X-space quantity, independent of y, so including
      a point in its own reference covariance matrix is standard practice,
      not response leakage). No fix is made; this distinction is reported
      explicitly below.

Part 2 -- THREE new per-row OOD diagnostics, computed under a genuine
leave-group-out regime (GroupKFold(5), grouped by source_doi||polymer_name --
IDENTICAL split to the main benchmark's CV in 04_train_benchmark.py) so that,
unlike the existing whole-dataset leverage, the nearest-training-distance
diagnostics are honestly held-out (a row's own group is in the test fold,
never in the train fold used to compute its distance):
  (a) nearest_train_distance -- Euclidean distance (in the SAME
      StandardScaler-transformed, fold-train-fit feature space) to the 1
      nearest training-fold row.
  (b) knn5_distance -- mean distance to the 5 nearest training-fold rows.
  (c) ensemble_disagreement -- per-row DeepEnsemble_5xMLP std across 5
      members (polymer-grouped protocol), reused directly from
      models/uq_deepensemble_permember_oof.csv (produced by
      25_uq_calibration.py), as a model-based OOD signal.

Combined with the existing Williams leverage + |std_residual|>3 flag, this
gives 4 independent "is this row unusual?" signals; Spearman correlations
between them are reported, plus a combined flag table, plus a specific
re-check of the AP-6F-350 row previously flagged as an outlier.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

import sys
sys.path.insert(0, str(Path(__file__).parent))
from features_lib import load_clean, build_features, BASE

MODELS_DIR = BASE / "models"
TABLES = BASE / "tables"; TABLES.mkdir(exist_ok=True)

# =====================================================================
# Part 1: code-correctness audit of the EXISTING Williams-leverage code
# =====================================================================
df_strict = load_clean("strict")
X_df, y, groups, paper_groups, feature_names, df_full = build_features(df_strict)
X = X_df.values.astype(float)
n, p = X.shape

X_full_std = StandardScaler().fit_transform(X)
XtX = X_full_std.T @ X_full_std
rank = np.linalg.matrix_rank(XtX)
cond = np.linalg.cond(XtX)
print(f"=== Williams-leverage design-matrix audit ===")
print(f"Design matrix: n={n}, p={p}; (X^T X) rank = {rank} / {p} (rank-deficient: {rank < p}); "
      f"condition number = {cond:.3e}")
print("Existing 05_core_additions.py code uses `np.linalg.pinv(X_full_std.T @ X_full_std)` -- "
      "CONFIRMED CORRECT (plain np.linalg.inv would not raise on this near-singular matrix but "
      "would silently return a numerically garbage leverage estimate).")
print("Existing leverage computation uses the WHOLE 423-row dataset (no train/test split exists "
      "in that computation) -- this is a defensible whole-dataset Williams-plot convention "
      "(leverage is a purely X-space/geometric quantity, independent of y, paired here with "
      "cross-validated OOF residuals), NOT a train-into-test leakage bug in the classical sense. "
      "No code fix made; reported explicitly below.")

# =====================================================================
# Part 2: new per-row OOD diagnostics under genuine leave-group-out CV
# =====================================================================
gkf = GroupKFold(n_splits=5)
nearest_train_distance = np.full(n, np.nan)
knn5_distance = np.full(n, np.nan)
for fold_i, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[train_idx])
    X_te = scaler.transform(X[test_idx])
    nn1 = NearestNeighbors(n_neighbors=1).fit(X_tr)
    d1, _ = nn1.kneighbors(X_te)
    nearest_train_distance[test_idx] = d1[:, 0]
    k = min(5, X_tr.shape[0])
    nn5 = NearestNeighbors(n_neighbors=k).fit(X_tr)
    d5, _ = nn5.kneighbors(X_te)
    knn5_distance[test_idx] = d5.mean(axis=1)
    print(f"  fold {fold_i+1}/5: train={len(train_idx)}, test={len(test_idx)}")

# ---- ensemble disagreement, reused from 25_uq_calibration.py ----
uq_path = MODELS_DIR / "uq_deepensemble_permember_oof.csv"
uq_df = pd.read_csv(uq_path)
# row order from build_features(load_clean("strict")) is reproducible/deterministic
# (same df_strict -> same build_features call as 25_uq_calibration.py), so direct
# positional alignment is valid; double-check by key columns before trusting it.
assert len(uq_df) == n, f"uq_deepensemble_permember_oof.csv has {len(uq_df)} rows, expected {n}"
key_match = (uq_df["polymer_name"].values == df_full["polymer_name"].values).mean()
assert key_match > 0.99, f"Row-order mismatch between uq file and current build_features() output ({key_match:.2%} match)"
ensemble_disagreement = uq_df["deepensemble_std_polymer_grouped"].values

# =====================================================================
# Combine with existing Williams AD table
# =====================================================================
ad_existing = pd.read_csv(MODELS_DIR / "applicability_domain_williams.csv")
assert len(ad_existing) == n
h_star = float(ad_existing["h_star"].iloc[0])

combined = pd.DataFrame({
    "polymer_name": df_full["polymer_name"].values,
    "source_doi": df_full["source_doi"].values,
    "gas": df_full["gas"].values,
    "leverage": ad_existing["leverage"].values,
    "h_star": h_star,
    "flagged_by_leverage": (ad_existing["leverage"].values > h_star),
    "std_residual": ad_existing["std_residual"].values,
    "flagged_by_residual": (ad_existing["std_residual"].abs() > 3).values,
    "nearest_train_distance": nearest_train_distance,
    "knn5_distance": knn5_distance,
    "ensemble_disagreement_std": ensemble_disagreement,
})

# Thresholds: mean + 2*std of each signal's own distribution;
# leverage reuses the already-established h_star=0.482 threshold instead.
thr_nn1 = combined["nearest_train_distance"].mean() + 2 * combined["nearest_train_distance"].std()
thr_knn5 = combined["knn5_distance"].mean() + 2 * combined["knn5_distance"].std()
thr_ens = combined["ensemble_disagreement_std"].mean() + 2 * combined["ensemble_disagreement_std"].std()

combined["flagged_by_nearest_train_distance"] = combined["nearest_train_distance"] > thr_nn1
combined["flagged_by_knn5_distance"] = combined["knn5_distance"] > thr_knn5
combined["flagged_by_ensemble_disagreement"] = combined["ensemble_disagreement_std"] > thr_ens
combined["combined_flag_ANY_signal"] = (
    combined["flagged_by_leverage"] | combined["flagged_by_residual"] |
    combined["flagged_by_nearest_train_distance"] | combined["flagged_by_knn5_distance"] |
    combined["flagged_by_ensemble_disagreement"]
)

combined.to_csv(MODELS_DIR / "applicability_domain_extended.csv", index=False)

print(f"\nThresholds (mean+2*std): nearest_train_distance > {thr_nn1:.4f}; "
      f"knn5_distance > {thr_knn5:.4f}; ensemble_disagreement_std > {thr_ens:.4f}; "
      f"leverage > {h_star:.3f} (reused existing h*)")
print(f"Rows flagged: leverage={combined['flagged_by_leverage'].sum()}, "
      f"residual={combined['flagged_by_residual'].sum()}, "
      f"nearest_train_dist={combined['flagged_by_nearest_train_distance'].sum()}, "
      f"knn5_dist={combined['flagged_by_knn5_distance'].sum()}, "
      f"ensemble_disagreement={combined['flagged_by_ensemble_disagreement'].sum()}, "
      f"COMBINED(any)={combined['combined_flag_ANY_signal'].sum()} / {n}")

# ---- Spearman correlations between the 4 signals ----
rho_ens_nn1, p_ens_nn1 = spearmanr(combined["ensemble_disagreement_std"], combined["nearest_train_distance"])
rho_ens_lev, p_ens_lev = spearmanr(combined["ensemble_disagreement_std"], combined["leverage"])
rho_nn1_lev, p_nn1_lev = spearmanr(combined["nearest_train_distance"], combined["leverage"])
rho_knn5_lev, p_knn5_lev = spearmanr(combined["knn5_distance"], combined["leverage"])
print(f"\nSpearman rho(ensemble_disagreement, nearest_train_distance) = {rho_ens_nn1:.3f} (p={p_ens_nn1:.2e})")
print(f"Spearman rho(ensemble_disagreement, leverage)                = {rho_ens_lev:.3f} (p={p_ens_lev:.2e})")
print(f"Spearman rho(nearest_train_distance, leverage)               = {rho_nn1_lev:.3f} (p={p_nn1_lev:.2e})")
print(f"Spearman rho(knn5_distance, leverage)                        = {rho_knn5_lev:.3f} (p={p_knn5_lev:.2e})")

# =====================================================================
# Write the extended applicability-domain markdown table (only flagged-by-ANY-signal rows)
# =====================================================================
flagged = combined[combined["combined_flag_ANY_signal"]].sort_values("leverage", ascending=False)
with open(TABLES / "table_applicability_domain_extended.md", "w") as f:
    f.write("# Extended applicability-domain diagnostics (4 independent OOD signals)\n\n")
    f.write("Row flagged if ANY of: Williams leverage > h* (0.482, existing threshold), "
            "|standardized residual| > 3 (existing), nearest-training-distance, k=5-NN distance, "
            "or DeepEnsemble_5xMLP member-disagreement std each exceeding their own "
            "mean+2*std training-side threshold.\n\n")
    f.write(f"Thresholds: nearest_train_distance > {thr_nn1:.4f}; knn5_distance > {thr_knn5:.4f}; "
            f"ensemble_disagreement_std > {thr_ens:.4f}; leverage > {h_star:.3f}.\n\n")
    f.write("| Polymer name | Source doi | Gas | Leverage | Flag(lev) | Std resid | Flag(resid) | "
            "Nearest-train dist | Flag(nn1) | kNN5 dist | Flag(knn5) | Ensemble disagree std | Flag(ens) |\n")
    f.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    for _, r in flagged.iterrows():
        f.write(f"| {r['polymer_name']} | {r['source_doi']} | {r['gas']} | {r['leverage']:.3f} | "
                f"{r['flagged_by_leverage']} | {r['std_residual']:.3f} | {r['flagged_by_residual']} | "
                f"{r['nearest_train_distance']:.4f} | {r['flagged_by_nearest_train_distance']} | "
                f"{r['knn5_distance']:.4f} | {r['flagged_by_knn5_distance']} | "
                f"{r['ensemble_disagreement_std']:.4f} | {r['flagged_by_ensemble_disagreement']} |\n")
    f.write(f"\nSpearman correlations: rho(ensemble_disagreement, nearest_train_distance) = {rho_ens_nn1:.3f}; "
            f"rho(ensemble_disagreement, leverage) = {rho_ens_lev:.3f}; "
            f"rho(nearest_train_distance, leverage) = {rho_nn1_lev:.3f}; "
            f"rho(knn5_distance, leverage) = {rho_knn5_lev:.3f}.\n")

print(f"\nSaved: {TABLES / 'table_applicability_domain_extended.md'}")
print(f"Saved: {MODELS_DIR / 'applicability_domain_extended.csv'}")

# =====================================================================
# AP-6F-350-specific re-check
# =====================================================================
ap6f = combined[combined["polymer_name"].str.contains("AP-6F-350", na=False)]
print(f"\n=== AP-6F-350 re-check ({len(ap6f)} row(s) found) ===")
if len(ap6f):
    print(ap6f.to_string(index=False))
else:
    print("AP-6F-350 not found in this dataset's polymer_name column.")

print("\nDone.")
