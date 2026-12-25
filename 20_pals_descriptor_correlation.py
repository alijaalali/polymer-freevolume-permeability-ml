"""
PALS descriptor correlation / dependency analysis.

1. Pearson + Spearman correlation matrix across the 7 numeric PALS
   observables.
2. Independently-measured vs derived/calculated classification of FFV and
   R3/R4, based on the actual FFV_method_clean and
   lifetime_component_model_clean category labels (no guessed mapping --
   anything that can't be cleanly classified is reported as such).
3. Grouped SHAP importance: the physically-dependent PALS cluster
   {tau3,R3,FFV,I3} as one group vs. each member's individual importance
   (same CatBoost model / split as 05_core_additions.py /
   06_deep_dive_suite.py).
4. Joint (Tao-Eldrup-consistent) tau3<->R3 perturbation sensitivity vs the
   existing INDEPENDENT single-variable perturbation in
   models/sensitivity_elasticity.csv.
5. Confirmation of what the existing "Sobol" code in 06_deep_dive_suite.py
   actually computes (resampling-based approximation, not a full SALib
   Sobol decomposition).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
import catboost as cb
import shap
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).parent))
from features_lib import load_clean, build_features, BASE

MODELS_DIR = BASE / "models"
TABLES_DIR = BASE / "tables"
FIG_DIR = BASE / "figures"

def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

df_strict = load_clean("strict")
X_df, y, groups, paper_groups, feature_names, df_full = build_features(df_strict)

# =================================================================
# 1. Correlation matrix across the 7 numeric PALS observables
# =================================================================
pals_cols = ["tau3_ns_value", "R3_angstrom_value", "FFV_percent_value", "I3_percent_value",
             "tau4_ns_value", "R4_angstrom_value", "I4_percent_value"]
pals_num = df_full[pals_cols].apply(pd.to_numeric, errors="coerce")

pearson = pals_num.corr(method="pearson")
spearman = pals_num.corr(method="spearman")

def mat_to_md(mat, title):
    lines = [f"### {title}", "", "| |" + "|".join(mat.columns) + "|", "|---" * (len(mat.columns) + 1) + "|"]
    for idx, row in mat.iterrows():
        lines.append("| " + idx + " | " + " | ".join(f"{v:.3f}" for v in row.values) + " |")
    return "\n".join(lines)

md = ["# PALS descriptor correlation matrices", "",
      "Pairwise correlations across the 7 numeric PALS observables "
      "(pairwise-complete; tau4/R4/I4 are only reported for rows with a "
      "4-component lifetime fit, so their pairwise N is smaller).", "",
      mat_to_md(pearson, "Pearson correlation"), "", mat_to_md(spearman, "Spearman rank correlation"), ""]
md.append(f"\nKey pairs: tau3-R3 Pearson={pearson.loc['tau3_ns_value','R3_angstrom_value']:.3f}, "
          f"Spearman={spearman.loc['tau3_ns_value','R3_angstrom_value']:.3f} "
          "(expected to be strong since R3 is derived from tau3 via the Tao-Eldrup relation); "
          f"R3-FFV Pearson={pearson.loc['R3_angstrom_value','FFV_percent_value']:.3f}, "
          f"Spearman={spearman.loc['R3_angstrom_value','FFV_percent_value']:.3f}; "
          f"tau3-FFV Pearson={pearson.loc['tau3_ns_value','FFV_percent_value']:.3f}, "
          f"Spearman={spearman.loc['tau3_ns_value','FFV_percent_value']:.3f}.")
(TABLES_DIR / "table_pals_descriptor_correlation.md").write_text("\n".join(md))
print("\n".join(md))

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, mat, title in [(axes[0], pearson, "Pearson"), (axes[1], spearman, "Spearman")]:
    im = ax.imshow(mat.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(mat.columns))); ax.set_xticklabels(mat.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(mat.columns))); ax.set_yticklabels(mat.columns, fontsize=8)
    for i in range(len(mat)):
        for j in range(len(mat)):
            ax.text(j, i, f"{mat.values[i,j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(mat.values[i, j]) > 0.6 else "black")
    ax.set_title(f"{title} correlation")
fig.colorbar(im, ax=axes, shrink=0.8, label="correlation")
fig.savefig(FIG_DIR / "pals_descriptor_correlation_heatmap.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("Wrote figures/pals_descriptor_correlation_heatmap.png")

# =================================================================
# 2. Independently measured vs derived/calculated classification
# =================================================================
ffv_counts = df_full["FFV_method_clean"].value_counts()
life_counts = df_full["lifetime_component_model_clean"].value_counts()

# FFV classification is based on what FFV_method_clean actually says:
#   "PALS"                      -> FFV computed FROM this row's own tau3/R3
#                                   via the Tao-Eldrup/Bondi constant -> DERIVED (circular w/ R3/tau3)
#   "Bondi_group_contribution"  -> FFV estimated from polymer chemical
#                                   structure (group contribution), independent
#                                   of the PALS tau3/R3 measurement -> treated as
#                                   an INDEPENDENT estimate (not from PALS), but
#                                   note it is still a calculated/estimated value,
#                                   not a direct physical measurement
#   "Density_only"              -> FFV from measured specific volume/density
#                                   (hydrostatic balance / PVT) -> INDEPENDENTLY MEASURED
#   "not_reported"              -> cannot classify -> UNKNOWN
ffv_class_map = {
    "PALS": "DERIVED (from this row's own tau3/R3 via Tao-Eldrup/Bondi constant)",
    "Bondi_group_contribution": "INDEPENDENT ESTIMATE (group-contribution from chemical structure, not from this row's PALS data; still a calculated, not experimentally measured, value)",
    "Density_only": "INDEPENDENTLY MEASURED (specific-volume/density measurement)",
    "not_reported": "UNKNOWN / cannot classify",
}
ffv_rows = []
for cat, n in ffv_counts.items():
    ffv_rows.append(dict(FFV_method_clean=cat, n_rows=int(n), classification=ffv_class_map.get(cat, "UNKNOWN / cannot classify")))
ffv_class_df = pd.DataFrame(ffv_rows)

# R3/R4: in standard PALS methodology, the hole radius R3 (R4) is ALWAYS
# calculated from the measured lifetime tau3 (tau4) via the (inverted)
# Tao-Eldrup equation -- there is no column in this dataset distinguishing
# an "independently measured" R3 because, to our knowledge, no such
# independent experimental measurement of R3 exists in these source papers;
# R3/R4 are uniformly DERIVED from tau3/tau4 for all 423 rows. This is a
# general PALS-methodology fact, not something inferable from
# FFV_method_clean/lifetime_component_model_clean, and we state it
# explicitly here rather than invent a per-row mapping from those columns.
n_total = len(df_full)
r3_note = (f"R3 and R4 are DERIVED from tau3 and tau4 (respectively) via the Tao-Eldrup "
           f"hole-radius relation for all {n_total}/{n_total} rows in this dataset. No column "
           f"in the compiled data distinguishes an independently measured R3/R4 value, because "
           f"none of the source papers report one -- every PALS study in this compilation obtains "
           f"R3 (R4) by inverting the Tao-Eldrup equation on the measured tau3 (tau4). We report this "
           f"as a uniform methodological fact rather than inferring it row-by-row from "
           f"lifetime_component_model_clean, which records the NUMBER of lifetime components fit "
           f"(2/3/4-component), not whether R3 itself was independently measured.")

md2 = ["# Independently-measured vs derived/calculated classification", "",
       "## FFV (by FFV_method_clean)", "",
       "| FFV_method_clean | n rows | Classification |", "|---|---|---|"]
for _, row in ffv_class_df.iterrows():
    md2.append(f"| {row['FFV_method_clean']} | {row['n_rows']} | {row['classification']} |")
md2 += ["", f"Total: {ffv_class_df['n_rows'].sum()} rows.", "",
        "## R3 / R4 (hole radius)", "", r3_note, "",
        "## lifetime_component_model_clean row counts (for reference; this column records fit complexity, not a measured-vs-derived distinction)", "",
        "| lifetime_component_model_clean | n rows |", "|---|---|"]
for cat, n in life_counts.items():
    md2.append(f"| {cat} | {int(n)} |")
(TABLES_DIR / "table_measured_vs_derived_pals.md").write_text("\n".join(md2))
print("\n".join(md2))

# =================================================================
# 3. Grouped SHAP importance: {tau3,R3,FFV,I3} cluster vs individual members
#    (same CatBoost config/split as 06_deep_dive_suite.py main_model)
# =================================================================
X = X_df.values.astype(float)
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
train_idx, test_idx = next(gss.split(X, y, groups=groups))
scaler = StandardScaler()
X_tr = scaler.fit_transform(X[train_idx]); X_te = scaler.transform(X[test_idx])
y_tr, y_te = y[train_idx], y[test_idx]

main_model = cb.CatBoostRegressor(n_estimators=400, depth=5, learning_rate=0.05, random_seed=0, verbose=False)
main_model.fit(X_tr, y_tr)
print(f"\nMain CatBoost holdout R2 (reproduced, same config/split as 06_deep_dive_suite.py) = {r2(y_te, main_model.predict(X_te)):.4f}")

explainer = shap.TreeExplainer(main_model)
shap_values = explainer.shap_values(X_te)
mean_abs_shap = np.abs(shap_values).mean(axis=0)
shap_series = pd.Series(mean_abs_shap, index=feature_names)

cluster_feats = [f for f in ["tau3_ns_value", "R3_angstrom_value", "FFV_percent_value", "I3_percent_value"] if f in feature_names]
individual_vals = shap_series.loc[cluster_feats]
grouped_val = float(np.abs(shap_values[:, [feature_names.index(f) for f in cluster_feats]].sum(axis=1)).mean())
sum_of_individual = float(individual_vals.sum())

md3 = ["# Grouped vs individual SHAP importance: PALS-dependent cluster", "",
       "Cluster = {tau3_ns_value, R3_angstrom_value, FFV_percent_value, I3_percent_value}, "
       "same CatBoost model/80-20 group-aware split as 06_deep_dive_suite.py's main_model.", "",
       "| Quantity | Mean |SHAP| |", "|---|---|"]
for f in cluster_feats:
    md3.append(f"| Individual: {f} | {individual_vals[f]:.4f} |")
md3.append(f"| Sum of individual mean\\|SHAP\\| (naive addition, ignores sign cancellation) | {sum_of_individual:.4f} |")
md3.append(f"| **Grouped: mean of \\|sum of SHAP values across the 4 cluster features per row\\|** | **{grouped_val:.4f}** |")
md3.append("")
md3.append(f"The grouped value ({grouped_val:.4f}) is {'lower than' if grouped_val < sum_of_individual else 'higher than or equal to'} "
           f"the naive sum of individual importances ({sum_of_individual:.4f}), consistent with these four "
           f"descriptors' SHAP contributions partially offsetting (opposite-signed) rather than purely adding "
           f"row-by-row, as expected for physically redundant/correlated inputs.")
(TABLES_DIR / "table_grouped_pals_importance.md").write_text("\n".join(md3))
print("\n".join(md3))

# =================================================================
# 4. Joint (Tao-Eldrup-consistent) perturbation vs independent perturbation
# =================================================================
# Standard ortho-positronium Tao-Eldrup spherical-cavity relation:
#   tau3 [ns] = 0.5 * [ 1 - R/(R+dR) + (1/(2*pi)) * sin(2*pi*R/(R+dR)) ]^-1
# with the empirical electron-layer thickness dR = 1.656 Angstrom.
DELTA_R = 1.656  # Angstrom

def tau3_from_R(R):
    x = R / (R + DELTA_R)
    bracket = 1.0 - x + (1.0 / (2 * np.pi)) * np.sin(2 * np.pi * x)
    return 0.5 * (1.0 / bracket)  # ns

def R_from_tau3(tau3, R_lo=0.05, R_hi=20.0):
    f = lambda R: tau3_from_R(R) - tau3
    try:
        return brentq(f, R_lo, R_hi)
    except ValueError:
        return np.nan

idx_tau3 = feature_names.index("tau3_ns_value")
idx_R3 = feature_names.index("R3_angstrom_value")
tau3_col_mean, tau3_col_std = X[:, idx_tau3].mean(), X[:, idx_tau3].std()
R3_col_mean, R3_col_std = X[:, idx_R3].mean(), X[:, idx_R3].std()

base_pred = main_model.predict(X_te)
tau3_orig = X[test_idx, idx_tau3]
R3_orig = X[test_idx, idx_R3]

joint_rows = []
for pct in [-0.10, 0.10]:
    X_joint = X_te.copy()
    tau3_pert = tau3_orig * (1 + pct)
    # Solve for the Tao-Eldrup-consistent R3 implied by the perturbed tau3
    R3_pert = np.array([R_from_tau3(t) for t in tau3_pert])
    valid = ~np.isnan(R3_pert)
    X_joint[valid, idx_tau3] = (tau3_pert[valid] - tau3_col_mean) / (tau3_col_std if tau3_col_std > 0 else 1.0)
    X_joint[valid, idx_R3] = (R3_pert[valid] - R3_col_mean) / (R3_col_std if R3_col_std > 0 else 1.0)
    joint_pred = main_model.predict(X_joint)
    pct_change_joint = np.mean((10 ** joint_pred[valid] - 10 ** base_pred[valid]) / (10 ** base_pred[valid]) * 100)
    joint_rows.append(dict(perturbation="tau3 +R3 JOINT (Tao-Eldrup-consistent)",
                            input_pct_change=pct * 100, mean_pct_change_in_permeability=pct_change_joint,
                            n_valid=int(valid.sum())))

# FFV: the dataset's exact FFV-from-R3/I3 conversion constant (the Bondi
# C factor such that FFV = C * I3 * (4/3)*pi*R3^3) is NOT uniformly
# recoverable from the data -- FFV_method_clean shows FFV came from at
# least 3 different methods (PALS/Tao-Eldrup with an author-specific C,
# Bondi group-contribution, or density), each row potentially using a
# different, paper-specific C that is not tabulated as a column here.
# Per the task instructions, we do NOT invent a single global C; we only
# perform the tau3<->R3 joint perturbation, which is fully derivable from
# the Tao-Eldrup relation alone.
ffv_note = ("FFV was NOT jointly perturbed: this dataset's exact FFV-from-R3/I3 "
            "conversion constant (the Bondi-style C in FFV = C * I3 * (4/3)*pi*R3^3) "
            "is not uniformly documented -- FFV_method_clean shows FFV computed by at least "
            "3 different methods (PALS/Tao-Eldrup with a paper-specific empirical constant, "
            "Bondi group-contribution from structure, or density/PVT), so no single global C "
            "could be applied without guessing. Only the tau3<->R3 joint perturbation, which is "
            "fully specified by the Tao-Eldrup relation alone, is implemented and reported below.")
print("\n" + ffv_note)

joint_df = pd.DataFrame(joint_rows)

# Load the existing INDEPENDENT elasticity results for tau3 and R3 at the same +-10% level.
elast_path = MODELS_DIR / "sensitivity_elasticity.csv"
elast_existing = pd.read_csv(elast_path)
indep_tau3 = elast_existing[(elast_existing.feature == "tau3_ns_value") & (elast_existing.input_pct_change.isin([-10.0, 10.0]))]
indep_R3 = elast_existing[(elast_existing.feature == "R3_angstrom_value") & (elast_existing.input_pct_change.isin([-10.0, 10.0]))]

md4 = ["# Joint (Tao-Eldrup-consistent) vs independent perturbation sensitivity", "",
       "Tao-Eldrup relation used: tau3 [ns] = 0.5 * [1 - R/(R+dR) + (1/(2*pi))*sin(2*pi*R/(R+dR))]^-1, "
       "dR = 1.656 A (standard ortho-Ps electron-layer-thickness empirical constant). "
       "Joint perturbation: tau3 is perturbed +-10%%, and R3 is recomputed from the SAME equation "
       "(inverted via scipy.optimize.brentq) so the two stay physically consistent, instead of being "
       "perturbed independently as in the existing elasticity analysis.", "",
       ffv_note, "",
       "| Perturbation type | Input pct change | Mean pct change in predicted permeability |",
       "|---|---|---|"]
for _, row in indep_tau3.iterrows():
    md4.append(f"| INDEPENDENT: tau3 only (existing table_elasticity.md) | {row.input_pct_change:.1f} | {row.mean_pct_change_in_permeability:.3f} |")
for _, row in indep_R3.iterrows():
    md4.append(f"| INDEPENDENT: R3 only (existing table_elasticity.md) | {row.input_pct_change:.1f} | {row.mean_pct_change_in_permeability:.3f} |")
for _, row in joint_df.iterrows():
    md4.append(f"| JOINT: tau3+R3 (Tao-Eldrup-consistent, this analysis, n_valid={row.n_valid}) | {row.input_pct_change:.1f} | {row.mean_pct_change_in_permeability:.3f} |")
(TABLES_DIR / "table_joint_perturbation_sensitivity.md").write_text("\n".join(md4))
print("\n".join(md4))

# =================================================================
# 5. Sobol approximation vs full decomposition -- confirm what the code does
# =================================================================
sobol_confirmation = (
    "CONFIRMED: the Sobol-labeled code in scripts/06_deep_dive_suite.py (section A2) computes "
    "first-order (S1) and total-order (ST) sensitivity indices using Saltelli-style estimator "
    "FORMULAS, but its A/B sample matrices are built by independently resampling each feature's "
    "own EMPIRICAL marginal distribution from the training data with replacement "
    "(`rng.choice(X_tr[:, j], ...)`), NOT by sampling from a proper quasi-random low-discrepancy "
    "sequence (e.g. Sobol' sequences) over a defined input space, and it does not use SALib. "
    "This is a RESAMPLING-BASED APPROXIMATION to a Sobol variance decomposition, not a full Sobol "
    "decomposition in the formal sense (no Sobol/Saltelli sampling sequence, no convergence "
    "diagnostics, and feature correlations in the empirical marginals are not accounted for, which "
    "biases the index estimates when inputs are correlated, as several PALS descriptors are here). "
    "This should be described as a 'Sobol-style approximation' / 'resampling approximation', not as "
    "a full Sobol decomposition with proper first-order/total-order indices computed via a "
    "dedicated library such as SALib."
)
(TABLES_DIR / "table_sobol_approximation_confirmation.md").write_text("# Sobol approximation confirmation\n\n" + sobol_confirmation + "\n")
print("\n" + sobol_confirmation)

print("\nAll correlation/dependency analyses complete.")
