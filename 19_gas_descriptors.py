"""
Add published-constant gas
descriptors beyond the existing single gas_kinetic_diameter_A column, and
check whether adding them changes the main CatBoost model's holdout R2.

NO new simulation/calculation is performed here -- every value below is a
widely tabulated, published physical constant for these 8 common small
gases, taken from standard reference sources (NIST WebBook; Poling,
Prausnitz & O'Connell, "The Properties of Gases and Liquids", 5th ed.,
McGraw-Hill, 2001, Appendix A (critical properties, acentric factor) and
Appendix B (Lennard-Jones parameters); CRC Handbook of Chemistry and
Physics (polarizability)). Nothing here is computed from this project's
own data or fabricated -- if a constant were not well established for one
of the dataset's gases, that cell is left blank and flagged, not guessed.

Only the 8 gas species that actually occur in
data/pals_permeability_MODELING_READY.csv are included: He, H2, O2, N2,
Ar, CH4, Ne, CO2 (confirmed via df['gas'].unique()).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import catboost as cb
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).parent))
from features_lib import load_clean, build_features, BASE, NUMERIC_FEATURE_COLS_RAW

MODELS_DIR = BASE / "models"
TABLES_DIR = BASE / "tables"
DATA_DIR = BASE / "data"

def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

# =================================================================
# Published gas-constant lookup table.
#   Tc_K              : critical temperature, K
#                        (Poling/Prausnitz/O'Connell Appendix A; NIST WebBook)
#   polarizability_A3  : mean electronic polarizability, cubic Angstrom (= 10^-24 cm^3)
#                        (CRC Handbook of Chemistry and Physics, "Atomic and
#                         Molecular Polarizabilities" table)
#   LJ_sigma_A         : Lennard-Jones size parameter sigma, Angstrom
#   LJ_eps_over_k_K    : Lennard-Jones well-depth parameter eps/k_B, K
#                        (both LJ params: Poling/Prausnitz/O'Connell Appendix B,
#                         "Lennard-Jones Potentials as Determined from Viscosity Data")
#   molar_mass_gmol    : g/mol (standard atomic weights)
#   acentric_factor    : Pitzer acentric factor omega, dimensionless
#                        (Poling/Prausnitz/O'Connell Appendix A). He is
#                        quantum-anomalous and its "acentric factor" is not a
#                        physically meaningful corresponding-states parameter;
#                        reported here only because it is tabulated, with a note.
# =================================================================
GAS_CONSTANTS = {
    "He":  dict(Tc_K=5.19,   polarizability_A3=0.205, LJ_sigma_A=2.551, LJ_eps_over_k_K=10.22,  molar_mass_gmol=4.003,  acentric_factor=-0.390, note="quantum gas; omega not a meaningful corresponding-states parameter for He"),
    "H2":  dict(Tc_K=33.19,  polarizability_A3=0.787, LJ_sigma_A=2.827, LJ_eps_over_k_K=59.7,   molar_mass_gmol=2.016,  acentric_factor=-0.216, note=""),
    "Ne":  dict(Tc_K=44.4,   polarizability_A3=0.396, LJ_sigma_A=2.820, LJ_eps_over_k_K=32.8,   molar_mass_gmol=20.18,  acentric_factor=-0.029, note=""),
    "O2":  dict(Tc_K=154.6,  polarizability_A3=1.58,  LJ_sigma_A=3.467, LJ_eps_over_k_K=106.7,  molar_mass_gmol=32.00,  acentric_factor=0.022,  note=""),
    "N2":  dict(Tc_K=126.2,  polarizability_A3=1.74,  LJ_sigma_A=3.798, LJ_eps_over_k_K=71.4,   molar_mass_gmol=28.01,  acentric_factor=0.037,  note=""),
    "Ar":  dict(Tc_K=150.8,  polarizability_A3=1.64,  LJ_sigma_A=3.542, LJ_eps_over_k_K=93.3,   molar_mass_gmol=39.95,  acentric_factor=-0.002, note=""),
    "CH4": dict(Tc_K=190.4,  polarizability_A3=2.59,  LJ_sigma_A=3.758, LJ_eps_over_k_K=148.6,  molar_mass_gmol=16.04,  acentric_factor=0.011,  note=""),
    "CO2": dict(Tc_K=304.1,  polarizability_A3=2.91,  LJ_sigma_A=3.941, LJ_eps_over_k_K=195.2,  molar_mass_gmol=44.01,  acentric_factor=0.224,  note=""),
}

df = pd.read_csv(DATA_DIR / "pals_permeability_MODELING_READY.csv", dtype=str, keep_default_na=False)
gases_present = sorted(df["gas"].unique().tolist())
print(f"Distinct gas values present in dataset: {gases_present}")
missing_gas = [g for g in gases_present if g not in GAS_CONSTANTS]
if missing_gas:
    print(f"WARNING: no lookup entry for {missing_gas} -- these would need to be added before merging.")

# ---- merge onto a COPY of the dataset (original left untouched) ----
df_aug = df.copy()
perm_temp_C = pd.to_numeric(df_aug["permeability_temperature_C_value"], errors="coerce")
T_row_K = perm_temp_C + 273.15

new_cols = ["gas_Tc_K", "gas_polarizability_A3", "gas_LJ_sigma_A", "gas_LJ_eps_over_k_K",
            "gas_molar_mass_gmol", "gas_acentric_factor", "gas_condensability_TcOverT"]
for c in new_cols:
    df_aug[c] = np.nan

for g, consts in GAS_CONSTANTS.items():
    mask = (df_aug["gas"] == g).values
    df_aug.loc[mask, "gas_Tc_K"] = consts["Tc_K"]
    df_aug.loc[mask, "gas_polarizability_A3"] = consts["polarizability_A3"]
    df_aug.loc[mask, "gas_LJ_sigma_A"] = consts["LJ_sigma_A"]
    df_aug.loc[mask, "gas_LJ_eps_over_k_K"] = consts["LJ_eps_over_k_K"]
    df_aug.loc[mask, "gas_molar_mass_gmol"] = consts["molar_mass_gmol"]
    df_aug.loc[mask, "gas_acentric_factor"] = consts["acentric_factor"]
    df_aug.loc[mask, "gas_condensability_TcOverT"] = consts["Tc_K"] / T_row_K[mask]

out_csv = DATA_DIR / "pals_permeability_MODELING_READY_with_gas_descriptors.csv"
df_aug.to_csv(out_csv, index=False)
print(f"Wrote {out_csv} ({df_aug.shape[0]} rows x {df_aug.shape[1]} cols); "
      f"original data/pals_permeability_MODELING_READY.csv left untouched.")

# ---- markdown lookup table ----
TABLES_DIR.mkdir(exist_ok=True)
lines = ["# Published gas-constant lookup table (new descriptors)",
         "",
         "Sources: NIST WebBook; Poling, Prausnitz & O'Connell, *The Properties of",
         "Gases and Liquids*, 5th ed. (McGraw-Hill, 2001), Appendix A (Tc, acentric",
         "factor) and Appendix B (Lennard-Jones sigma, eps/k); CRC Handbook of",
         "Chemistry and Physics (polarizability). All values are widely tabulated",
         "literature constants, not computed or fit from this project's own data.",
         "",
         "| Gas | Tc (K) | Polarizability (\u00c5\u00b3) | LJ sigma (\u00c5) | LJ eps/k (K) | Molar mass (g/mol) | Acentric factor omega | Source | Notes |",
         "|---|---|---|---|---|---|---|---|---|"]
for g in gases_present:
    if g not in GAS_CONSTANTS:
        lines.append(f"| {g} | -- | -- | -- | -- | -- | -- | NOT FOUND -- no well-established public value located; left blank, not invented | gas present in dataset but no lookup entry |")
        continue
    c = GAS_CONSTANTS[g]
    lines.append(f"| {g} | {c['Tc_K']} | {c['polarizability_A3']} | {c['LJ_sigma_A']} | {c['LJ_eps_over_k_K']} | "
                 f"{c['molar_mass_gmol']} | {c['acentric_factor']} | NIST WebBook / Poling-Prausnitz-O'Connell Appendix A-B / CRC Handbook | {c['note']}|")
lines.append("")
lines.append("Additionally, a per-row condensability proxy `gas_condensability_TcOverT = Tc / T_permeability_test` "
             "was computed using each row's own reported permeability test temperature (not a looked-up constant).")
(TABLES_DIR / "table_gas_descriptors_lookup.md").write_text("\n".join(lines))
print(f"Wrote {TABLES_DIR / 'table_gas_descriptors_lookup.md'}")

# =================================================================
# Quick refit check: same CatBoost config/split as 06_deep_dive_suite.py's
# main_model, with the new gas descriptors added to the existing feature set.
# =================================================================
X_df, y, groups, paper_groups, feature_names, df_full = build_features(load_clean("strict"))

# Re-derive the same new columns on df_full (row-aligned with build_features' output,
# which drops rows with missing target but keeps row order).
df_full_aug = df_full.copy()
for c in new_cols:
    df_full_aug[c] = np.nan
perm_temp_C2 = pd.to_numeric(df_full_aug["permeability_temperature_C_value"], errors="coerce")
T_row_K2 = perm_temp_C2 + 273.15
for g, consts in GAS_CONSTANTS.items():
    mask = (df_full_aug["gas"] == g).values
    df_full_aug.loc[mask, "gas_Tc_K"] = consts["Tc_K"]
    df_full_aug.loc[mask, "gas_polarizability_A3"] = consts["polarizability_A3"]
    df_full_aug.loc[mask, "gas_LJ_sigma_A"] = consts["LJ_sigma_A"]
    df_full_aug.loc[mask, "gas_LJ_eps_over_k_K"] = consts["LJ_eps_over_k_K"]
    df_full_aug.loc[mask, "gas_molar_mass_gmol"] = consts["molar_mass_gmol"]
    df_full_aug.loc[mask, "gas_acentric_factor"] = consts["acentric_factor"]
    df_full_aug.loc[mask, "gas_condensability_TcOverT"] = consts["Tc_K"] / T_row_K2[mask]

X_new = pd.concat([X_df.reset_index(drop=True), df_full_aug[new_cols].reset_index(drop=True)], axis=1).fillna(0)
X_new_arr = X_new.values.astype(float)
X_base_arr = X_df.values.astype(float)

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
train_idx, test_idx = next(gss.split(X_base_arr, y, groups=groups))

def fit_eval(Xarr):
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(Xarr[train_idx]); X_te = scaler.transform(Xarr[test_idx])
    y_tr, y_te = y[train_idx], y[test_idx]
    m = cb.CatBoostRegressor(n_estimators=400, depth=5, learning_rate=0.05, random_seed=0, verbose=False)
    m.fit(X_tr, y_tr)
    return r2(y_te, m.predict(X_te))

r2_baseline = fit_eval(X_base_arr)
r2_with_gas_desc = fit_eval(X_new_arr)
print(f"\nBaseline CatBoost holdout R2 (existing features, same split as 06_deep_dive_suite.py main_model): {r2_baseline:.4f}")
print(f"CatBoost holdout R2 WITH new gas descriptors added: {r2_with_gas_desc:.4f}")
print(f"Delta R2 = {r2_with_gas_desc - r2_baseline:+.4f}")

pd.DataFrame([
    dict(model="CatBoost_baseline_existing_features", R2=r2_baseline, n_features=X_base_arr.shape[1]),
    dict(model="CatBoost_with_new_gas_descriptors", R2=r2_with_gas_desc, n_features=X_new_arr.shape[1]),
]).to_csv(MODELS_DIR / "gas_descriptor_refit_check.csv", index=False)
print(f"Wrote {MODELS_DIR / 'gas_descriptor_refit_check.csv'}")
