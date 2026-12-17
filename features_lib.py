"""Shared feature-construction logic so every analysis script builds the
exact same X/y/groups from the modeling-ready CSV. Import build_features()."""
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent

NUMERIC_FEATURE_COLS_RAW = [
    "tau3_ns_value", "I3_percent_value", "tau4_ns_value", "I4_percent_value",
    "R3_angstrom_value", "R4_angstrom_value", "FFV_percent_value",
    "PALS_temperature_C_value", "permeability_temperature_C_value",
    "permeability_pressure_atm_value", "gas_kinetic_diameter_A",
]
BINARY_FLAG_COLS = ["has_6FDA","has_CF3_or_fluorinated","has_triptycene","has_spiro_contorted",
                    "is_thermally_rearranged","has_sulfone","has_silicon","is_crosslinked","is_aged_or_treated"]
CATEGORICAL_COLS = ["polymer_family", "fitting_program_clean", "lifetime_component_model_clean",
                    "measurement_atmosphere_clean", "FFV_method_clean", "gas"]


def load_clean(which="strict"):
    fname = "pals_permeability_MODELING_READY.csv" if which == "strict" else "pals_permeability_BROAD_MODELING_READY.csv"
    df = pd.read_csv(BASE / "data" / fname, dtype=str, keep_default_na=False)
    return df


def build_features(df, drop_cols=None, extra_passthrough_cat=None):
    """Return (X_df, y, groups, source_groups, feature_names) for the given dataframe.
    drop_cols: optional list of raw feature-group names to exclude, one or more of
      {'pals_numeric','protocol','chemistry','family','gas_identity'} -- used for ablations.
    """
    drop_cols = drop_cols or []
    df = df.copy()
    for c in NUMERIC_FEATURE_COLS_RAW:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["log10_permeability_barrer"] = pd.to_numeric(df.get("log10_permeability_barrer"), errors="coerce")
    if df["log10_permeability_barrer"].isna().all() and "permeability_barrer_value" in df.columns:
        df["permeability_barrer_value"] = pd.to_numeric(df["permeability_barrer_value"], errors="coerce")
        df["log10_permeability_barrer"] = np.log10(df["permeability_barrer_value"].clip(lower=1e-6))
    df = df.dropna(subset=["log10_permeability_barrer"]).reset_index(drop=True)

    for c in BINARY_FLAG_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
        else:
            df[c] = 0

    num_cols = [c for c in NUMERIC_FEATURE_COLS_RAW if "pals_numeric" not in drop_cols or c == "gas_kinetic_diameter_A"]
    if "protocol" in drop_cols:
        num_cols = [c for c in num_cols if c not in ("PALS_temperature_C_value",)]
    X_num = df[num_cols].copy() if num_cols else pd.DataFrame(index=df.index)
    missing_ind_cols = []
    for c in num_cols:
        miss = X_num[c].isna()
        if miss.any():
            ind_name = c + "_was_missing"
            X_num[ind_name] = miss.astype(int)
            missing_ind_cols.append(ind_name)
            X_num[c] = X_num[c].fillna(X_num[c].median())

    cat_cols = list(CATEGORICAL_COLS)
    if "protocol" in drop_cols:
        cat_cols = [c for c in cat_cols if c not in ("fitting_program_clean","lifetime_component_model_clean","measurement_atmosphere_clean","FFV_method_clean")]
    if "family" in drop_cols:
        cat_cols = [c for c in cat_cols if c != "polymer_family"]
    if "gas_identity" in drop_cols:
        cat_cols = [c for c in cat_cols if c != "gas"]
    for c in cat_cols:
        if c not in df.columns:
            df[c] = "not_stated"
    X_cat = pd.get_dummies(df[cat_cols], prefix=cat_cols, dummy_na=False) if cat_cols else pd.DataFrame(index=df.index)

    flag_cols = [] if "chemistry" in drop_cols else BINARY_FLAG_COLS
    X = pd.concat([X_num.reset_index(drop=True),
                   df[flag_cols].reset_index(drop=True) if flag_cols else pd.DataFrame(index=df.index),
                   X_cat.reset_index(drop=True)], axis=1)
    X = X.fillna(0)
    feature_names = list(X.columns)
    y = df["log10_permeability_barrer"].values.astype(float)
    groups = (df["source_doi"].astype(str) + "||" + df["polymer_name"].astype(str)).values
    source_groups = df["source_doi"].astype(str).values
    return X, y, groups, source_groups, feature_names, df
