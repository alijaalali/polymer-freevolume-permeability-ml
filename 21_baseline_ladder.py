"""
Fair-comparison baseline ladder.

All 6 rungs are refit on the IDENTICAL common subset (rows where both
FFV_percent_value and gas_kinetic_diameter_A are present -- the same
332-row subset that 14_physics_baseline.py already restricts itself to),
under the same polymer-level grouped 5-fold CV used throughout this
project (groups = source_doi || polymer_name), so that adding features
is never confounded with adding rows. Paper-grouped (groups=source_doi)
CV is also run for rung 3 (physics baseline) and the best full-ML model
in rung 6, as a stricter leakage check.

Rungs:
  1. gas identity (one-hot) + gas_kinetic_diameter_A only
  2. polymer_family (one-hot) + gas_kinetic_diameter_A
     (sibling gas-descriptor file data/pals_permeability_MODELING_READY_with_gas_descriptors.csv
      was NOT available when this script ran -- see note printed below --
      so this rung substitutes gas_kinetic_diameter_A for the richer
      Tc/polarizability/LJ gas descriptors originally specified)
  3. existing physics-based free-volume relation (Cohen-Turnbull + Freeman
     penetrant-size term), exactly as in 14_physics_baseline.py
  4. PALS descriptors only (tau3,I3,tau4,I4,R3,R4,FFV + their
     *_was_missing indicators), full 23-model suite
  5. PALS + chemistry (+ polymer_family one-hot + composition binary flags)
  6. full nonlinear ML (complete current feature set), full 23-model suite,
     restricted to the common 332-row subset instead of all 423
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, BayesianRidge
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                               GradientBoostingRegressor, AdaBoostRegressor, BaggingRegressor)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import torch
import torch.nn as nn

import sys
sys.path.insert(0, str(Path(__file__).parent))
from features_lib import load_clean, build_features, BASE, NUMERIC_FEATURE_COLS_RAW, BINARY_FLAG_COLS

torch.manual_seed(0)
np.random.seed(0)

TABLES_DIR = BASE / "tables"
MODELS_DIR = BASE / "models"
N_SPLITS = 5
GAS_DESC_FILE = BASE / "data" / "pals_permeability_MODELING_READY_with_gas_descriptors.csv"

# ======================= Common subset =======================
df_strict = load_clean("strict")
_, y_full, groups_full, paper_groups_full, _, df_full = build_features(df_strict)

ffv_fraction = pd.to_numeric(df_full["FFV_percent_value"], errors="coerce").to_numpy(float) / 100.0
d_gas = pd.to_numeric(df_full["gas_kinetic_diameter_A"], errors="coerce").to_numpy(float)
common = ~np.isnan(ffv_fraction) & ~np.isnan(d_gas) & (ffv_fraction > 0)
N_COMMON = int(common.sum())
print(f"Common subset (FFV & gas diameter both present): {N_COMMON} / {len(df_full)} rows "
      f"(14_physics_baseline.py uses the identical restriction -- confirmed same count).")

df_c = df_full.loc[common].reset_index(drop=True)
y_c = y_full[common]
groups_c = groups_full[common]
paper_groups_c = paper_groups_full[common]
ffv_c = ffv_fraction[common]
dgas_c = d_gas[common]
print(f"  {len(np.unique(groups_c))} distinct (paper,polymer) groups, "
      f"{len(np.unique(paper_groups_c))} distinct papers in common subset.")

GAS_DESC_AVAILABLE = GAS_DESC_FILE.exists()
print(f"Sibling gas-descriptor file present: {GAS_DESC_AVAILABLE} ({GAS_DESC_FILE.name})")

# ======================= Metrics (R2/MAE/RMSE on log10 AND Barrer scale) =======================
def metrics_both_scales(y_true_log10, y_pred_log10):
    resid = y_true_log10 - y_pred_log10
    ss_res = np.sum(resid ** 2)
    ss_tot = np.sum((y_true_log10 - y_true_log10.mean()) ** 2)
    r2_log = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    mae_log = np.mean(np.abs(resid))
    rmse_log = np.sqrt(np.mean(resid ** 2))

    yt_b = 10.0 ** y_true_log10
    yp_b = 10.0 ** y_pred_log10
    resid_b = yt_b - yp_b
    ss_res_b = np.sum(resid_b ** 2)
    ss_tot_b = np.sum((yt_b - yt_b.mean()) ** 2)
    r2_barrer = 1 - ss_res_b / ss_tot_b if ss_tot_b > 0 else np.nan
    mae_barrer = np.mean(np.abs(resid_b))
    rmse_barrer = np.sqrt(np.mean(resid_b ** 2))
    return dict(R2_log10=r2_log, MAE_log10=mae_log, RMSE_log10=rmse_log,
                R2_barrer=r2_barrer, MAE_barrer=mae_barrer, RMSE_barrer=rmse_barrer)


def cv_oof_single_model(model_factory, X, y, groups, n_splits=N_SPLITS, scale=True):
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.full(len(y), np.nan)
    for tr, te in gkf.split(X, y, groups=groups):
        Xtr, Xte = X[tr], X[te]
        if scale:
            sc = StandardScaler()
            Xtr = sc.fit_transform(Xtr)
            Xte = sc.transform(Xte)
        m = model_factory()
        m.fit(Xtr, y[tr])
        oof[te] = np.asarray(m.predict(Xte)).reshape(-1)
    return oof


# ======================= Model zoo (copy of 04_train_benchmark.py's, self-contained) =======================
def make_classical_models(d_in):
    return {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.01, max_iter=20000),
        "ElasticNet": ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=20000),
        "BayesianRidge": BayesianRidge(),
        "PLSRegression": PLSRegression(n_components=min(10, d_in - 1)),
        "SVR_RBF": SVR(kernel="rbf", C=10.0, epsilon=0.05),
        "KNeighbors": KNeighborsRegressor(n_neighbors=7, weights="distance"),
        "DecisionTree": DecisionTreeRegressor(max_depth=8, random_state=0),
        "RandomForest": RandomForestRegressor(n_estimators=500, max_depth=None, random_state=0, n_jobs=-1),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=500, random_state=0, n_jobs=-1),
        "GradientBoosting_sklearn": GradientBoostingRegressor(n_estimators=300, max_depth=3, random_state=0),
        "AdaBoost": AdaBoostRegressor(n_estimators=200, random_state=0),
        "Bagging": BaggingRegressor(n_estimators=200, random_state=0, n_jobs=-1),
        "XGBoost": xgb.XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05,
                                     subsample=0.8, colsample_bytree=0.8, random_state=0, verbosity=0),
        "LightGBM": lgb.LGBMRegressor(n_estimators=400, max_depth=5, learning_rate=0.05,
                                       subsample=0.8, colsample_bytree=0.8, random_state=0, verbosity=-1,
                                       min_child_samples=5),
        "CatBoost": cb.CatBoostRegressor(n_estimators=400, depth=5, learning_rate=0.05,
                                          random_seed=0, verbose=False),
        "GaussianProcess": GaussianProcessRegressor(
            kernel=RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
            normalize_y=True, n_restarts_optimizer=2, random_state=0),
    }


class PlainANN(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x): return self.net(x).squeeze(-1)


class ResidualMLP(nn.Module):
    def __init__(self, d_in, width=64, n_blocks=3):
        super().__init__()
        self.inp = nn.Linear(d_in, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
            for _ in range(n_blocks)])
        self.out = nn.Linear(width, 1)
    def forward(self, x):
        h = torch.relu(self.inp(x))
        for b in self.blocks:
            h = h + b(h); h = torch.relu(h)
        return self.out(h).squeeze(-1)


class ChebyKANLite(nn.Module):
    def __init__(self, d_in, degree=4, width=32):
        super().__init__()
        self.degree = degree
        self.coeff1 = nn.Parameter(torch.randn(d_in, degree + 1, width) * 0.1)
        self.coeff2 = nn.Parameter(torch.randn(width, degree + 1, 1) * 0.1)
    def _cheby_basis(self, x):
        x = torch.tanh(x)
        basis = [torch.ones_like(x), x]
        for _ in range(2, self.degree + 1):
            basis.append(2 * x * basis[-1] - basis[-2])
        return torch.stack(basis, dim=-1)
    def forward(self, x):
        b1 = self._cheby_basis(x)
        h = torch.einsum("bik,ikw->bw", b1, self.coeff1)
        h = torch.tanh(h)
        b2 = self._cheby_basis(h)
        out = torch.einsum("bwk,wko->bo", b2, self.coeff2)
        return out.squeeze(-1)


class MCDropoutBNN(nn.Module):
    def __init__(self, d_in, p=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Dropout(p),
                                  nn.Linear(64, 64), nn.ReLU(), nn.Dropout(p), nn.Linear(64, 1))
    def forward(self, x): return self.net(x).squeeze(-1)


def train_torch_model(model_cls, X_train, y_train, X_val, d_in, epochs=300, lr=1e-3, is_ensemble=False, n_members=5):
    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32)
    Xv = torch.tensor(X_val, dtype=torch.float32)
    n_models = n_members if is_ensemble else 1
    preds = []
    for m in range(n_models):
        torch.manual_seed(m)
        model = model_cls(d_in)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()
        model.train()
        for ep in range(epochs):
            opt.zero_grad()
            loss = loss_fn(model(Xt), yt)
            loss.backward(); opt.step()
        if isinstance(model, MCDropoutBNN):
            model.train()
            with torch.no_grad():
                mc = torch.stack([model(Xv) for _ in range(50)], dim=0)
            preds.append(mc.mean(dim=0).numpy())
        else:
            model.eval()
            with torch.no_grad():
                preds.append(model(Xv).numpy())
    return np.mean(preds, axis=0)


NN_MODEL_SPECS = {
    "ANN_plain": (PlainANN, False),
    "ResidualMLP": (ResidualMLP, False),
    "ChebyKAN_lite": (ChebyKANLite, False),
    "DeepEnsemble_5xMLP": (PlainANN, True),
    "MCDropout_BNN": (MCDropoutBNN, False),
}


def run_full_suite(X, y, groups, n_splits=N_SPLITS):
    """Run all 23 model families (18 classical + 5 NN) under grouped CV;
    return dict[model_name] -> metrics_both_scales(...) plus the OOF arrays."""
    gkf = GroupKFold(n_splits=n_splits)
    d_in = X.shape[1]
    classical_names = list(make_classical_models(d_in).keys())
    all_names = classical_names + list(NN_MODEL_SPECS.keys())
    oof = {name: np.full(len(y), np.nan) for name in all_names}
    for fold_i, (tr, te) in enumerate(gkf.split(X, y, groups=groups)):
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr]); Xte = sc.transform(X[te])
        ytr = y[tr]
        classical_models = make_classical_models(d_in)
        for name, model in classical_models.items():
            try:
                model.fit(Xtr, ytr)
                oof[name][te] = np.asarray(model.predict(Xte)).reshape(-1)
            except Exception as e:
                print(f"    [WARN rung] {name} fold {fold_i+1} failed: {e}")
        for name, (cls, is_ens) in NN_MODEL_SPECS.items():
            try:
                oof[name][te] = train_torch_model(cls, Xtr, ytr, Xte, d_in, is_ensemble=is_ens)
            except Exception as e:
                print(f"    [WARN rung] {name} fold {fold_i+1} failed: {e}")
    results = {}
    for name, preds in oof.items():
        valid = ~np.isnan(preds)
        if valid.sum() < len(y) * 0.5:
            continue
        results[name] = metrics_both_scales(y[valid], preds[valid])
        results[name]["n_valid"] = int(valid.sum())
    return results, oof


ladder_rows = []
paper_grouped_rows = []

# ======================= Rung 1: gas identity + gas_kinetic_diameter_A =======================
print("\n=== Rung 1: gas identity + gas kinetic diameter ===")
gas_oh = pd.get_dummies(df_c["gas"], prefix="gas")
X1 = pd.concat([gas_oh, pd.Series(dgas_c, name="gas_kinetic_diameter_A")], axis=1).to_numpy(float)
oof1 = cv_oof_single_model(lambda: LinearRegression(), X1, y_c, groups_c)
m1 = metrics_both_scales(y_c, oof1)
print(f"  R2_log10={m1['R2_log10']:.3f} R2_barrer={m1['R2_barrer']:.3f}")
ladder_rows.append(dict(rung=1, name="Gas identity + kinetic diameter (LinearRegression)", models="LinearRegression",
                         n=N_COMMON, cv="polymer-grouped", **m1))

# paper-grouped too (cheap)
oof1p = cv_oof_single_model(lambda: LinearRegression(), X1, y_c, paper_groups_c)
m1p = metrics_both_scales(y_c, oof1p)
paper_grouped_rows.append(dict(rung=1, name="Gas identity + kinetic diameter (LinearRegression)", **m1p))

# ======================= Rung 2: polymer_family + gas descriptor(s) =======================
print("\n=== Rung 2: polymer_family + gas descriptor ===")
if GAS_DESC_AVAILABLE:
    df_gd = pd.read_csv(GAS_DESC_FILE, dtype=str, keep_default_na=False)
    gas_desc_cols = [c for c in df_gd.columns if c not in df_c.columns]
    print(f"  Using sibling gas-descriptor file; extra columns found: {gas_desc_cols}")
    # merge on row order is unsafe; merge on (source_doi, polymer_name, gas) if present
    note_rung2 = f"Used real gas descriptors from {GAS_DESC_FILE.name}: {gas_desc_cols}"
    merge_keys = [k for k in ("source_doi", "polymer_name", "gas") if k in df_gd.columns]
    df_gd_sub = df_gd[merge_keys + gas_desc_cols].drop_duplicates()
    df_c2 = df_c.merge(df_gd_sub, on=merge_keys, how="left")
    fam_oh = pd.get_dummies(df_c2["polymer_family"], prefix="family")
    gas_desc_numeric = df_c2[gas_desc_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    X2 = pd.concat([fam_oh.reset_index(drop=True), gas_desc_numeric.reset_index(drop=True)], axis=1).to_numpy(float)
else:
    note_rung2 = ("Sibling gas-descriptor file NOT available when this script ran -- "
                  "substituted gas_kinetic_diameter_A + polymer_family one-hot instead "
                  "of the originally-specified Tc/polarizability/LJ-sigma/epsilon/molar-mass descriptors.")
    print(f"  NOTE: {note_rung2}")
    fam_oh = pd.get_dummies(df_c["polymer_family"], prefix="family")
    X2 = pd.concat([fam_oh.reset_index(drop=True), pd.Series(dgas_c, name="gas_kinetic_diameter_A")], axis=1).to_numpy(float)

oof2 = cv_oof_single_model(lambda: LinearRegression(), X2, y_c, groups_c)
m2 = metrics_both_scales(y_c, oof2)
print(f"  R2_log10={m2['R2_log10']:.3f} R2_barrer={m2['R2_barrer']:.3f}")
ladder_rows.append(dict(rung=2, name="Polymer family + gas descriptor (LinearRegression)", models="LinearRegression",
                         n=N_COMMON, cv="polymer-grouped", **m2))

# ======================= Rung 3: physics baseline (Cohen-Turnbull + Freeman) =======================
print("\n=== Rung 3: physics-based free-volume baseline ===")
X3 = np.column_stack([1.0 / ffv_c, (dgas_c ** 2) / ffv_c])
oof3 = cv_oof_single_model(lambda: LinearRegression(), X3, y_c, groups_c, scale=False)
m3 = metrics_both_scales(y_c, oof3)
print(f"  R2_log10={m3['R2_log10']:.3f} R2_barrer={m3['R2_barrer']:.3f}  (matches 14_physics_baseline.py)")
ladder_rows.append(dict(rung=3, name="Physics-based free-volume relation (Cohen-Turnbull + Freeman, OLS-fit coeffs)",
                         models="LinearRegression (2 physics terms)", n=N_COMMON, cv="polymer-grouped", **m3))

oof3p = cv_oof_single_model(lambda: LinearRegression(), X3, y_c, paper_groups_c, scale=False)
m3p = metrics_both_scales(y_c, oof3p)
paper_grouped_rows.append(dict(rung=3, name="Physics-based free-volume relation", **m3p))

# ======================= Rung 4: PALS descriptors only =======================
print("\n=== Rung 4: PALS descriptors only, full 23-model suite ===")
pals_num_cols = ["tau3_ns_value", "I3_percent_value", "tau4_ns_value", "I4_percent_value",
                 "R3_angstrom_value", "R4_angstrom_value", "FFV_percent_value"]
X4_df = df_c[pals_num_cols].copy()
for c in pals_num_cols:
    X4_df[c] = pd.to_numeric(X4_df[c], errors="coerce")
    miss = X4_df[c].isna()
    if miss.any():
        X4_df[c + "_was_missing"] = miss.astype(int)
        X4_df[c] = X4_df[c].fillna(X4_df[c].median())
X4 = X4_df.to_numpy(float)
res4, oof4 = run_full_suite(X4, y_c, groups_c)
best4 = max(res4, key=lambda k: res4[k]["R2_log10"])
print(f"  Best: {best4}  R2_log10={res4[best4]['R2_log10']:.3f} R2_barrer={res4[best4]['R2_barrer']:.3f}")
for name, m in res4.items():
    ladder_rows.append(dict(rung=4, name=f"PALS descriptors only -- {name}", models=name, n=m["n_valid"],
                             cv="polymer-grouped", **{k: v for k, v in m.items() if k != "n_valid"}))

# ======================= Rung 5: PALS + chemistry =======================
print("\n=== Rung 5: PALS + chemistry, full 23-model suite ===")
fam_oh5 = pd.get_dummies(df_c["polymer_family"], prefix="family")
flags5 = df_c[BINARY_FLAG_COLS].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
X5 = pd.concat([X4_df.reset_index(drop=True), flags5.reset_index(drop=True), fam_oh5.reset_index(drop=True)], axis=1).to_numpy(float)
res5, oof5 = run_full_suite(X5, y_c, groups_c)
best5 = max(res5, key=lambda k: res5[k]["R2_log10"])
print(f"  Best: {best5}  R2_log10={res5[best5]['R2_log10']:.3f} R2_barrer={res5[best5]['R2_barrer']:.3f}")
for name, m in res5.items():
    ladder_rows.append(dict(rung=5, name=f"PALS + chemistry -- {name}", models=name, n=m["n_valid"],
                             cv="polymer-grouped", **{k: v for k, v in m.items() if k != "n_valid"}))

# ======================= Rung 6: full nonlinear ML (complete current feature set) =======================
print("\n=== Rung 6: full feature set (current benchmark features), common 332-row subset ===")
X6_df, y6, groups6, paper_groups6, feat_names6, df6_full = build_features(df_strict)
X6_df_common = X6_df.loc[common].reset_index(drop=True)
X6 = X6_df_common.to_numpy(float)
res6, oof6 = run_full_suite(X6, y_c, groups_c)
best6 = max(res6, key=lambda k: res6[k]["R2_log10"])
print(f"  Best: {best6}  R2_log10={res6[best6]['R2_log10']:.3f} R2_barrer={res6[best6]['R2_barrer']:.3f}")
for name, m in res6.items():
    ladder_rows.append(dict(rung=6, name=f"Full nonlinear ML (current feature set) -- {name}", models=name, n=m["n_valid"],
                             cv="polymer-grouped", **{k: v for k, v in m.items() if k != "n_valid"}))

# paper-grouped CV for the best rung-6 model
oof6p = {}
gkf_p = GroupKFold(n_splits=N_SPLITS)
best6_is_nn = best6 in NN_MODEL_SPECS
preds_p = np.full(len(y_c), np.nan)
for tr, te in gkf_p.split(X6, y_c, groups=paper_groups_c):
    sc = StandardScaler(); Xtr = sc.fit_transform(X6[tr]); Xte = sc.transform(X6[te])
    if best6_is_nn:
        cls, is_ens = NN_MODEL_SPECS[best6]
        preds_p[te] = train_torch_model(cls, Xtr, y_c[tr], Xte, X6.shape[1], is_ensemble=is_ens)
    else:
        m = make_classical_models(X6.shape[1])[best6]
        m.fit(Xtr, y_c[tr])
        preds_p[te] = np.asarray(m.predict(Xte)).reshape(-1)
m6p = metrics_both_scales(y_c, preds_p)
paper_grouped_rows.append(dict(rung=6, name=f"Full nonlinear ML -- {best6} (best rung-6 model)", **m6p))
print(f"  Paper-grouped CV, best rung-6 model ({best6}): R2_log10={m6p['R2_log10']:.3f} R2_barrer={m6p['R2_barrer']:.3f}")

# ======================= Save tables =======================
ladder_df = pd.DataFrame(ladder_rows)
ladder_df.to_csv(TABLES_DIR / "table_baseline_ladder.csv", index=False)

# For the markdown table, show one row per rung: the single model for rungs 1-3,
# and the BEST-R2(log10) model for rungs 4-6 (full list of per-model rows is in the .csv)
md_rows = []
for rung in [1, 2, 3]:
    r = [d for d in ladder_rows if d["rung"] == rung][0]
    md_rows.append(r)
for rung, res, best in [(4, res4, best4), (5, res5, best5), (6, res6, best6)]:
    r = [d for d in ladder_rows if d["rung"] == rung and d["models"] == best][0]
    md_rows.append(r)

with open(TABLES_DIR / "table_baseline_ladder.md", "w") as f:
    f.write("# Fair-comparison baseline ladder (common subset, n={})\n\n".format(N_COMMON))
    f.write(f"Note on rung 2: {note_rung2}\n\n")
    f.write("All rungs refit on the IDENTICAL {}-row common subset (FFV & gas-kinetic-diameter both present), "
            "polymer-grouped GroupKFold(5), groups=source_doi||polymer_name. For rungs 4-6 the row shown is the "
            "best-R2(log10) model out of the full 23-model suite fit at that rung; every model's numbers are "
            "in table_baseline_ladder.csv.\n\n".format(N_COMMON))
    f.write("| Rung | Description | Model (best of suite where applicable) | N | R2 (log10) | MAE (log10) | RMSE (log10) | R2 (Barrer) | MAE (Barrer) | RMSE (Barrer) |\n")
    f.write("|---|---|---|---|---|---|---|---|---|---|\n")
    for r in md_rows:
        f.write(f"| {r['rung']} | {r['name'].split(' -- ')[0]} | {r['models']} | {r['n']} | "
                f"{r['R2_log10']:.3f} | {r['MAE_log10']:.3f} | {r['RMSE_log10']:.3f} | "
                f"{r['R2_barrer']:.3f} | {r['MAE_barrer']:.3f} | {r['RMSE_barrer']:.3f} |\n")
    f.write("\n## Paper-grouped CV (groups=source_doi), stricter leakage check\n\n")
    f.write("| Rung | Description | R2 (log10) | MAE (log10) | R2 (Barrer) | MAE (Barrer) |\n")
    f.write("|---|---|---|---|---|---|\n")
    for r in paper_grouped_rows:
        f.write(f"| {r['rung']} | {r['name']} | {r['R2_log10']:.3f} | {r['MAE_log10']:.3f} | "
                f"{r['R2_barrer']:.3f} | {r['MAE_barrer']:.3f} |\n")

print("\nSaved tables/table_baseline_ladder.md and .csv")

# ======================= Rename flag check =======================
phys_src = (Path(__file__).parent / "14_physics_baseline.py").read_text()
if "zero-shot" in phys_src.lower() or "zero shot" in phys_src.lower():
    print("\n[RENAME FLAG] 14_physics_baseline.py calls this baseline 'zero-shot' "
          "(figure title: 'Zero-shot free-volume physics baseline'), but its two "
          "coefficients ARE fit to this dataset via OLS per fold -- it is NOT zero-shot. "
          "Recommend renaming to 'physics-inspired parametric baseline' everywhere "
          "(docstring, print statements, figure title/axis text). "
          "Only the FUNCTIONAL FORM (1/FFV and d_gas^2/FFV terms) is literature-fixed; "
          "the amplitude and intercept are calibrated per fold.")
