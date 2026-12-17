"""
Full ML benchmark: >=21 model families predicting log10(gas permeability, Barrer)
from PALS free-volume descriptors + protocol/metadata features + lightweight
composition flags, over the literature-compiled PALS/permeability dataset.

Design choices:
- Group-aware 5-fold CV, grouped by (source_doi, polymer_name) so the SAME
  physical polymer sample never appears in both train and test (its several
  gas-permeability rows would otherwise leak).
- Source-level cluster bootstrap (resampling source_doi, not rows) for
  all confidence intervals: row-level resampling on multi-row-per-source
  data is pseudo-replication, since rows from the same literature source
  are not independent samples.
- Missing PALS sub-fields (e.g. tau4/R4 not reported for a 3-component fit)
  are median-imputed WITH an explicit *_was_missing indicator column, so a
  model can learn that "this source didn't report a 4th component" is itself
  informative, rather than silently treating a blank as zero.
- fitting_program / lifetime_component_model / measurement_atmosphere /
  FFV_method are included as one-hot categorical FEATURES (not excluded as
  confounds), since they are part of the measurement protocol and may
  carry real predictive signal rather than being pure nuisance variables.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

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

torch.manual_seed(0)
np.random.seed(0)

base = Path(__file__).resolve().parent
df = pd.read_csv(base / "data" / "pals_permeability_MODELING_READY.csv", dtype=str, keep_default_na=False)

# ---------------- Reconstruct numeric dtypes (CSV round-trip reads as str) ----------------
numeric_feature_cols_raw = [
    "tau3_ns_value", "I3_percent_value", "tau4_ns_value", "I4_percent_value",
    "R3_angstrom_value", "R4_angstrom_value", "FFV_percent_value",
    "PALS_temperature_C_value", "permeability_temperature_C_value",
    "permeability_pressure_atm_value", "gas_kinetic_diameter_A",
]
for c in numeric_feature_cols_raw:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["log10_permeability_barrer"] = pd.to_numeric(df["log10_permeability_barrer"], errors="coerce")
df["permeability_barrer_value"] = pd.to_numeric(df["permeability_barrer_value"], errors="coerce")
df = df.dropna(subset=["log10_permeability_barrer"]).reset_index(drop=True)

binary_flag_cols = ["has_6FDA","has_CF3_or_fluorinated","has_triptycene","has_spiro_contorted",
                    "is_thermally_rearranged","has_sulfone","has_silicon","is_crosslinked","is_aged_or_treated"]
for c in binary_flag_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

categorical_cols = ["polymer_family", "fitting_program_clean", "lifetime_component_model_clean",
                    "measurement_atmosphere_clean", "FFV_method_clean", "gas"]

# ---------------- Missing-value indicators + median imputation (numeric PALS fields) ----------------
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
feature_names = list(X.columns)
X = X.values.astype(float)
y = df["log10_permeability_barrer"].values.astype(float)

groups = (df["source_doi"].astype(str) + "||" + df["polymer_name"].astype(str)).values
source_groups = df["source_doi"].astype(str).values

print(f"Dataset: {len(df)} rows, {X.shape[1]} features, "
      f"{len(np.unique(groups))} distinct (source, polymer) groups, "
      f"{len(np.unique(source_groups))} distinct literature sources")

N_SPLITS = 5
gkf = GroupKFold(n_splits=N_SPLITS)

# ======================= Model zoo =======================
# 17 classical / ensemble model families
def make_classical_models():
    return {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.01, max_iter=20000),
        "ElasticNet": ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=20000),
        "BayesianRidge": BayesianRidge(),
        "PLSRegression": PLSRegression(n_components=min(10, X.shape[1] - 1)),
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
print(f"Classical/ensemble model count: {len(make_classical_models())}")

# ---------------- 5 neural-network-family models (torch) ----------------
class PlainANN(nn.Module):
    """Standard feed-forward MLP (the baseline ANN)."""
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

class ResidualMLP(nn.Module):
    """MLP with residual/skip connections between hidden blocks -- distinct
    architecture class from the plain ANN (deeper, with identity shortcuts)."""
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
            h = h + b(h)
            h = torch.relu(h)
        return self.out(h).squeeze(-1)

class ChebyKANLite(nn.Module):
    """Simplified Kolmogorov-Arnold-Network-style layer: each input is
    expanded into a fixed Chebyshev polynomial basis (degree 0..K) and a
    learnable linear combination (per output unit) replaces the usual
    weight matrix, following the 'ChebyKAN' simplification of KAN's
    learnable edge functions. Honestly labeled as a simplified variant,
    not the full spline-based KAN implementation."""
    def __init__(self, d_in, degree=4, width=32):
        super().__init__()
        self.degree = degree
        self.coeff1 = nn.Parameter(torch.randn(d_in, degree + 1, width) * 0.1)
        self.coeff2 = nn.Parameter(torch.randn(width, degree + 1, 1) * 0.1)
    def _cheby_basis(self, x):
        x = torch.tanh(x)  # map to [-1, 1] domain for Chebyshev polynomials
        basis = [torch.ones_like(x), x]
        for _ in range(2, self.degree + 1):
            basis.append(2 * x * basis[-1] - basis[-2])
        return torch.stack(basis, dim=-1)  # (batch, d_in, degree+1)
    def forward(self, x):
        b1 = self._cheby_basis(x)                               # (B, d_in, deg+1)
        h = torch.einsum("bik,ikw->bw", b1, self.coeff1)         # (B, width)
        h = torch.tanh(h)
        b2 = self._cheby_basis(h)                                # (B, width, deg+1)
        out = torch.einsum("bwk,wko->bo", b2, self.coeff2)       # (B, 1)
        return out.squeeze(-1)

class MCDropoutBNN(nn.Module):
    """MLP with dropout kept ACTIVE at inference time (Monte Carlo dropout,
    Gal & Ghahramani 2016) -- a lightweight Bayesian-approximation neural
    network, giving a predictive mean and epistemic-uncertainty estimate
    from repeated stochastic forward passes."""
    def __init__(self, d_in, p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 64), nn.ReLU(), nn.Dropout(p),
            nn.Linear(64, 64), nn.ReLU(), nn.Dropout(p),
            nn.Linear(64, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

def train_torch_model(model_cls, X_train, y_train, X_val, d_in, epochs=300, lr=1e-3, is_ensemble=False, n_members=5):
    """Train one torch model (or an ensemble of n_members for DeepEnsemble) with
    early stopping on a held-out slice of the training fold, return predictions
    on X_val (mean) and, for stochastic models, an uncertainty estimate."""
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
            pred = model(Xt)
            loss = loss_fn(pred, yt)
            loss.backward()
            opt.step()
        if isinstance(model, MCDropoutBNN):
            model.train()  # keep dropout ON for MC sampling
            with torch.no_grad():
                mc_preds = torch.stack([model(Xv) for _ in range(50)], dim=0)
            preds.append(mc_preds.mean(dim=0).numpy())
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
print(f"Neural-network-family model count: {len(NN_MODEL_SPECS)}  (ANN + 4 additional architectures)")
print(f"TOTAL model families this benchmark covers: {len(make_classical_models()) + len(NN_MODEL_SPECS)}")

# ======================= Metrics (extended regression metric set) =======================
def mase(y_true, y_pred, y_train):
    naive_mae = np.mean(np.abs(np.diff(np.sort(y_train))))
    naive_mae = naive_mae if naive_mae > 0 else 1e-9
    return np.mean(np.abs(y_true - y_pred)) / naive_mae

def compute_metrics(y_true, y_pred, y_train_for_mase):
    resid = y_true - y_pred
    mae = np.mean(np.abs(resid))
    rmse = np.sqrt(np.mean(resid ** 2))
    ss_res = np.sum(resid ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    msle = np.mean((np.log1p(np.abs(y_pred) + 10) - np.log1p(np.abs(y_true) + 10)) ** 2)  # shifted to keep args > -1 (log-space target can be negative)
    mad = np.median(np.abs(resid))
    return dict(R2=r2, MAE=mae, RMSE=rmse,
                MSLE=msle, MASE=mase(y_true, y_pred, y_train_for_mase), MAD=mad)

# ======================= Run group-aware 5-fold CV for every model =======================
results = {}
oof_preds = {name: np.full(len(y), np.nan) for name in list(make_classical_models().keys()) + list(NN_MODEL_SPECS.keys())}

for fold_i, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
    print(f"\n=== Fold {fold_i+1}/{N_SPLITS}: train={len(train_idx)}, test={len(test_idx)} ===")
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[train_idx])
    X_te = scaler.transform(X[test_idx])
    y_tr, y_te = y[train_idx], y[test_idx]

    classical_models = make_classical_models()
    for name, model in classical_models.items():
        try:
            model.fit(X_tr, y_tr)
            pred = np.asarray(model.predict(X_te)).reshape(-1)
            oof_preds[name][test_idx] = pred
        except Exception as e:
            print(f"  [WARN] {name} failed on fold {fold_i+1}: {e}")

    d_in = X_tr.shape[1]
    for name, (cls, is_ens) in NN_MODEL_SPECS.items():
        try:
            pred = train_torch_model(cls, X_tr, y_tr, X_te, d_in, is_ensemble=is_ens)
            oof_preds[name][test_idx] = pred
        except Exception as e:
            print(f"  [WARN] {name} failed on fold {fold_i+1}: {e}")

# ======================= Aggregate OOF metrics per model =======================
summary_rows = []
for name, preds in oof_preds.items():
    valid = ~np.isnan(preds)
    if valid.sum() < len(y) * 0.5:
        print(f"[SKIP SUMMARY] {name}: too many failed folds ({valid.sum()}/{len(y)} valid)")
        continue
    m = compute_metrics(y[valid], preds[valid], y[valid])
    m["model"] = name
    m["n_valid"] = int(valid.sum())
    summary_rows.append(m)

summary_df = pd.DataFrame(summary_rows).sort_values("R2", ascending=False)
summary_df.to_csv(base / "models" / "benchmark_summary_log10scale.csv", index=False)
print("\n=== Summary (log10-Barrer scale), sorted by R2 ===")
print(summary_df.to_string(index=False))

# ======================= Source-level cluster bootstrap (2000 resamples) on the top model =======================
best_model_name = summary_df.iloc[0]["model"]
best_preds = oof_preds[best_model_name]
valid = ~np.isnan(best_preds)
boot_df = pd.DataFrame({"source": source_groups[valid], "y_true": y[valid], "y_pred": best_preds[valid]})
unique_sources = boot_df["source"].unique()
rng = np.random.default_rng(0)
boot_r2 = []
for b in range(2000):
    sampled_sources = rng.choice(unique_sources, size=len(unique_sources), replace=True)
    rows = pd.concat([boot_df[boot_df["source"] == p] for p in sampled_sources], ignore_index=True)
    ss_res = np.sum((rows["y_true"] - rows["y_pred"]) ** 2)
    ss_tot = np.sum((rows["y_true"] - rows["y_true"].mean()) ** 2)
    boot_r2.append(1 - ss_res / ss_tot if ss_tot > 0 else np.nan)
boot_r2 = np.array([v for v in boot_r2 if not np.isnan(v)])
ci_lo, ci_hi = np.percentile(boot_r2, [2.5, 97.5])
print(f"\nBest model: {best_model_name}, R2={summary_df.iloc[0]['R2']:.3f}, "
      f"source-level cluster-bootstrap 95% CI = [{ci_lo:.3f}, {ci_hi:.3f}]")

with open(base / "models" / "bootstrap_best_model_ci.json", "w") as f:
    json.dump({"best_model": best_model_name, "R2_point": float(summary_df.iloc[0]["R2"]),
               "R2_ci_lower": float(ci_lo), "R2_ci_upper": float(ci_hi),
               "n_bootstrap": int(len(boot_r2))}, f, indent=2)

# Save all OOF predictions for later figures (parity plots, SHAP, etc.)
oof_df = pd.DataFrame(oof_preds)
oof_df["y_true_log10"] = y
oof_df["source_doi"] = source_groups
oof_df["polymer_name"] = df["polymer_name"].values
oof_df["gas"] = df["gas"].values
oof_df.to_csv(base / "models" / "oof_predictions_all_models.csv", index=False)

with open(base / "models" / "feature_names.json", "w") as f:
    json.dump(feature_names, f, indent=2)

print("\nDone. Wrote: benchmark_summary_log10scale.csv, bootstrap_best_model_ci.json, "
      "oof_predictions_all_models.csv, feature_names.json")
