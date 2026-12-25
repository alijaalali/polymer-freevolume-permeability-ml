"""
Physics/empirical-heuristic baseline: a literature-fixed
free-volume gas-transport model, evaluated under the same polymer-level
grouped 5-fold cross-validation as the main benchmark, with only its
coefficients calibrated by ordinary least squares -- the functional FORM
is fixed from two well-established results, not fit to this dataset:

  (1) Cohen & Turnbull free-volume theory (J. Chem. Phys. 1959, 31,
      1164): diffusion/permeability is log-linear in the reciprocal of
      fractional free volume, log(P) ~ -B/FFV.
  (2) Freeman's combined free-volume/penetrant-size model (Macromolecules
      1999, 32, 375): permeability through a glassy polymer also depends
      on penetrant size, log(P) ~ -C*d_gas^2/FFV, since a larger
      penetrant needs a larger free-volume element to hop through.

Only two coefficients (the free-volume term's amplitude and the
intercept) are calibrated per fold; the two physics terms themselves
(1/FFV and d_gas^2/FFV) are the literature-fixed functional form.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LinearRegression

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from features_lib import load_clean, build_features
from label_lib import R2, LOG10

BASE = Path(__file__).resolve().parent
MODELS_DIR = BASE / "models"
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
N_SPLITS = 5

df_strict = load_clean("strict")
X_df, y, groups, paper_groups, feature_names, df_full = build_features(df_strict)

ffv_fraction = pd.to_numeric(df_full["FFV_percent_value"], errors="coerce").to_numpy(float) / 100.0
d_gas = pd.to_numeric(df_full["gas_kinetic_diameter_A"], errors="coerce").to_numpy(float)

valid = ~np.isnan(ffv_fraction) & ~np.isnan(d_gas) & (ffv_fraction > 0)
print(f"Usable rows for physics baseline: {valid.sum()} / {len(df_full)} "
      f"({len(df_full) - valid.sum()} missing FFV or gas diameter)")

X_phys = np.column_stack([1.0 / ffv_fraction[valid], (d_gas[valid] ** 2) / ffv_fraction[valid]])
y_v = y[valid]
groups_v = groups[valid]

gkf = GroupKFold(n_splits=N_SPLITS)
oof_pred = np.full(len(y_v), np.nan)
for train_idx, test_idx in gkf.split(X_phys, y_v, groups=groups_v):
    reg = LinearRegression().fit(X_phys[train_idx], y_v[train_idx])
    oof_pred[test_idx] = reg.predict(X_phys[test_idx])

resid = y_v - oof_pred
ss_res = np.sum(resid ** 2)
ss_tot = np.sum((y_v - y_v.mean()) ** 2)
r2 = 1 - ss_res / ss_tot
mae = np.mean(np.abs(resid))
rmse = np.sqrt(np.mean(resid ** 2))

print(f"Physics baseline (Cohen-Turnbull + Freeman penetrant-size term), "
      f"polymer-level grouped 5-fold CV, n={valid.sum()}:")
print(f"  R2={r2:.3f}, MAE={mae:.3f}, RMSE={rmse:.3f} (log10-Barrer scale)")

reg_full = LinearRegression().fit(X_phys, y_v)
print(f"  Full-data fit coefficients: 1/FFV = {reg_full.coef_[0]:.4f}, "
      f"d_gas^2/FFV = {reg_full.coef_[1]:.5f}, intercept = {reg_full.intercept_:.4f}")

pd.DataFrame([{
    "model": "Physics baseline (Cohen-Turnbull + Freeman)",
    "R2": r2, "MAE": mae, "RMSE": rmse, "n": int(valid.sum()),
}]).to_csv(MODELS_DIR / "physics_baseline_results.csv", index=False)
print("saved models/physics_baseline_results.csv")

fig, ax = plt.subplots(figsize=(6.0, 5.5))
ax.scatter(y_v, oof_pred, s=24, alpha=0.55, color="#2d7dd2", edgecolor="#1a1a1a", linewidth=0.3)
lims = [min(y_v.min(), oof_pred.min()) - 0.3, max(y_v.max(), oof_pred.max()) + 0.3]
ax.plot(lims, lims, "k--", lw=1)
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_xlabel(f"Measured {LOG10} permeability (Barrer)")
ax.set_ylabel(f"Physics-baseline predicted {LOG10} permeability (Barrer)")
ax.set_title(f"Physics-inspired parametric free-volume baseline\n({R2}={r2:.2f}, out-of-fold, polymer-level grouped CV, $n$={int(valid.sum())})")
fig.tight_layout()
fig.savefig(FIG_DIR / "physics_baseline_parity.png", dpi=200, bbox_inches="tight")
print("saved figures/physics_baseline_parity.png")
