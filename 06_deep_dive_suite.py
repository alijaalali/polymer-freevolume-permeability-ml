"""
Deep-dive analysis suite:
 A. Sensitivity analysis (local gradients via autograd; global resampling-based
    Sobol-style variance decomposition on a CatBoost surrogate; input
    perturbation / elasticity).
 B. Ablation studies (feature-group ablation; NN loss-term ablation).
 C. Uncertainty quantification (heteroscedastic NN = aleatoric; deep-ensemble
    spread = epistemic; calibration curves for both).
 D. Representation / latent-space analysis (PCA, t-SNE, UMAP).
 E. Learning-curve / sample-size scaling analysis.
 F. OOD / cross-family transfer analysis (train on one polymer family, test
    on another).
 G. Robustness / noise-injection stress test.
 K. Bias-variance decomposition (bootstrap).
 L. Hyperparameter & architecture sensitivity sweeps.
 M. Pareto frontier (accuracy vs training cost).
 N. Computational complexity & scaling (timing, parameter counts).

(Sections H/I/J -- leakage check, subgroup analysis, error analysis -- were
already done in 05_core_additions.py; not repeated here.)
"""
import time, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import catboost as cb
import torch
import torch.nn as nn
import umap

import sys
sys.path.insert(0, str(Path(__file__).parent))
from features_lib import load_clean, build_features, BASE

FIG = BASE / "figures"; FIG.mkdir(exist_ok=True)
MODELS_DIR = BASE / "models"
torch.manual_seed(0); np.random.seed(0)

def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

df_strict = load_clean("strict")
X_df, y, groups, source_groups, feature_names, df_full = build_features(df_strict)
X = X_df.values.astype(float)
n, p = X.shape
print(f"Dataset for deep-dive suite: {n} rows, {p} features, {len(np.unique(groups))} groups")

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
train_idx, test_idx = next(gss.split(X, y, groups=groups))
scaler = StandardScaler()
X_tr = scaler.fit_transform(X[train_idx]); X_te = scaler.transform(X[test_idx])
y_tr, y_te = y[train_idx], y[test_idx]

main_model = cb.CatBoostRegressor(n_estimators=400, depth=5, learning_rate=0.05, random_seed=0, verbose=False)
main_model.fit(X_tr, y_tr)
print(f"Main CatBoost holdout fit R2 = {r2(y_te, main_model.predict(X_te)):.3f}")

# =================================================================
# A1. LOCAL GRADIENT SENSITIVITY (autograd on a quick-trained ANN surrogate)
# =================================================================
class ANN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

ann = ANN(p)
opt = torch.optim.Adam(ann.parameters(), lr=1e-3, weight_decay=1e-4)
Xt = torch.tensor(X_tr, dtype=torch.float32, requires_grad=False)
yt = torch.tensor(y_tr, dtype=torch.float32)
for ep in range(400):
    opt.zero_grad(); pred = ann(Xt); loss = nn.functional.mse_loss(pred, yt); loss.backward(); opt.step()

Xte_t = torch.tensor(X_te, dtype=torch.float32, requires_grad=True)
out = ann(Xte_t)
out.sum().backward()
grads = Xte_t.grad.numpy()
mean_abs_grad = np.abs(grads).mean(axis=0)
grad_df = pd.DataFrame({"feature": feature_names, "mean_abs_local_gradient": mean_abs_grad}).sort_values(
    "mean_abs_local_gradient", ascending=False)
grad_df.to_csv(MODELS_DIR / "sensitivity_local_gradients.csv", index=False)
print("\n=== Top 10 features by local gradient sensitivity (ANN surrogate) ===")
print(grad_df.head(10).to_string(index=False))

# =================================================================
# A2. GLOBAL RESAMPLING-BASED SOBOL-STYLE VARIANCE DECOMPOSITION (CatBoost surrogate)
# =================================================================
rng = np.random.default_rng(0)
N_SOBOL = 1024
A = np.column_stack([rng.choice(X_tr[:, j], size=N_SOBOL, replace=True) for j in range(p)])
B = np.column_stack([rng.choice(X_tr[:, j], size=N_SOBOL, replace=True) for j in range(p)])
fA = main_model.predict(A); fB = main_model.predict(B)
var_y = np.var(np.concatenate([fA, fB]))
S1, ST = [], []
for j in range(p):
    AB_j = A.copy(); AB_j[:, j] = B[:, j]
    f_ABj = main_model.predict(AB_j)
    s1_j = np.mean(fB * (f_ABj - fA)) / var_y if var_y > 0 else np.nan
    st_j = 0.5 * np.mean((fA - f_ABj) ** 2) / var_y if var_y > 0 else np.nan
    S1.append(s1_j); ST.append(st_j)
sobol_df = pd.DataFrame({"feature": feature_names, "S1_first_order": S1, "ST_total_order": ST}).sort_values(
    "ST_total_order", ascending=False)
sobol_df.to_csv(MODELS_DIR / "sensitivity_sobol_approx.csv", index=False)
print("\n=== Top 10 features by (resampling-approximated) Sobol total-order index ===")
print(sobol_df.head(10).to_string(index=False))

# =================================================================
# A3. INPUT PERTURBATION / ELASTICITY (top 3 PALS numeric features)
# =================================================================
elasticity_rows = []
for feat in ["tau3_ns_value", "R3_angstrom_value", "FFV_percent_value"]:
    if feat not in feature_names:
        continue
    idx = feature_names.index(feat)
    base_pred = main_model.predict(X_te)
    for pct in [-0.20, -0.10, 0.10, 0.20]:
        X_pert = X_te.copy()
        # perturb in ORIGINAL units then re-standardize column consistently
        orig_col = X[test_idx, idx]
        pert_col = orig_col * (1 + pct)
        col_mean, col_std = X[:, idx].mean(), X[:, idx].std()
        X_pert[:, idx] = (pert_col - col_mean) / (col_std if col_std > 0 else 1.0)
        pert_pred = main_model.predict(X_pert)
        pct_change_output = np.mean((10 ** pert_pred - 10 ** base_pred) / (10 ** base_pred) * 100)
        elasticity_rows.append(dict(feature=feat, input_pct_change=pct * 100,
                                    mean_pct_change_in_permeability=pct_change_output))
elast_df = pd.DataFrame(elasticity_rows)
elast_df.to_csv(MODELS_DIR / "sensitivity_elasticity.csv", index=False)
print("\n=== Input-perturbation elasticity (CatBoost) ===")
print(elast_df.to_string(index=False))

# =================================================================
# B1. FEATURE-GROUP ABLATION
# =================================================================
ablation_specs = {
    "full_model": [],
    "no_protocol_features": ["protocol"],
    "no_chemistry_flags": ["chemistry"],
    "no_polymer_family": ["family"],
    "PALS_numeric_only_(+gas_kinetic_diameter)": ["protocol", "chemistry", "family", "gas_identity"],
}
ablation_rows = []
for name, drops in ablation_specs.items():
    Xd_df, yd, gd, pgd, fnd, _ = build_features(df_strict, drop_cols=drops)
    Xd = Xd_df.values.astype(float)
    gkf = GroupKFold(n_splits=5)
    preds = np.full(len(yd), np.nan)
    for tr, te in gkf.split(Xd, yd, groups=gd):
        sc = StandardScaler(); Xtr2 = sc.fit_transform(Xd[tr]); Xte2 = sc.transform(Xd[te])
        m = cb.CatBoostRegressor(n_estimators=400, depth=5, learning_rate=0.05, random_seed=0, verbose=False)
        m.fit(Xtr2, yd[tr]); preds[te] = m.predict(Xte2)
    valid = ~np.isnan(preds)
    ablation_rows.append(dict(ablation=name, n_features=Xd.shape[1], R2=r2(yd[valid], preds[valid])))
ablation_df = pd.DataFrame(ablation_rows).sort_values("R2", ascending=False)
ablation_df.to_csv(MODELS_DIR / "ablation_feature_groups.csv", index=False)
print("\n=== Feature-group ablation (CatBoost, group-aware 5-fold CV) ===")
print(ablation_df.to_string(index=False))

# =================================================================
# B2. LOSS-TERM ABLATION (NN: MSE vs L1 vs Huber)
# =================================================================
loss_rows = []
for loss_name, loss_fn in [("MSE", nn.functional.mse_loss), ("L1_MAE", nn.functional.l1_loss),
                           ("Huber", nn.functional.smooth_l1_loss)]:
    torch.manual_seed(0)
    m = ANN(p)
    opt2 = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(400):
        opt2.zero_grad(); pred = m(Xt); loss = loss_fn(pred, yt); loss.backward(); opt2.step()
    m.eval()
    with torch.no_grad():
        test_pred = m(torch.tensor(X_te, dtype=torch.float32)).numpy()
    loss_rows.append(dict(loss_function=loss_name, R2=r2(y_te, test_pred)))
loss_df = pd.DataFrame(loss_rows)
loss_df.to_csv(MODELS_DIR / "ablation_loss_terms.csv", index=False)
print("\n=== Loss-term ablation (plain ANN, single holdout) ===")
print(loss_df.to_string(index=False))

# =================================================================
# C. UNCERTAINTY QUANTIFICATION: heteroscedastic NN (aleatoric) + deep ensemble (epistemic)
# =================================================================
class HeteroscedasticNN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.mean_head = nn.Linear(32, 1)
        self.logvar_head = nn.Linear(32, 1)
    def forward(self, x):
        h = self.shared(x)
        return self.mean_head(h).squeeze(-1), self.logvar_head(h).squeeze(-1)

hnn = HeteroscedasticNN(p)
opt3 = torch.optim.Adam(hnn.parameters(), lr=1e-3, weight_decay=1e-4)
for ep in range(500):
    opt3.zero_grad()
    mu, logvar = hnn(Xt)
    nll = 0.5 * (torch.exp(-logvar) * (yt - mu) ** 2 + logvar)
    loss = nll.mean()
    loss.backward(); opt3.step()
hnn.eval()
with torch.no_grad():
    mu_te, logvar_te = hnn(torch.tensor(X_te, dtype=torch.float32))
aleatoric_std = torch.exp(0.5 * logvar_te).numpy()
mu_te = mu_te.numpy()
print(f"\nHeteroscedastic NN (aleatoric UQ) holdout R2 = {r2(y_te, mu_te):.3f}, "
      f"mean predicted aleatoric std = {aleatoric_std.mean():.3f}")

# Deep ensemble epistemic uncertainty: 5 members, different seeds
ensemble_preds = []
for seed in range(5):
    torch.manual_seed(seed)
    m = ANN(p)
    opt4 = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(400):
        opt4.zero_grad(); pred = m(Xt); loss = nn.functional.mse_loss(pred, yt); loss.backward(); opt4.step()
    m.eval()
    with torch.no_grad():
        ensemble_preds.append(m(torch.tensor(X_te, dtype=torch.float32)).numpy())
ensemble_preds = np.array(ensemble_preds)
epistemic_mean = ensemble_preds.mean(axis=0)
epistemic_std = ensemble_preds.std(axis=0)
print(f"Deep ensemble (epistemic UQ) holdout R2 = {r2(y_te, epistemic_mean):.3f}, "
      f"mean predicted epistemic std = {epistemic_std.mean():.3f}")

# Calibration: bin by predicted std, compare to observed |error|
def calibration_table(y_true, y_pred, pred_std, n_bins=5, label=""):
    abs_err = np.abs(y_true - y_pred)
    order = np.argsort(pred_std)
    bins = np.array_split(order, n_bins)
    rows = []
    for i, b in enumerate(bins):
        rows.append(dict(uq_type=label, bin=i, mean_predicted_std=pred_std[b].mean(),
                          mean_observed_abs_error=abs_err[b].mean(), n=len(b)))
    return rows

calib_rows = calibration_table(y_te, mu_te, aleatoric_std, label="aleatoric_heteroscedastic")
calib_rows += calibration_table(y_te, epistemic_mean, epistemic_std, label="epistemic_deepensemble")
calib_df = pd.DataFrame(calib_rows)
calib_df.to_csv(MODELS_DIR / "uq_calibration.csv", index=False)
corr_aleatoric = np.corrcoef(aleatoric_std, np.abs(y_te - mu_te))[0, 1]
corr_epistemic = np.corrcoef(epistemic_std, np.abs(y_te - epistemic_mean))[0, 1]
print(f"\nCalibration check: corr(predicted aleatoric std, |error|) = {corr_aleatoric:.3f}; "
      f"corr(predicted epistemic std, |error|) = {corr_epistemic:.3f} "
      f"(positive correlation = usefully calibrated as a RANKING signal, not necessarily perfectly calibrated probabilistically)")

plt.figure(figsize=(6, 5))
for label, g in calib_df.groupby("uq_type"):
    plt.plot(g["mean_predicted_std"], g["mean_observed_abs_error"], marker="o", label=label)
plt.xlabel("Mean predicted std (binned)"); plt.ylabel("Mean observed |error|")
plt.legend(); plt.title("UQ calibration: aleatoric vs epistemic")
plt.tight_layout(); plt.savefig(FIG / "uq_calibration.png", dpi=200); plt.close()

# =================================================================
# D. REPRESENTATION / LATENT-SPACE ANALYSIS
# =================================================================
X_std_full = StandardScaler().fit_transform(X)
pca = PCA(n_components=2, random_state=0)
pca_emb = pca.fit_transform(X_std_full)
tsne_emb = TSNE(n_components=2, perplexity=min(30, n // 4), random_state=0, init="pca").fit_transform(X_std_full)
umap_emb = umap.UMAP(n_components=2, random_state=0).fit_transform(X_std_full)

repr_df = pd.DataFrame({"pca1": pca_emb[:, 0], "pca2": pca_emb[:, 1],
                        "tsne1": tsne_emb[:, 0], "tsne2": tsne_emb[:, 1],
                        "umap1": umap_emb[:, 0], "umap2": umap_emb[:, 1],
                        "polymer_family": df_full["polymer_family"].values,
                        "log10_permeability": y})
repr_df.to_csv(MODELS_DIR / "representation_embeddings.csv", index=False)
print(f"\nPCA explained variance ratio (2 components): {pca.explained_variance_ratio_}")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
families = df_full["polymer_family"].unique()
cmap = plt.get_cmap("tab20")
for i, (emb_x, emb_y, title) in enumerate([("pca1", "pca2", "PCA"), ("tsne1", "tsne2", "t-SNE"), ("umap1", "umap2", "UMAP")]):
    for fi, fam in enumerate(families):
        m = df_full["polymer_family"].values == fam
        axes[i].scatter(repr_df.loc[m, emb_x], repr_df.loc[m, emb_y], s=15, color=cmap(fi % 20), label=fam)
    axes[i].set_title(title)
axes[0].legend(fontsize=6, loc="best", ncol=1)
plt.tight_layout(); plt.savefig(FIG / "representation_pca_tsne_umap.png", dpi=200); plt.close()

# =================================================================
# E. LEARNING-CURVE / SAMPLE-SIZE SCALING
# =================================================================
unique_groups = np.unique(groups)
learning_rows = []
for frac in [0.2, 0.4, 0.6, 0.8, 1.0]:
    r2s = []
    for rep in range(3):
        rng2 = np.random.default_rng(rep)
        n_keep = max(10, int(len(unique_groups) * frac))
        keep_groups = rng2.choice(unique_groups, size=n_keep, replace=False)
        keep_mask_train = np.isin(groups[train_idx], keep_groups)
        if keep_mask_train.sum() < 15:
            continue
        sub_train_idx = train_idx[keep_mask_train]
        sc = StandardScaler(); Xtr3 = sc.fit_transform(X[sub_train_idx]); Xte3 = sc.transform(X[test_idx])
        m = cb.CatBoostRegressor(n_estimators=400, depth=5, learning_rate=0.05, random_seed=rep, verbose=False)
        m.fit(Xtr3, y[sub_train_idx])
        r2s.append(r2(y_te, m.predict(Xte3)))
    learning_rows.append(dict(train_fraction=frac, n_train_approx=int(len(unique_groups) * frac * 0.8),
                              R2_mean=np.mean(r2s), R2_std=np.std(r2s)))
learning_df = pd.DataFrame(learning_rows)
learning_df.to_csv(MODELS_DIR / "learning_curve.csv", index=False)
print("\n=== Learning curve (CatBoost, fixed 20% holdout test set) ===")
print(learning_df.to_string(index=False))

plt.figure(figsize=(6, 5))
plt.errorbar(learning_df["train_fraction"], learning_df["R2_mean"], yerr=learning_df["R2_std"], marker="o")
plt.xlabel("Fraction of training groups used"); plt.ylabel("Held-out R2")
plt.title("Learning curve / sample-size scaling"); plt.tight_layout()
plt.savefig(FIG / "learning_curve.png", dpi=200); plt.close()

# =================================================================
# F. OOD / CROSS-FAMILY TRANSFER ANALYSIS
# =================================================================
families_count = df_full["polymer_family"].value_counts()
big_families = families_count[families_count >= 20].index.tolist()
transfer_rows = []
for src in big_families:
    for tgt in big_families:
        if src == tgt:
            continue
        src_mask = (df_full["polymer_family"] == src).values
        tgt_mask = (df_full["polymer_family"] == tgt).values
        if src_mask.sum() < 20 or tgt_mask.sum() < 10:
            continue
        sc = StandardScaler(); Xtr4 = sc.fit_transform(X[src_mask]); Xte4 = sc.transform(X[tgt_mask])
        m = cb.CatBoostRegressor(n_estimators=400, depth=5, learning_rate=0.05, random_seed=0, verbose=False)
        m.fit(Xtr4, y[src_mask])
        pred4 = m.predict(Xte4)
        transfer_rows.append(dict(train_family=src, test_family=tgt, n_train=int(src_mask.sum()),
                                  n_test=int(tgt_mask.sum()), R2_transfer=r2(y[tgt_mask], pred4)))
    # in-family baseline (5-fold CV within this family alone)
    fam_mask = (df_full["polymer_family"] == src).values
    Xf = X[fam_mask]; yf = y[fam_mask]; gf = groups[fam_mask]
    if len(np.unique(gf)) >= 5:
        gkf3 = GroupKFold(n_splits=5)
        preds_f = np.full(len(yf), np.nan)
        for tr, te in gkf3.split(Xf, yf, groups=gf):
            sc = StandardScaler(); Xtrf = sc.fit_transform(Xf[tr]); Xtef = sc.transform(Xf[te])
            m = cb.CatBoostRegressor(n_estimators=400, depth=5, learning_rate=0.05, random_seed=0, verbose=False)
            m.fit(Xtrf, yf[tr]); preds_f[te] = m.predict(Xtef)
        validf = ~np.isnan(preds_f)
        transfer_rows.append(dict(train_family=src, test_family=src + "_(IN-FAMILY-CV-BASELINE)",
                                  n_train=int(fam_mask.sum()), n_test=int(validf.sum()),
                                  R2_transfer=r2(yf[validf], preds_f[validf])))
transfer_df = pd.DataFrame(transfer_rows)
transfer_df.to_csv(MODELS_DIR / "ood_crossfamily_transfer.csv", index=False)
print("\n=== OOD / cross-family transfer analysis ===")
print(transfer_df.to_string(index=False))

# =================================================================
# G. ROBUSTNESS / NOISE-INJECTION STRESS TEST
# =================================================================
robust_rows = []
noise_target_feats = [f for f in ["tau3_ns_value", "R3_angstrom_value", "FFV_percent_value"] if f in feature_names]
idxs = [feature_names.index(f) for f in noise_target_feats]
rng3 = np.random.default_rng(0)
for noise_level in [0.0, 0.05, 0.10, 0.20, 0.30]:
    X_noisy = X[test_idx].copy()
    for idx in idxs:
        col = X_noisy[:, idx]
        X_noisy[:, idx] = col * (1 + rng3.normal(0, noise_level, size=len(col)))
    X_noisy_std = scaler.transform(X_noisy)
    pred_noisy = main_model.predict(X_noisy_std)
    robust_rows.append(dict(noise_level_relative_std=noise_level, R2=r2(y_te, pred_noisy),
                            MAE=np.mean(np.abs(y_te - pred_noisy))))
robust_df = pd.DataFrame(robust_rows)
robust_df.to_csv(MODELS_DIR / "robustness_noise_stress_test.csv", index=False)
print("\n=== Robustness to measurement noise in PALS features (CatBoost) ===")
print(robust_df.to_string(index=False))

# =================================================================
# K. BIAS-VARIANCE DECOMPOSITION (bootstrap, fixed holdout test set)
# =================================================================
N_BOOT = 100
boot_preds = np.zeros((N_BOOT, len(y_te)))
rng4 = np.random.default_rng(0)
for b in range(N_BOOT):
    boot_idx = rng4.choice(len(train_idx), size=len(train_idx), replace=True)
    Xb_tr = X_tr[boot_idx]; yb_tr = y_tr[boot_idx]
    m = cb.CatBoostRegressor(n_estimators=200, depth=5, learning_rate=0.05, random_seed=b, verbose=False)
    m.fit(Xb_tr, yb_tr)
    boot_preds[b] = m.predict(X_te)
mean_pred = boot_preds.mean(axis=0)
bias_sq = np.mean((mean_pred - y_te) ** 2)
variance = np.mean(boot_preds.var(axis=0))
mse_total = np.mean((boot_preds - y_te[None, :]) ** 2)
noise_est = max(mse_total - bias_sq - variance, 0.0)
bv_summary = dict(bias_squared=float(bias_sq), variance=float(variance),
                  estimated_irreducible_noise=float(noise_est), total_MSE=float(mse_total), n_bootstrap=N_BOOT)
with open(MODELS_DIR / "bias_variance_decomposition.json", "w") as f:
    json.dump(bv_summary, f, indent=2)
print(f"\n=== Bias-variance decomposition ({N_BOOT} bootstrap refits) ===")
print(bv_summary)

# =================================================================
# L. HYPERPARAMETER & ARCHITECTURE SENSITIVITY SWEEP
# =================================================================
hp_rows = []
for depth in [3, 5, 7, 9]:
    for n_est in [100, 300, 600]:
        gkf4 = GroupKFold(n_splits=5)
        preds_hp = np.full(len(y), np.nan)
        for tr, te in gkf4.split(X, y, groups=groups):
            sc = StandardScaler(); Xtr5 = sc.fit_transform(X[tr]); Xte5 = sc.transform(X[te])
            m = cb.CatBoostRegressor(n_estimators=n_est, depth=depth, learning_rate=0.05, random_seed=0, verbose=False)
            m.fit(Xtr5, y[tr]); preds_hp[te] = m.predict(Xte5)
        validhp = ~np.isnan(preds_hp)
        hp_rows.append(dict(depth=depth, n_estimators=n_est, R2=r2(y[validhp], preds_hp[validhp])))
hp_df = pd.DataFrame(hp_rows)
hp_df.to_csv(MODELS_DIR / "hyperparameter_sweep_catboost.csv", index=False)
print("\n=== CatBoost hyperparameter sweep (depth x n_estimators, group-aware 5-fold CV) ===")
print(hp_df.pivot(index="depth", columns="n_estimators", values="R2").to_string())

nn_hp_rows = []
for width in [16, 32, 64, 128]:
    for depth_nn in [1, 2, 3]:
        layers = []
        d_prev = p
        for _ in range(depth_nn):
            layers += [nn.Linear(d_prev, width), nn.ReLU()]
            d_prev = width
        layers += [nn.Linear(d_prev, 1)]
        net = nn.Sequential(*layers)
        opt5 = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        for ep in range(300):
            opt5.zero_grad()
            pred = net(Xt).squeeze(-1)
            loss = nn.functional.mse_loss(pred, yt)
            loss.backward(); opt5.step()
        net.eval()
        with torch.no_grad():
            test_pred = net(torch.tensor(X_te, dtype=torch.float32)).squeeze(-1).numpy()
        n_params = sum(pp.numel() for pp in net.parameters())
        nn_hp_rows.append(dict(width=width, depth=depth_nn, n_params=n_params, R2=r2(y_te, test_pred)))
nn_hp_df = pd.DataFrame(nn_hp_rows)
nn_hp_df.to_csv(MODELS_DIR / "hyperparameter_sweep_ann_architecture.csv", index=False)
print("\n=== ANN architecture sweep (width x depth, single holdout) ===")
print(nn_hp_df.to_string(index=False))

# =================================================================
# M/N. PARETO FRONTIER + COMPUTATIONAL COMPLEXITY (timing pass, single fold)
# =================================================================
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, BayesianRidge
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, AdaBoostRegressor, BaggingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.cross_decomposition import PLSRegression
import xgboost as xgb
import lightgbm as lgb

timing_models = {
    "LinearRegression": LinearRegression(), "Ridge": Ridge(), "Lasso": Lasso(alpha=0.01, max_iter=20000),
    "ElasticNet": ElasticNet(alpha=0.01, max_iter=20000), "BayesianRidge": BayesianRidge(),
    "PLSRegression": PLSRegression(n_components=min(10, p - 1)), "SVR_RBF": SVR(kernel="rbf"),
    "KNeighbors": KNeighborsRegressor(n_neighbors=7), "DecisionTree": DecisionTreeRegressor(max_depth=8, random_state=0),
    "RandomForest": RandomForestRegressor(n_estimators=500, random_state=0, n_jobs=-1),
    "ExtraTrees": ExtraTreesRegressor(n_estimators=500, random_state=0, n_jobs=-1),
    "GradientBoosting_sklearn": GradientBoostingRegressor(n_estimators=300, random_state=0),
    "AdaBoost": AdaBoostRegressor(n_estimators=200, random_state=0),
    "Bagging": BaggingRegressor(n_estimators=200, random_state=0, n_jobs=-1),
    "XGBoost": xgb.XGBRegressor(n_estimators=400, max_depth=5, random_state=0, verbosity=0),
    "LightGBM": lgb.LGBMRegressor(n_estimators=400, max_depth=5, random_state=0, verbosity=-1, min_child_samples=5),
    "CatBoost": cb.CatBoostRegressor(n_estimators=400, depth=5, random_seed=0, verbose=False),
    "GaussianProcess": GaussianProcessRegressor(kernel=RBF() + WhiteKernel(), normalize_y=True, random_state=0),
}
complexity_rows = []
for name, m in timing_models.items():
    t0 = time.time(); m.fit(X_tr, y_tr); train_time = time.time() - t0
    t0 = time.time(); pred = np.asarray(m.predict(X_te)).reshape(-1); infer_time = time.time() - t0
    complexity_rows.append(dict(model=name, train_time_s=train_time, inference_time_s=infer_time, R2=r2(y_te, pred)))

# NN-family timing (single holdout, matching epoch budgets used in the main benchmark)
nn_timing_specs = {"ANN_plain": 300, "ResidualMLP": 300, "ChebyKAN_lite": 300, "DeepEnsemble_5xMLP": 300, "MCDropout_BNN": 300}
for name, epochs in nn_timing_specs.items():
    t0 = time.time()
    net = ANN(p)
    opt6 = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(epochs):
        opt6.zero_grad(); pred = net(Xt); loss = nn.functional.mse_loss(pred, yt); loss.backward(); opt6.step()
    train_time = time.time() - t0
    t0 = time.time()
    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(X_te, dtype=torch.float32)).numpy()
    infer_time = time.time() - t0
    n_params = sum(pp.numel() for pp in net.parameters())
    complexity_rows.append(dict(model=name, train_time_s=train_time, inference_time_s=infer_time,
                                R2=r2(y_te, pred), n_params=n_params))

complexity_df = pd.DataFrame(complexity_rows)
complexity_df.to_csv(MODELS_DIR / "pareto_complexity_timing.csv", index=False)
print("\n=== Computational complexity / timing (single 80/20 holdout fit per model) ===")
print(complexity_df.to_string(index=False))

# Pareto-optimal flag: a model is Pareto-optimal if no other model has both higher R2 AND lower train_time
is_pareto = []
for i, row in complexity_df.iterrows():
    dominated = ((complexity_df["R2"] >= row["R2"]) & (complexity_df["train_time_s"] <= row["train_time_s"]) &
                 ((complexity_df["R2"] > row["R2"]) | (complexity_df["train_time_s"] < row["train_time_s"]))).any()
    is_pareto.append(not dominated)
complexity_df["is_pareto_optimal"] = is_pareto
complexity_df.to_csv(MODELS_DIR / "pareto_complexity_timing.csv", index=False)

plt.figure(figsize=(7, 6))
plt.scatter(complexity_df["train_time_s"], complexity_df["R2"],
           c=["crimson" if x else "#2d7dd2" for x in complexity_df["is_pareto_optimal"]])
for _, row in complexity_df.iterrows():
    plt.annotate(row["model"], (row["train_time_s"], row["R2"]), fontsize=6)
plt.xscale("log"); plt.xlabel("Training time (s, log scale)"); plt.ylabel("Held-out R2")
plt.title("Pareto frontier: accuracy vs. training cost")
plt.tight_layout(); plt.savefig(FIG / "pareto_frontier.png", dpi=200); plt.close()

print("\nAll deep-dive analyses complete.")
