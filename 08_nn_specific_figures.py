"""
NN-specific diagnostic figures, not produced by the earlier scripts:
 1. Training-loss convergence curves for every neural-network-family model
    (2x3 grid, one per architecture, single curve -> black).
 2. ChebyKAN-lite learned edge functions: this architecture's defining
    diagnostic -- the learned nonlinear transform per input feature,
    analogous to the activation functions a real Kolmogorov-Arnold Network
    learns on each edge, instead of a fixed nonlinearity.
 3. Raw (unbinned, per-point) uncertainty-vs-error scatter for both the
    aleatoric (heteroscedastic NN) and epistemic (deep ensemble) UQ models,
    complementing the already-existing binned calibration curve.
All math notation (R^2, tau subscripts, etc.) uses matplotlib mathtext,
never plain "R2"/"tau3" text. No underscores in any displayed label.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).parent))
from features_lib import load_clean, build_features, BASE
from label_lib import R2, LOG10, PRETTY, GAS_SUBSCRIPT, gas_label, clean_label, clean_value

FIG = BASE / "figures"
BLACK = "#1a1a1a"
PALETTE = ["#2d7dd2", "#e84855", "#2ecc71", "#f4a261", "#9b5de5"]
torch.manual_seed(0); np.random.seed(0)

def make_grid(n, panel_size=(4.5, 4)):
    ncols = 2
    n_full_rows = n // 2
    has_odd = n % 2 == 1
    n_rows = n_full_rows + (1 if has_odd else 0)
    fig = plt.figure(figsize=(panel_size[0] * ncols, panel_size[1] * n_rows))
    gs = GridSpec(n_rows, ncols, figure=fig)
    axes = []
    for r in range(n_full_rows):
        for c in range(ncols):
            axes.append(fig.add_subplot(gs[r, c]))
    if has_odd:
        axes.append(fig.add_subplot(gs[n_full_rows, :]))
    return fig, axes

df_strict = load_clean("strict")
X_df, y, groups, _, feature_names, _ = build_features(df_strict)
X = X_df.values.astype(float)
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
train_idx, test_idx = next(gss.split(X, y, groups=groups))
scaler = StandardScaler()
X_tr = scaler.fit_transform(X[train_idx]); X_te = scaler.transform(X[test_idx])
y_tr, y_te = y[train_idx], y[test_idx]
Xt = torch.tensor(X_tr, dtype=torch.float32); yt = torch.tensor(y_tr, dtype=torch.float32)
Xte_t = torch.tensor(X_te, dtype=torch.float32)
p = X_tr.shape[1]

def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2); ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

# ---------------- model classes (identical to 04_train_benchmark.py / 06b) ----------------
class PlainANN(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

class ResidualMLP(nn.Module):
    def __init__(self, d_in, width=64, n_blocks=3):
        super().__init__()
        self.inp = nn.Linear(d_in, width)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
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
    def __init__(self, d_in, pdrop=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Dropout(pdrop),
                                 nn.Linear(64, 64), nn.ReLU(), nn.Dropout(pdrop), nn.Linear(64, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

class HeteroscedasticNN(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.mean_head = nn.Linear(32, 1)
        self.logvar_head = nn.Linear(32, 1)
    def forward(self, x):
        h = self.shared(x)
        return self.mean_head(h).squeeze(-1), self.logvar_head(h).squeeze(-1)

# =================================================================
# 1. TRAINING LOSS CONVERGENCE CURVES (2x3 grid, black)
# =================================================================
EPOCHS = 400
loss_histories = {}
trained_models = {}

for name, cls in [("ANN (plain)", PlainANN), ("Residual MLP", ResidualMLP),
                  ("ChebyKAN (lite)", ChebyKANLite), ("MC-Dropout BNN", MCDropoutBNN)]:
    torch.manual_seed(0)
    model = cls(p)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    history = []
    for ep in range(EPOCHS):
        opt.zero_grad()
        pred = model(Xt)
        loss = nn.functional.mse_loss(pred, yt)
        loss.backward(); opt.step()
        history.append(loss.item())
    loss_histories[name] = history
    trained_models[name] = model

# Deep ensemble: show one representative member's loss curve, labeled accordingly
torch.manual_seed(0)
de_model = PlainANN(p)
opt = torch.optim.Adam(de_model.parameters(), lr=1e-3, weight_decay=1e-4)
de_history = []
for ep in range(EPOCHS):
    opt.zero_grad(); pred = de_model(Xt); loss = nn.functional.mse_loss(pred, yt); loss.backward(); opt.step()
    de_history.append(loss.item())
loss_histories["Deep ensemble (member 1 of 5)"] = de_history

# Heteroscedastic NN: Gaussian NLL loss (different loss scale/shape, plotted on its own axis scale)
torch.manual_seed(0)
hnn = HeteroscedasticNN(p)
opt = torch.optim.Adam(hnn.parameters(), lr=1e-3, weight_decay=1e-4)
hnn_history = []
for ep in range(500):
    opt.zero_grad()
    mu, logvar = hnn(Xt)
    nll = 0.5 * (torch.exp(-logvar) * (yt - mu) ** 2 + logvar)
    loss = nll.mean()
    loss.backward(); opt.step()
    hnn_history.append(loss.item())
loss_histories["Heteroscedastic NN (Gaussian NLL)"] = hnn_history

def _balanced_chunks(lst, max_n=4):
    n = len(lst)
    n_chunks = -(-n // max_n)
    base, rem = divmod(n, n_chunks)
    chunks, i = [], 0
    for c in range(n_chunks):
        size = base + (1 if c < rem else 0)
        chunks.append(lst[i:i + size]); i += size
    return chunks

# Split into groups of at most 4 panels each (never more than 4 subfigures
# per figure, per instruction) -- these are SI figures, no count limit there.
items = list(loss_histories.items())
for part_i, chunk in enumerate(_balanced_chunks(items, max_n=4), start=1):
    fig, axes = make_grid(len(chunk), panel_size=(4.8, 4))
    for ax, (name, hist) in zip(axes, chunk):
        ax.plot(range(1, len(hist) + 1), hist, color=BLACK, linewidth=1.5)
        ax.set_xlabel("Training epoch"); ax.set_ylabel("Training loss")
        ax.set_title(name, fontsize=10)
    fig.suptitle("Neural-network training convergence", y=1.01)
    fig.tight_layout()
    fname = f"nn_training_loss_curves_{part_i}.png"
    fig.savefig(FIG / fname, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote figures/{fname}")

stale = FIG / "nn_training_loss_curves.png"
if stale.exists():
    stale.unlink()
    print("Removed stale figures/nn_training_loss_curves.png (superseded by split parts)")

# =================================================================
# 2. CHEBYKAN LEARNED EDGE FUNCTIONS (2x2, black, model's defining diagnostic)
# =================================================================
kan_model = trained_models["ChebyKAN (lite)"]
top_features = ["gas_kinetic_diameter_A", "R3_angstrom_value", "tau3_ns_value", "FFV_percent_value"]
top_features = [f for f in top_features if f in feature_names]
x_range = torch.linspace(-3, 3, 200)

fig, axes = make_grid(len(top_features), panel_size=(4.8, 4.2))
for ax, feat in zip(axes, top_features):
    idx = feature_names.index(feat)
    with torch.no_grad():
        # Chebyshev basis of this single input dimension, swept over its standardized range
        xb = torch.tanh(x_range)
        basis = [torch.ones_like(xb), xb]
        for _ in range(2, kan_model.degree + 1):
            basis.append(2 * xb * basis[-1] - basis[-2])
        basis = torch.stack(basis, dim=-1)  # (200, degree+1)
        # learned edge function into hidden unit 0 for this input dimension
        edge_fn = basis @ kan_model.coeff1[idx, :, 0]
    ax.plot(x_range.numpy(), edge_fn.numpy(), color=BLACK, linewidth=2)
    ax.set_xlabel(f"{clean_label(feat)} (standardized)")
    ax.set_ylabel("Learned edge function output")
    ax.set_title(clean_label(feat), fontsize=10)
fig.suptitle("ChebyKAN learned edge functions (hidden unit 1)", y=1.02)
fig.tight_layout()
fig.savefig(FIG / "chebykan_edge_functions.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("Wrote figures/chebykan_edge_functions.png")

# =================================================================
# 3. RAW (UNBINNED) UQ SCATTER -- aleatoric and epistemic, 2 panels
# =================================================================
hnn.eval()
with torch.no_grad():
    mu_te, logvar_te = hnn(Xte_t)
aleatoric_std = torch.exp(0.5 * logvar_te).numpy()
mu_te = mu_te.numpy()
abs_err_aleatoric = np.abs(y_te - mu_te)

ensemble_preds = []
for seed in range(5):
    torch.manual_seed(seed)
    m = PlainANN(p)
    opt2 = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(EPOCHS):
        opt2.zero_grad(); pred = m(Xt); loss = nn.functional.mse_loss(pred, yt); loss.backward(); opt2.step()
    m.eval()
    with torch.no_grad():
        ensemble_preds.append(m(Xte_t).numpy())
ensemble_preds = np.array(ensemble_preds)
epistemic_mean = ensemble_preds.mean(axis=0)
epistemic_std = ensemble_preds.std(axis=0)
abs_err_epistemic = np.abs(y_te - epistemic_mean)

uq_raw_df = pd.DataFrame({
    "aleatoric_std": aleatoric_std, "aleatoric_abs_error": abs_err_aleatoric,
    "epistemic_std": epistemic_std, "epistemic_abs_error": abs_err_epistemic,
})
uq_raw_df.to_csv(BASE / "models" / "uq_raw_pointwise.csv", index=False)

fig, axes = make_grid(2, panel_size=(5.5, 5))
corr_a = np.corrcoef(aleatoric_std, abs_err_aleatoric)[0, 1]
corr_e = np.corrcoef(epistemic_std, abs_err_epistemic)[0, 1]
axes[0].scatter(aleatoric_std, abs_err_aleatoric, s=18, color=PALETTE[0], alpha=0.7, edgecolor="k", linewidth=0.2)
axes[0].set_xlabel("Predicted aleatoric standard deviation"); axes[0].set_ylabel("Observed absolute error")
axes[0].set_title(f"Aleatoric uncertainty (correlation = {corr_a:.2f})", fontsize=10)
axes[1].scatter(epistemic_std, abs_err_epistemic, s=18, color=PALETTE[1], alpha=0.7, edgecolor="k", linewidth=0.2)
axes[1].set_xlabel("Predicted epistemic standard deviation"); axes[1].set_ylabel("Observed absolute error")
axes[1].set_title(f"Epistemic uncertainty (correlation = {corr_e:.2f})", fontsize=10)
savefig_name = "uq_raw_pointwise_scatter.png"
fig.tight_layout(); fig.savefig(FIG / savefig_name, dpi=200); plt.close(fig)
print(f"Wrote figures/{savefig_name}")

print("\nAll NN-specific figures complete.")
print(f"Holdout R2 check -- plain ANN: {r2(y_te, trained_models['ANN (plain)'](Xte_t).detach().numpy()):.3f}")
