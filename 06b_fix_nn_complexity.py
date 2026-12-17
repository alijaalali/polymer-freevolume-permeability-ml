"""
Fix: the NN-family rows of pareto_complexity_timing.csv (written by
06_deep_dive_suite.py) were all accidentally timed using a single generic
ANN class instead of each model's real architecture (ResidualMLP,
ChebyKAN-lite, DeepEnsemble, MC-Dropout BNN). This script retimes those 5
rows correctly with the real architectures (same class definitions as
04_train_benchmark.py) and overwrites only those rows in the CSV, then
regenerates the Pareto-frontier plot.
"""
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import torch
import torch.nn as nn

import sys
sys.path.insert(0, str(Path(__file__).parent))
from features_lib import load_clean, build_features, BASE
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

torch.manual_seed(0); np.random.seed(0)
MODELS_DIR = BASE / "models"; FIG = BASE / "figures"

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

def time_and_eval(name, model_cls, is_ensemble=False, n_members=5, epochs=300, is_mc=False):
    t0 = time.time()
    preds = []
    n_params_total = 0
    n_models = n_members if is_ensemble else 1
    for m in range(n_models):
        torch.manual_seed(m)
        model = model_cls(p)
        n_params_total += sum(pp.numel() for pp in model.parameters())
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        model.train()
        for ep in range(epochs):
            opt.zero_grad(); pred = model(Xt); loss = nn.functional.mse_loss(pred, yt); loss.backward(); opt.step()
        if is_mc:
            model.train()
            with torch.no_grad():
                mc_preds = torch.stack([model(Xte_t) for _ in range(50)], dim=0)
            preds.append(mc_preds.mean(dim=0).numpy())
        else:
            model.eval()
            with torch.no_grad():
                preds.append(model(Xte_t).numpy())
    train_time = time.time() - t0
    final_pred = np.mean(preds, axis=0)
    t0 = time.time()
    _ = final_pred  # inference already done above; report train+inference combined time separately below
    infer_time = 0.0
    with torch.no_grad():
        t0 = time.time()
        if is_mc:
            _ = torch.stack([model(Xte_t) for _ in range(50)], dim=0).mean(dim=0).numpy()
        else:
            _ = model(Xte_t).numpy()
        infer_time = time.time() - t0
    n_params_report = n_params_total // n_models if is_ensemble else n_params_total
    return dict(model=name, train_time_s=train_time, inference_time_s=infer_time,
               R2=r2(y_te, final_pred), n_params=n_params_report)

rows = []
rows.append(time_and_eval("ANN_plain", PlainANN))
rows.append(time_and_eval("ResidualMLP", ResidualMLP))
rows.append(time_and_eval("ChebyKAN_lite", ChebyKANLite))
rows.append(time_and_eval("DeepEnsemble_5xMLP", PlainANN, is_ensemble=True, n_members=5))
rows.append(time_and_eval("MCDropout_BNN", MCDropoutBNN, is_mc=True))
fixed_df = pd.DataFrame(rows)
print("=== Corrected NN-family timing/complexity ===")
print(fixed_df.to_string(index=False))

complexity_path = MODELS_DIR / "pareto_complexity_timing.csv"
full_df = pd.read_csv(complexity_path)
nn_names = fixed_df["model"].tolist()
full_df = full_df[~full_df["model"].isin(nn_names)]
full_df = pd.concat([full_df, fixed_df], ignore_index=True)

def r2_col(df): return df["R2"]
is_pareto = []
for i, row in full_df.iterrows():
    dominated = ((full_df["R2"] >= row["R2"]) & (full_df["train_time_s"] <= row["train_time_s"]) &
                 ((full_df["R2"] > row["R2"]) | (full_df["train_time_s"] < row["train_time_s"]))).any()
    is_pareto.append(not dominated)
full_df["is_pareto_optimal"] = is_pareto
full_df.to_csv(complexity_path, index=False)
print(f"\nCorrected file written: {complexity_path}")

plt.figure(figsize=(7, 6))
plt.scatter(full_df["train_time_s"], full_df["R2"],
           c=["crimson" if x else "#2d7dd2" for x in full_df["is_pareto_optimal"]])
for _, row in full_df.iterrows():
    plt.annotate(row["model"], (row["train_time_s"], row["R2"]), fontsize=6)
plt.xscale("log"); plt.xlabel("Training time (s, log scale)"); plt.ylabel("Held-out R2")
plt.title("Pareto frontier: accuracy vs. training cost (corrected)")
plt.tight_layout(); plt.savefig(FIG / "pareto_frontier.png", dpi=200); plt.close()
print("Pareto plot regenerated with corrected NN timings.")
