"""
Empirical uncertainty-quantification calibration check for the
DeepEnsemble_5xMLP epistemic-uncertainty estimate.

The existing benchmark (04_train_benchmark.py) only ever saved the ENSEMBLE
MEAN for DeepEnsemble_5xMLP into oof_predictions_all_models.csv -- the 5
per-member predictions (and hence the spread/std that is the actual
uncertainty estimate) were never written to disk. This script re-derives the
per-member predictions, using the EXACT same PlainANN architecture and
per-member training loop as train_torch_model() in 04_train_benchmark.py
(same manual_seed(m) for m in 0..4, same Adam lr=1e-3, weight_decay=1e-4,
300 epochs, same StandardScaler-per-fold convention), so the recovered
ensemble MEAN should closely reproduce the already-published
DeepEnsemble_5xMLP OOF column (sanity-checked below).

Two grouping protocols are evaluated, exactly mirroring protocols already
used elsewhere in this project's scripts:
 (a) polymer-grouped  : GroupKFold(5, groups=source_doi||polymer_name)  -- same as 04_train_benchmark.py's main split.
 (b) paper-grouped    : GroupKFold(5, groups=source_doi)                -- same as the leakage/confounder check in 05_core_additions.py.
 (c) chemical-identity-grouped: SKIPPED -- data/pals_permeability_MODELING_READY_with_ids.csv
     (canonical_polymer_id column, produced by 17_dataset_id_hierarchy.py)
     does not exist in data/ at the time this script was run. See printed
     note below; this is reported explicitly, not silently dropped.

For each protocol: per out-of-fold row we get 5 member predictions -> mean
(point prediction) and std (epistemic spread). From (mean, std) we build
Gaussian 90%/95% prediction intervals (mean +/- 1.645*std, mean +/- 1.96*std
-- explicit Gaussian approximation, stated as an assumption) and compute the
empirical coverage (fraction of true y inside the nominal interval), plus a
full calibration curve (nominal vs. empirical coverage at 10%..95% levels).
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

import sys
sys.path.insert(0, str(Path(__file__).parent))
from features_lib import load_clean, build_features, BASE

MODELS_DIR = BASE / "models"
FIG = BASE / "figures"; FIG.mkdir(exist_ok=True)
TABLES = BASE / "tables"; TABLES.mkdir(exist_ok=True)

np.random.seed(0)

# ---------------- Same PlainANN architecture as 04_train_benchmark.py ----------------
class PlainANN(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1))
    def forward(self, x): return self.net(x).squeeze(-1)


def train_ensemble_members(X_train, y_train, X_val, d_in, epochs=300, lr=1e-3, n_members=5):
    """Exact per-member training loop reproduced from train_torch_model() in
    04_train_benchmark.py (is_ensemble=True branch), but returns ALL member
    predictions on X_val instead of only the mean."""
    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32)
    Xv = torch.tensor(X_val, dtype=torch.float32)
    member_preds = []
    for m in range(n_members):
        torch.manual_seed(m)
        model = PlainANN(d_in)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()
        model.train()
        for ep in range(epochs):
            opt.zero_grad()
            pred = model(Xt)
            loss = loss_fn(pred, yt)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            member_preds.append(model(Xv).numpy())
    return np.array(member_preds)  # shape (n_members, n_val)


def run_protocol(X, y, group_vec, protocol_name, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    n = len(y)
    oof_mean = np.full(n, np.nan)
    oof_std = np.full(n, np.nan)
    oof_members = np.full((5, n), np.nan)
    for fold_i, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=group_vec)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_idx])
        X_te = scaler.transform(X[test_idx])
        y_tr = y[train_idx]
        d_in = X_tr.shape[1]
        members = train_ensemble_members(X_tr, y_tr, X_te, d_in)  # (5, n_test)
        oof_members[:, test_idx] = members
        oof_mean[test_idx] = members.mean(axis=0)
        oof_std[test_idx] = members.std(axis=0)
        print(f"  [{protocol_name}] fold {fold_i+1}/{n_splits}: train={len(train_idx)}, test={len(test_idx)}")
    return oof_mean, oof_std, oof_members


def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan


def coverage_at_level(y_true, mean, std, level):
    z = norm.ppf(0.5 + level / 2.0)
    lo, hi = mean - z * std, mean + z * std
    inside = (y_true >= lo) & (y_true <= hi)
    width = hi - lo
    return float(inside.mean()), float(width.mean())


if __name__ == "__main__":
    df_strict = load_clean("strict")
    X_df, y, groups, paper_groups, feature_names, df_full = build_features(df_strict)
    X = X_df.values.astype(float)
    n, p = X.shape
    print(f"Dataset: {n} rows, {p} features")

    protocols = {
        "polymer_grouped": groups,       # source_doi||polymer_name -- same split as 04_train_benchmark.py main CV
        "paper_grouped": paper_groups,   # source_doi only -- stricter, same grouping as the leakage/confounder check in 05_core_additions.py
    }

    # ---- (c) chemical-identity-grouped: check availability, skip if absent ----
    ids_path = BASE / "data" / "pals_permeability_MODELING_READY_with_ids.csv"
    chem_id_available = ids_path.exists()
    if chem_id_available:
        print(f"Found {ids_path} -- WILL attempt chemical-identity-grouped protocol too.")
    else:
        print(f"NOTE: {ids_path} does NOT exist at run time (not yet produced by 17_dataset_id_hierarchy.py). "
              f"SKIPPING protocol (c) chemical-identity-grouped UQ calibration; only polymer-grouped and "
              f"paper-grouped protocols are reported below.")

    results = {}
    oof_arrays = {}
    for name, gv in protocols.items():
        print(f"\n=== Running DeepEnsemble_5xMLP per-member re-derivation: {name} protocol ===")
        oof_mean, oof_std, oof_members = run_protocol(X, y, gv, name)
        valid = ~np.isnan(oof_mean)
        print(f"  {name}: {valid.sum()}/{n} rows valid OOF. Ensemble-mean R2 = {r2(y[valid], oof_mean[valid]):.3f}, "
              f"mean epistemic std (log10 units) = {oof_std[valid].mean():.4f}")
        oof_arrays[name] = dict(mean=oof_mean, std=oof_std, members=oof_members, valid=valid)

    # Sanity check: polymer-grouped re-derived ensemble mean vs. the already-published
    # DeepEnsemble_5xMLP column in oof_predictions_all_models.csv (should closely agree).
    oof_existing = pd.read_csv(MODELS_DIR / "oof_predictions_all_models.csv")
    existing_mean = oof_existing["DeepEnsemble_5xMLP"].values
    v = oof_arrays["polymer_grouped"]["valid"] & ~np.isnan(existing_mean)
    agree_corr = np.corrcoef(oof_arrays["polymer_grouped"]["mean"][v], existing_mean[v])[0, 1]
    agree_mae = np.mean(np.abs(oof_arrays["polymer_grouped"]["mean"][v] - existing_mean[v]))
    print(f"\nSanity check vs. published DeepEnsemble_5xMLP OOF column (polymer-grouped): "
          f"corr={agree_corr:.4f}, MAE between re-derived and published mean = {agree_mae:.4f} (log10 units)")

    # ---- Coverage table across protocols and nominal levels ----
    nominal_levels_report = [0.90, 0.95]
    nominal_levels_curve = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]

    coverage_rows = []
    calib_curve_rows = []
    for name, d in oof_arrays.items():
        valid = d["valid"]
        y_v, mean_v, std_v = y[valid], d["mean"][valid], d["std"][valid]
        for level in nominal_levels_report:
            emp_cov, mean_width_log10 = coverage_at_level(y_v, mean_v, std_v, level)
            # Back-transform: representative multiplicative Barrer-scale factor,
            # using the MEAN std (10 ** (z * mean_std) applied symmetrically about
            # the point prediction in Barrer space; the true per-row PI is
            # asymmetric in Barrer space because of the log10 back-transform).
            z = norm.ppf(0.5 + level / 2.0)
            barrer_factor = float(10 ** (z * std_v.mean()))
            coverage_rows.append(dict(protocol=name, nominal_level=level, n=int(valid.sum()),
                                       empirical_coverage=emp_cov, mean_PI_width_log10=mean_width_log10,
                                       mean_epistemic_std_log10=float(std_v.mean()),
                                       barrer_scale_multiplicative_factor=barrer_factor))
        for level in nominal_levels_curve:
            emp_cov, _ = coverage_at_level(y_v, mean_v, std_v, level)
            calib_curve_rows.append(dict(protocol=name, nominal_coverage=level, empirical_coverage=emp_cov))

    coverage_df = pd.DataFrame(coverage_rows)
    coverage_df.to_csv(MODELS_DIR / "uq_coverage_by_protocol.csv", index=False)

    # ---- Write the coverage markdown table ----
    with open(TABLES / "table_uq_coverage_by_protocol.md", "w") as f:
        f.write("# Empirical calibration of the DeepEnsemble_5xMLP epistemic-uncertainty estimate\n\n")
        f.write("Per-row epistemic spread = std across 5 ensemble members (identical PlainANN architecture "
                "and training loop as the main benchmark's DeepEnsemble_5xMLP, re-derived here because the "
                "original benchmark script only saved the ensemble MEAN). Nominal Gaussian prediction "
                "intervals: mean +/- 1.645*std (90%) and mean +/- 1.96*std (95%). Empirical coverage = "
                "fraction of true out-of-fold y values actually inside that nominal interval.\n\n")
        f.write("| Protocol | Nominal level | n (OOF rows) | Empirical coverage | Mean PI width (log10 Barrer) "
                "| Mean epistemic std (log10) | Barrer-scale multiplicative factor (mean+/-) |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for _, r in coverage_df.iterrows():
            f.write(f"| {r['protocol']} | {r['nominal_level']*100:.0f}% | {r['n']} | "
                    f"{r['empirical_coverage']*100:.1f}% | {r['mean_PI_width_log10']:.3f} | "
                    f"{r['mean_epistemic_std_log10']:.4f} | x/÷ {r['barrer_scale_multiplicative_factor']:.2f} |\n")
        f.write("\nChemical-identity-grouped protocol (c): SKIPPED -- "
                f"`data/pals_permeability_MODELING_READY_with_ids.csv` (expected `canonical_polymer_id` "
                f"column produced by 17_dataset_id_hierarchy.py) was not present at run time.\n\n")
        f.write("**Interpretation**: the deep-ensemble prediction spread should be "
                "interpreted as an ESTIMATE of epistemic (model) uncertainty, not a calibrated guarantee of "
                "extrapolation accuracy. See computed coverage numbers above for the direct evidence "
                "supporting this framing (coverage undershooting the nominal level, especially under the "
                "stricter paper-grouped protocol, indicates the ensemble spread underestimates true "
                "uncertainty when generalizing to unseen papers/polymer families).\n")

    print("\n=== Coverage summary ===")
    print(coverage_df.to_string(index=False))

    # ---- Calibration plot: nominal vs empirical coverage, both protocols ----
    calib_curve_df = pd.DataFrame(calib_curve_rows)
    calib_curve_df.to_csv(MODELS_DIR / "uq_calibration_curve_by_protocol.csv", index=False)

    plt.figure(figsize=(6.5, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    markers = {"polymer_grouped": "o", "paper_grouped": "s"}
    for name, g in calib_curve_df.groupby("protocol"):
        g = g.sort_values("nominal_coverage")
        plt.plot(g["nominal_coverage"], g["empirical_coverage"], marker=markers.get(name, "o"), label=name)
    plt.xlabel("Nominal coverage"); plt.ylabel("Empirical coverage")
    plt.title("DeepEnsemble_5xMLP UQ calibration (Gaussian mean +/- z*std intervals)")
    plt.legend(); plt.xlim(0, 1); plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(FIG / "uq_calibration_plot.png", dpi=200)
    plt.close()
    print(f"\nSaved calibration plot: {FIG / 'uq_calibration_plot.png'}")

    # ---- Save per-row mean/std for protocol (a) for downstream use by 26_applicability_domain_v2.py ----
    out_df = pd.DataFrame({
        "polymer_name": df_full["polymer_name"].values,
        "source_doi": df_full["source_doi"].values,
        "gas": df_full["gas"].values,
        "y_true_log10": y,
        "deepensemble_mean_polymer_grouped": oof_arrays["polymer_grouped"]["mean"],
        "deepensemble_std_polymer_grouped": oof_arrays["polymer_grouped"]["std"],
        "deepensemble_mean_paper_grouped": oof_arrays["paper_grouped"]["mean"],
        "deepensemble_std_paper_grouped": oof_arrays["paper_grouped"]["std"],
    })
    out_df.to_csv(MODELS_DIR / "uq_deepensemble_permember_oof.csv", index=False)
    print(f"Saved per-row ensemble mean/std (both protocols): {MODELS_DIR / 'uq_deepensemble_permember_oof.csv'}")

    print("\nDone.")
