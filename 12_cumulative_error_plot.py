"""
Cumulative-frequency-of-error plot (empirical CDF of absolute error) on
the log10-Barrer scale, three representative model families, pure
post-processing of the out-of-fold predictions already saved by
04_train_benchmark.py (models/oof_predictions_all_models.csv) -- no
retraining.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_lib import clean_label

BASE = Path(__file__).resolve().parent
MODELS_DIR = BASE / "models"
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(exist_ok=True)

MODELS = {"DeepEnsemble_5xMLP": "#2d7dd2", "CatBoost": "#e84855", "LinearRegression": "#9b5de5"}

oof = pd.read_csv(MODELS_DIR / "oof_predictions_all_models.csv")
y_true = oof["y_true_log10"].to_numpy(float)

fig, ax = plt.subplots(figsize=(7.5, 6))
summary_rows = []

for model_name, color in MODELS.items():
    pred = oof[model_name].to_numpy(float)
    valid = ~np.isnan(pred) & ~np.isnan(y_true)
    abs_err = np.abs(y_true[valid] - pred[valid])

    x = np.sort(abs_err)
    cy = np.arange(1, len(x) + 1) / len(x) * 100
    ax.plot(x, cy, color=color, lw=2, label=model_name.replace("_", " "))

    p70, p90 = np.percentile(abs_err, 70), np.percentile(abs_err, 90)
    summary_rows.append({"model": model_name, "n": int(valid.sum()),
                          "p70_abs_err_log10barrer": p70, "p90_abs_err_log10barrer": p90,
                          "max_abs_err_log10barrer": abs_err.max()})
    print(f"{model_name} (n={int(valid.sum())}): 70th pct abs err={p70:.3g}, 90th pct abs err={p90:.3g} (log10 Barrer)")

ax.set_xlabel(r"Absolute error threshold ($\log_{10}$ Barrer)")
ax.set_ylabel("Cumulative percent of out-of-fold predictions below threshold")
ax.set_title("Cumulative error-frequency, representative model families\n(polymer-level grouped cross-validation)")
for ref in [70, 90]:
    ax.axhline(ref, color="#6b7280", lw=0.8, ls=":")
ax.legend(frameon=True, edgecolor="black", fancybox=False, fontsize=9.5, loc="lower right")
fig.tight_layout()
right = ax.get_xlim()[1]
for ref in [70, 90]:
    ax.text(right * 0.995, ref, f"{ref}%", fontsize=8.5, color="#6b7280", va="bottom", ha="right")
fig.savefig(FIG_DIR / "cumulative_error_distribution.png", dpi=200, bbox_inches="tight")
print("saved figures/cumulative_error_distribution.png")

pd.DataFrame(summary_rows).to_csv(MODELS_DIR / "cumulative_error_summary.csv", index=False)
print("saved models/cumulative_error_summary.csv")
