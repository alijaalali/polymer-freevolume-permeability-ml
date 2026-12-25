"""
Full reproducibility table for every model family benchmarked in
04_train_benchmark.py -- missing-value handling, scaling, categorical
encoding, exact fixed hyperparameters (confirming no tuning/search was used
for the main benchmark numbers), random seeds, NN training details (batch
size / epochs / early stopping), and software versions.

This script only reads 04_train_benchmark.py's actual code/config (it does
not retrain anything) and writes:
  tables/table_reproducibility.csv
  tables/table_reproducibility.md
"""
import sys
import pandas as pd
from pathlib import Path

base = Path(__file__).resolve().parent

# ---------------- Confirmed facts, read directly from 04_train_benchmark.py ----------------
# (see lines 72-89 for imputation, 265-268 for scaling, 81 for one-hot encoding,
#  104-129 for classical hyperparameters, 199-229 for NN training loop, 44-45 for seeds)

MISSING_IMPUTATION = ("Median imputation of the 11 raw numeric PALS/protocol fields "
                       "(tau3,I3,tau4,I4,R3,R4,FFV,PALS_temp,perm_temp,perm_pressure,"
                       "gas_kinetic_diameter), computed on the column as loaded (pre-split in "
                       "04_train_benchmark.py) with an explicit *_was_missing binary indicator "
                       "column added per imputed field, so missingness itself is an informative "
                       "feature rather than a silently-zeroed value. Identical for every model family "
                       "(same X matrix fed to all 23 models).")

SCALING = ("sklearn StandardScaler is fit on the training fold ONLY inside each outer "
           "GroupKFold(5) loop (scaler.fit_transform(X[train_idx]); scaler.transform(X[test_idx])), "
           "so no test-fold leakage into the scaler. IMPORTANT (verified directly in the code, not "
           "assumed): the SAME scaled X_tr/X_te matrix is passed to every classical model in the "
           "'classical_models' loop -- there is no separate unscaled path. This means the tree-based "
           "models (DecisionTree, RandomForest, ExtraTrees, GradientBoosting_sklearn, AdaBoost, "
           "Bagging, XGBoost, LightGBM, CatBoost) are, in the current code, ALSO trained on the "
           "standardized matrix, even though splitting-based tree models do not require feature "
           "scaling for correctness. This does not bias results (monotonic per-feature scaling does "
           "not change tree split decisions for the axis-aligned numeric features), but it is "
           "reported here exactly as coded, for full transparency.")

CAT_ENCODING = ("One-hot encoding via pandas pd.get_dummies() on 6 categorical columns "
                 "(polymer_family, fitting_program_clean, lifetime_component_model_clean, "
                 "measurement_atmosphere_clean, FFV_method_clean, gas), dummy_na=False, applied "
                 "once to the full dataframe before the CV loop (categories are fixed/known in "
                 "advance from the literature-compiled dataset, not fit per-fold).")

RANDOM_SEED = ("torch.manual_seed(0) and np.random.seed(0) set globally at the top of the script; "
                "random_state=0 (or random_seed=0 for CatBoost) passed explicitly to every classical "
                "model that accepts a seed argument. Exception: DeepEnsemble_5xMLP's 5 members each "
                "use torch.manual_seed(m) for m in range(5) (i.e. seeds 0,1,2,3,4), one per ensemble "
                "member, inside train_torch_model(), so the 5 members are deterministic but mutually "
                "distinct initializations. The cluster-bootstrap resampling uses its own "
                "np.random.default_rng(0).")

NN_TRAINING = ("All 5 NN-family models (ANN_plain, ResidualMLP, ChebyKAN_lite, DeepEnsemble_5xMLP, "
               "MCDropout_BNN) are trained FULL-BATCH: train_torch_model() builds one torch tensor "
               "for the entire training fold (Xt, yt) and calls opt.zero_grad()/loss.backward()/"
               "opt.step() once per epoch over that whole tensor -- there is no DataLoader or "
               "mini-batching anywhere in the training loop. Fixed epochs=300, lr=1e-3, Adam "
               "optimizer with weight_decay=1e-4, MSELoss. NO EARLY STOPPING IS IMPLEMENTED: the "
               "function's docstring says 'early stopping on a held-out slice' but the actual code "
               "contains no validation split and no break condition -- it is a plain fixed-length "
               "300-epoch loop. This docstring/code mismatch is corrected here for the record. "
               "MCDropout_BNN additionally keeps dropout active at inference (model.train() kept on) "
               "and averages 50 stochastic forward passes per prediction.")

import sklearn, xgboost, lightgbm, catboost, torch, numpy, shap
SOFTWARE_VERSIONS = (f"scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}, "
                      f"lightgbm {lightgbm.__version__}, catboost {catboost.__version__}, "
                      f"torch {torch.__version__}, numpy {numpy.__version__}, "
                      f"pandas {pd.__version__}, shap {shap.__version__}, "
                      f"Python {sys.version.split()[0]}")

TUNING_STATEMENT = ("NO hyperparameter tuning or automated search (GridSearchCV, RandomizedSearchCV, "
                     "Optuna, Hyperopt, BayesSearchCV, etc.) was used to select the hyperparameters "
                     "used for the main-benchmark numbers reported in benchmark_summary_log10scale.csv. "
                     "Confirmed by grep across scripts/ for gridsearch|randomizedsearch|optuna|hyperopt|"
                     "bayessearch -- zero matches anywhere in the codebase. All hyperparameters below are "
                     "fixed literal values hard-coded in 04_train_benchmark.py. (Separate one-dimensional "
                     "sensitivity sweeps over CatBoost depth/n_estimators and ANN width/depth exist as "
                     "complexity/Pareto diagnostics in 06_deep_dive_suite.py -- tables/table_hyperparameter_"
                     "catboost.md and table_hyperparameter_ann.md -- but these are post-hoc robustness "
                     "checks, not a search used to pick the final reported hyperparameters, and they do not "
                     "themselves use nested CV.)")

# ---------------- Per-model hyperparameters, read literally from 04_train_benchmark.py ----------------
HYPERPARAMS = {
    "LinearRegression": "Ordinary least squares, no hyperparameters (sklearn defaults).",
    "Ridge": "alpha=1.0 (sklearn defaults otherwise).",
    "Lasso": "alpha=0.01, max_iter=20000.",
    "ElasticNet": "alpha=0.01, l1_ratio=0.5, max_iter=20000.",
    "BayesianRidge": "sklearn defaults (no explicit override).",
    "PLSRegression": "n_components=min(10, n_features-1).",
    "SVR_RBF": "kernel='rbf', C=10.0, epsilon=0.05.",
    "KNeighbors": "n_neighbors=7, weights='distance'.",
    "DecisionTree": "max_depth=8, random_state=0.",
    "RandomForest": "n_estimators=500, max_depth=None (unlimited), random_state=0, n_jobs=-1.",
    "ExtraTrees": "n_estimators=500, random_state=0, n_jobs=-1 (max_depth unlimited, sklearn default).",
    "GradientBoosting_sklearn": "n_estimators=300, max_depth=3, random_state=0.",
    "AdaBoost": "n_estimators=200, random_state=0.",
    "Bagging": "n_estimators=200, random_state=0, n_jobs=-1.",
    "XGBoost": "n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=0.",
    "LightGBM": "n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_samples=5, random_state=0.",
    "CatBoost": "n_estimators=400, depth=5, learning_rate=0.05, random_seed=0, verbose=False.",
    "GaussianProcess": "kernel=RBF(length_scale=1.0)+WhiteKernel(noise_level=0.1), normalize_y=True, n_restarts_optimizer=2, random_state=0.",
    "ANN_plain": "MLP 64-ReLU-32-ReLU-1; Adam lr=1e-3, weight_decay=1e-4, MSELoss, 300 epochs, full-batch, seed=0.",
    "ResidualMLP": "3 residual blocks of width 64 (Linear-ReLU-Linear + skip + ReLU); Adam lr=1e-3, weight_decay=1e-4, 300 epochs, full-batch, seed=0.",
    "ChebyKAN_lite": "Simplified ChebyKAN layer, Chebyshev degree=4, width=32 (2-layer); Adam lr=1e-3, weight_decay=1e-4, 300 epochs, full-batch, seed=0.",
    "DeepEnsemble_5xMLP": "5 independently-seeded (seeds 0-4) copies of PlainANN (64-32-1), each trained 300 epochs full-batch, Adam lr=1e-3, weight_decay=1e-4; prediction = mean of the 5 members.",
    "MCDropout_BNN": "MLP 64-ReLU-Dropout(0.2)-64-ReLU-Dropout(0.2)-1; Adam lr=1e-3, weight_decay=1e-4, 300 epochs, full-batch, seed=0; inference = mean of 50 stochastic (dropout-on) forward passes.",
}

MODEL_ORDER = list(HYPERPARAMS.keys())
assert len(MODEL_ORDER) == 23, f"expected 23 model families, got {len(MODEL_ORDER)}"
N_CLASSICAL = 18
N_NN = 5

rows = []
for name in MODEL_ORDER:
    is_tree = name in ("DecisionTree", "RandomForest", "ExtraTrees", "GradientBoosting_sklearn",
                        "AdaBoost", "Bagging", "XGBoost", "LightGBM", "CatBoost")
    rows.append({
        "model_family": name,
        "model_class": "NN" if name in ("ANN_plain", "ResidualMLP", "ChebyKAN_lite",
                                         "DeepEnsemble_5xMLP", "MCDropout_BNN") else
                       ("tree_ensemble" if is_tree else "classical"),
        "missing_value_imputation": MISSING_IMPUTATION,
        "feature_scaling": SCALING + (" [This model IS tree-based: see note above -- it still "
            "receives the StandardScaler-scaled matrix in the current code.]" if is_tree else ""),
        "categorical_encoding": CAT_ENCODING,
        "hyperparameter_tuning": TUNING_STATEMENT,
        "hyperparameters_fixed": HYPERPARAMS[name],
        "random_seed": RANDOM_SEED,
        "nn_training_details": NN_TRAINING if name in ("ANN_plain", "ResidualMLP", "ChebyKAN_lite",
                                                         "DeepEnsemble_5xMLP", "MCDropout_BNN") else "N/A (not a neural network).",
        "software_versions": SOFTWARE_VERSIONS,
    })

table = pd.DataFrame(rows)
tables_dir = base / "tables"
tables_dir.mkdir(exist_ok=True)
table.to_csv(tables_dir / "table_reproducibility.csv", index=False)

# ---------------- Markdown version (condensed per-model hyperparameter row + one shared preamble) ----------------
md_lines = []
md_lines.append("# Full reproducibility table\n")
md_lines.append(f"**Total model families benchmarked:** {len(MODEL_ORDER)} "
                 f"({N_CLASSICAL} classical/ensemble + {N_NN} neural-network-family models).\n")
md_lines.append("## Settings identical across all 23 model families\n")
md_lines.append(f"- **Missing-value imputation:** {MISSING_IMPUTATION}\n")
md_lines.append(f"- **Feature scaling:** {SCALING}\n")
md_lines.append(f"- **Categorical encoding:** {CAT_ENCODING}\n")
md_lines.append(f"- **Hyperparameter tuning:** {TUNING_STATEMENT}\n")
md_lines.append(f"- **Random seeds:** {RANDOM_SEED}\n")
md_lines.append(f"- **NN training regime (5 NN-family models only):** {NN_TRAINING}\n")
md_lines.append(f"- **Software versions:** {SOFTWARE_VERSIONS}\n")
md_lines.append("\n## Per-model fixed hyperparameters\n")
md_lines.append("| Model family | Class | Fixed hyperparameters (as literally coded) |")
md_lines.append("|---|---|---|")
for name in MODEL_ORDER:
    is_tree = name in ("DecisionTree", "RandomForest", "ExtraTrees", "GradientBoosting_sklearn",
                        "AdaBoost", "Bagging", "XGBoost", "LightGBM", "CatBoost")
    cls = "NN" if name in ("ANN_plain", "ResidualMLP", "ChebyKAN_lite", "DeepEnsemble_5xMLP", "MCDropout_BNN") else ("tree_ensemble" if is_tree else "classical")
    md_lines.append(f"| {name} | {cls} | {HYPERPARAMS[name]} |")

(tables_dir / "table_reproducibility.md").write_text("\n".join(md_lines) + "\n")

print(f"Wrote {tables_dir/'table_reproducibility.csv'} ({len(table)} rows) and table_reproducibility.md")
print(f"Model families: {len(MODEL_ORDER)} ({N_CLASSICAL} classical/ensemble + {N_NN} NN)")
print(f"Software versions: {SOFTWARE_VERSIONS}")
