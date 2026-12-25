# PALS Free-Volume / Gas Permeability Dataset and ML Benchmark

This repository contains a literature-compiled dataset and a machine
learning benchmark for predicting polymer gas permeability from
free-volume descriptors obtained by positron annihilation lifetime
spectroscopy (PALS).

Positron annihilation lifetime spectroscopy measures the lifetime and
intensity of ortho-positronium trapped in the sub-nanometer free-volume
holes of a glassy polymer. These quantities (o-Ps lifetime `tau3`,
intensity `I3`, the hole radius `R3` derived from `tau3` via the
Tao-Eldrup model, and the fractional free volume `FFV`) are the
textbook physical descriptors behind small-gas diffusion and
permeability in dense polymer membranes. This project assembles every
publicly reported pairing of PALS free-volume descriptors with a gas
permeability measurement that could be found across the published
literature, normalizes the result into a single modeling-ready table,
and benchmarks a large set of machine learning model families against
it.

## Dataset scale

- **423 rows** in the primary (strict) modeling dataset: every row
  pairs a real PALS free-volume observable (`tau3` lifetime or the
  derived hole radius `R3`) with a real gas permeability value.
- **14 distinct polymer families** (polyimides, polymers of intrinsic
  microporosity, poly(2,6-dimethyl-1,4-phenylene oxide), polysulfones,
  polynorbornenes, polycarbonates, and eight smaller families including
  fluorinated/silicon-containing and perfluorosulfonic acid polymers).
  Polyimides (241 rows) and polymers of intrinsic microporosity (99
  rows) together make up roughly 80% of the data; this family
  imbalance is real and is discussed explicitly in the accompanying
  analysis rather than hidden.
- **8 gases**: O2, N2, CO2, CH4, H2, He, Ar, Ne.
- **20 distinct source publications**.
- A secondary, broader dataset (**484 rows**, 23 source publications)
  additionally includes rows where the free-volume descriptor was
  obtained by a non-PALS method (Bondi group-contribution estimates,
  BET surface-area-derived values, or molecular simulation), used only
  for a secondary check of whether the free-volume method itself
  introduces systematic bias.

## Repository contents

### Data (`data/`)

| File | Rows | Description |
|---|---|---|
| `pals_permeability_ALL_raw_merged.csv` | 686 | All literature-extracted records before any filtering, one row per (polymer, gas, condition) combination reported in a source publication. |
| `pals_permeability_STRICT_ALL.csv` | 423 | Filtered to rows with a true PALS observable (`tau3` or `R3`) and a real gas permeability value. This is the primary dataset. |
| `pals_permeability_BROAD_any_method.csv` | 484 | Filtered to rows with any free-volume descriptor (PALS, Bondi, BET, or simulation) and a real gas permeability value. |
| `pals_permeability_MODELING_READY.csv` | 423 | `pals_permeability_STRICT_ALL.csv` after cleaning, categorical normalization, missing-value flagging, and feature engineering (65 columns). Used directly by the modeling scripts. |
| `pals_permeability_BROAD_MODELING_READY.csv` | 484 | Same processing applied to the broad dataset. |
| `pals_permeability_MODELING_READY_with_ids.csv` | 423 | `pals_permeability_MODELING_READY.csv` with 5 additional sample-identity columns appended (`canonical_polymer_id`, `polymer_sample_id`, `source_pub_lab_id`, `measurement_condition_id`, `observation_id`), produced by `17_dataset_id_hierarchy.py`. |
| `pals_permeability_MODELING_READY_with_gas_descriptors.csv` | 423 | `pals_permeability_MODELING_READY.csv` with 7 additional published gas-constant columns appended (critical temperature, polarizability, Lennard-Jones parameters, molar mass, acentric factor, condensability), produced by `19_gas_descriptors.py`. |

Each row carries full numeric provenance (original reported values,
parsed numeric values, and a flag for any value that required manual
interpretation), the measurement protocol (fitting program used to
extract PALS lifetimes, number of lifetime components fit, measurement
atmosphere, and measurement temperature for both the PALS and
permeability experiments, each captured as a categorical feature rather
than normalized away), and a `notes` field documenting any ambiguity
encountered during extraction.

### Scripts (`*.py`)

Run in this order to reproduce the pipeline from the raw merged data
through the full set of figures and tables:

1. **`02_merge_all_and_qa.py`** — merges the per-source extraction
   batches into the raw combined table and the strict/broad subsets,
   with QA summaries (family, gas, and source-publication breakdowns).
   (`01_merge_and_qa.py` is kept for reference; it covers an earlier,
   smaller merge that `02` supersedes.)
2. **`03_clean_normalize_featurize.py`** — normalizes free-text
   categorical fields (fitting program, lifetime-component model,
   measurement atmosphere, free-volume method) into clean categories,
   parses all numeric fields (handling approximate values, ranges, and
   plus/minus uncertainties), adds missing-value indicator columns,
   derives chemistry flags from polymer structure keywords (e.g.
   fluorination, spiro/contorted backbones, thermal rearrangement,
   crosslinking), and attaches standard gas kinetic-diameter values.
   Produces `pals_permeability_MODELING_READY.csv` and
   `data/CLEANING_LOG.md`.
3. **`04_train_benchmark.py`** — trains and evaluates 23 model
   families (18 classical/ensemble regressors: linear, ridge, lasso,
   elastic net, Bayesian ridge, partial least squares, support vector
   regression, k-nearest neighbors, decision tree, random forest, extra
   trees, gradient boosting, AdaBoost, bagging, XGBoost, LightGBM,
   CatBoost, and Gaussian process regression; plus 5 neural-network
   architectures: a standard feedforward network, a residual MLP, a
   Chebyshev-polynomial Kolmogorov-Arnold network, a 5-member deep
   ensemble, and a Monte Carlo dropout Bayesian neural network) under
   grouped 5-fold cross-validation (grouped by source publication and
   polymer identity so that no physical sample's repeated gas
   measurements leak across train/test folds), with source-level
   cluster bootstrap resampling for confidence intervals.
4. **`05_core_additions.py`** — back-transformed Barrer-scale error
   metrics, per-gas performance breakdown, SHAP and permutation feature
   importance, partial dependence, a Williams-plot applicability-domain
   diagnostic, a free-volume-method-bias check using the broad dataset,
   subgroup/slice analysis, error and failure-mode analysis, and a
   source-level-versus-polymer-level data leakage check (comparing
   cross-validation grouped by polymer identity against a stricter
   split that holds out entire source publications).
5. **`06_deep_dive_suite.py`** and **`06b_fix_nn_complexity.py`** —
   local-gradient and Sobol sensitivity analysis, input elasticity,
   feature-group and loss-term ablation, heteroscedastic aleatoric and
   deep-ensemble epistemic uncertainty quantification with calibration
   checks, PCA/t-SNE/UMAP representation analysis, learning curves,
   out-of-distribution cross-family transfer testing, a noise-robustness
   stress test, bias-variance decomposition, hyperparameter and
   architecture sweeps, and a Pareto frontier of accuracy versus model
   complexity and inference time.
6. **`07_make_all_figures_tables.py`** and **`07b_fix_pdp_and_shap.py`**
   — render the full set of figures and tables from the saved results
   of the previous steps.
7. **`08_nn_specific_figures.py`** — neural-network-specific
   diagnostics: training loss curves for each architecture, the learned
   nonlinear edge functions of the Kolmogorov-Arnold network, and raw
   pointwise uncertainty-versus-error scatter plots.
8. **`09_cross_model_feature_agreement.py`** — compares permutation
   feature importance across four distinct model families (gradient
   boosting, extreme gradient boosting, random forest, and a multilayer
   perceptron) on a shared holdout split, reporting pairwise rank
   correlation and top-feature overlap.
9. **`10_study_design_schematic.py`** — a schematic figure summarizing
   the overall data-compilation-to-benchmark pipeline.
10. **`11_graphical_abstract_version1.py`** and
    **`11b_graphical_abstract_version2.py`** — two alternative
    illustrative summary-figure layouts for the dataset and benchmark,
    built with matplotlib only (no retraining, no external inputs
    beyond the summary numbers already produced above).
11. **`12_cumulative_error_plot.py`** — cumulative-frequency-of-error
    plot for three representative model families, pure post-processing
    of the out-of-fold predictions already saved by `04_train_benchmark.py`.
12. **`13_shap_interaction_heatmap.py`** — SHAP pairwise feature-
    interaction-value heatmap for the top-10 features, CatBoost (the
    one model family here with a native interaction decomposition).
13. **`14_physics_baseline.py`** — a physics-inspired parametric
    free-volume baseline (Cohen-Turnbull plus Freeman's penetrant-size
    term), with only its two coefficients calibrated by least squares,
    evaluated under the same polymer-level grouped cross-validation as
    the main benchmark.
14. **`15_sensitivity_cone_plot.py`** — a 3D cone-spike rendering of the
    global Sobol sensitivity indices (first-order vs. total-order),
    pure post-processing of the already-saved Sobol sensitivity table.
15. **`16_final_graphical_abstract.py`** — a third, more compact
    graphical-abstract layout, embedding a real cropped inset of a
    supporting figure directly into each card.
16. **`17_dataset_id_hierarchy.py`** — builds an explicit 5-level
    sample-identity hierarchy for the strict dataset (chemical-structure
    identity, physical sample/treatment state, source publication,
    measurement condition, and individual observation), so every
    cross-validation grouping choice can be checked against a documented
    identity model, including a check for any chemically identical
    polymer reported across more than one source publication. Writes
    `data/pals_permeability_MODELING_READY_with_ids.csv`.
17. **`19_gas_descriptors.py`** — adds a set of published physical-
    constant gas descriptors (critical temperature, polarizability,
    Lennard-Jones parameters, molar mass, acentric factor, and a
    per-row condensability proxy) for the 8 gases in the dataset, drawn
    from standard reference tables, and checks whether adding them
    changes a CatBoost holdout fit. Writes
    `data/pals_permeability_MODELING_READY_with_gas_descriptors.csv`.
18. **`20_pals_descriptor_correlation.py`** — correlation/dependency
    analysis across the 7 numeric PALS observables (Pearson and
    Spearman matrices), a classification of which PALS/FFV quantities
    are independently measured versus derived, grouped-vs-individual
    SHAP importance for the physically dependent PALS cluster, a
    Tao-Eldrup-consistent joint perturbation-sensitivity check, and a
    confirmation of what the project's Sobol-style sensitivity code
    actually computes (a resampling-based approximation, not a full
    Sobol decomposition).
19. **`21_baseline_ladder.py`** — a fair-comparison baseline ladder:
    six rungs of increasing feature complexity (gas identity only,
    gas descriptors plus polymer family, the physics baseline, PALS
    descriptors alone, PALS plus chemistry, and the full feature set),
    all refit on an identical common row subset under the same
    polymer-level and paper-level grouped cross-validation used
    elsewhere in the project.
20. **`22_barrer_scale_metrics.py`** — rescales the cached
    out-of-fold predictions to the Barrer scale and recomputes error
    metrics there, adds MAPE/SMAPE and drops MASE (not meaningful for
    this cross-sectional dataset), computes a geometric-mean
    multiplicative error factor and factor-of-2/3/10 accuracy for the
    best model, and adds a paper-grouped cross-validation refit with a
    source-level cluster-bootstrap confidence interval.
21. **`23_reproducibility_table.py`** — a full reproducibility table
    for every benchmarked model family: missing-value handling,
    feature scaling, categorical encoding, exact fixed hyperparameters,
    random seeds, neural-network training details, and software
    versions, read directly from the benchmark script's own code.
22. **`24_nested_cv.py`** — a proper nested grouped cross-validation
    (an inner GroupKFold selecting hyperparameters from a small fixed
    grid, computed strictly within each outer training fold) for the
    top competing model families, plus a paired source-paper
    cluster-bootstrap comparison between them.
23. **`25_uq_calibration.py`** — an empirical calibration check for
    the deep-ensemble's epistemic-uncertainty estimate: per-member
    predictions are re-derived, Gaussian prediction intervals are
    built from the ensemble mean and spread, and empirical coverage is
    compared against nominal coverage across two grouping protocols.
24. **`26_applicability_domain_v2.py`** — extends the existing
    Williams-leverage applicability-domain diagnostic with a
    code-correctness audit plus three new per-row out-of-distribution
    signals computed under genuine leave-group-out cross-validation
    (nearest-training-distance, k-nearest-neighbor distance, and
    deep-ensemble disagreement), combined into one flag table with
    pairwise Spearman correlations between all signals.

`features_lib.py` and `label_lib.py` are shared helper modules
(feature-engineering utilities and plot-label/formatting utilities,
respectively) imported by the numbered scripts above.

## Requirements

- Python 3.10+
- Core: `numpy`, `pandas`, `scipy`
- Modeling: `scikit-learn`, `xgboost`, `lightgbm`, `catboost`, `torch`
- Analysis: `shap`, `umap-learn`
- Plotting: `matplotlib`

Install with:

```bash
pip install numpy pandas scipy scikit-learn xgboost lightgbm catboost torch shap umap-learn matplotlib
```

Each script reads from and writes to paths relative to its own
location; run them from within this directory (or adjust the `BASE`
path at the top of each script if relocating the data).
