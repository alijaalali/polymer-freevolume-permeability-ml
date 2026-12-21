"""
Regenerate EVERY figure and table from the already-saved analysis CSVs/JSON
(no retraining -- pure replotting/formatting). Conventions applied throughout:
 - No underscores anywhere in axis labels, legends, or titles (clean_label()).
 - R-squared and log10 are always written with a real superscript/subscript
   via matplotlib mathtext ($R^2$, $\\log_{10}$), never as plain "R2"/"log10".
 - Multi-panel figures laid out 2-per-row; if the panel count is odd, the
   final panel spans the full width of its own last row (reads as centered).
 - A panel with exactly one data series uses black.
 - The Pareto frontier uses a distinct color per model with a legend, not
   text labels next to points.
 - Full parity plots are produced for ALL 23 models (not just the top few),
   split into a classical/ensemble figure and a neural-network-family figure.
 - The old benchmark_model_comparison.png bar chart is DROPPED -- that
   comparison is reported as a table only (table_benchmark_log10.md /
   table_benchmark_barrer.md).
 - Every table is written as a clean Markdown file in tables/.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent))
from label_lib import R2, LOG10, PRETTY, GAS_SUBSCRIPT, gas_label, clean_label, clean_value, sphere_scatter, harsh_color, sphere_legend_handles

BASE = Path("/glade/work/ajalali/33 - PALS-FreeVolume-GasPermeability-ML-project")
MODELS = BASE / "models"
FIG = BASE / "figures"
TABLES = BASE / "tables"
FIG.mkdir(exist_ok=True); TABLES.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11})

# ----------------------------------------------------------------- layout helper
def make_grid(n, panel_size=(4.5, 4)):
    """Return (fig, axes_list) with n panels, 2 per row, last odd panel full-width."""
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

BLACK = "#1a1a1a"
# Parity-plot-specific colors (kept separate from PALETTE, which is reused for
# unrelated bar charts elsewhere in this script -- changing PALETTE[1] would
# have silently recolored those too). Data points are blue, the
# actual=predicted reference line is a distinct "Harsh Red" for clear
# separation from the blue points.
PARITY_BLUE = "#1268FB"  # "Harsh Blue"
HARSH_RED = "#ED1C06"
PALETTE = ["#2d7dd2", "#e84855", "#2ecc71", "#f4a261", "#9b5de5", "#00bbf9", "#f15bb5",
          "#118ab2", "#ef476f", "#06d6a0", "#ffd166", "#073b4c", "#8338ec", "#fb5607",
          "#3a86ff", "#ff006e", "#8ac926", "#1982c4", "#6a4c93", "#ffca3a", "#c9184a", "#4cc9f0", "#4361ee"]

def balanced_chunks(lst, max_n=4):
    """Split lst into near-equal-size chunks, each with at most max_n items."""
    n = len(lst)
    if n == 0:
        return []
    n_chunks = -(-n // max_n)  # ceil
    base, rem = divmod(n, n_chunks)
    chunks, i = [], 0
    for c in range(n_chunks):
        size = base + (1 if c < rem else 0)
        chunks.append(lst[i:i + size])
        i += size
    return chunks

def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)
    print(f"  wrote figures/{name}")

def write_md_table(df, title, filename, float_fmt="{:.3f}", rename=True):
    d = df.copy()
    if rename:
        d.columns = [clean_label(c) for c in d.columns]
    lines = [f"# {title}", ""]
    header = "| " + " | ".join(d.columns) + " |"
    sep = "|" + "|".join(["---"] * len(d.columns)) + "|"
    lines += [header, sep]
    for _, row in d.iterrows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append(float_fmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    (TABLES / filename).write_text("\n".join(lines) + "\n")
    print(f"  wrote tables/{filename}")

# clean up any stale figures from earlier drafts that are now superseded
import glob as _glob
for stale_pattern in ["benchmark_model_comparison.png", "parity_plots_top4.png",
                      "parity_plots_classical_all18.png", "parity_plots_nn_all5.png"]:
    for p in _glob.glob(str(FIG / stale_pattern)):
        Path(p).unlink()
        print(f"  removed stale figures/{Path(p).name}")

NN_MODELS = {"ANN_plain", "ResidualMLP", "ChebyKAN_lite", "DeepEnsemble_5xMLP", "MCDropout_BNN"}

print("=" * 70); print("1. BENCHMARK MODEL COMPARISON -- TABLE ONLY (no bar chart, per instruction)"); print("=" * 70)
log10_df = pd.read_csv(MODELS / "benchmark_summary_log10scale_NO_MAPE.csv").sort_values("R2", ascending=False)
barrer_df = pd.read_csv(MODELS / "benchmark_summary_BARRERscale.csv").sort_values("R2", ascending=False)
log10_df_disp = log10_df.copy(); log10_df_disp["model"] = log10_df_disp["model"].map(clean_value)
barrer_df_disp = barrer_df.copy(); barrer_df_disp["model"] = barrer_df_disp["model"].map(clean_value)
write_md_table(log10_df_disp, f"Benchmark summary ({LOG10} scale, MAPE/SMAPE excluded)", "table_benchmark_log10.md")
write_md_table(barrer_df_disp, "Benchmark summary (Barrer scale)", "table_benchmark_barrer.md")

print("=" * 70); print("2. PARITY PLOTS (predicted vs actual) -- ALL 23 MODELS, split classical/NN"); print("=" * 70)
oof = pd.read_csv(MODELS / "oof_predictions_all_models.csv")
all_models_ranked = log10_df["model"].tolist()
classical_models = [m for m in all_models_ranked if m not in NN_MODELS]
nn_models = [m for m in all_models_ranked if m in NN_MODELS]

def plot_parity_grid(models, filename, panel_size=(4.4, 4.4)):
    fig, axes = make_grid(len(models), panel_size=panel_size)
    lims = [oof["y_true_log10"].min() - 0.3, oof["y_true_log10"].max() + 0.3]
    for ax, m in zip(axes, models):
        valid = oof[m].notna()
        sphere_scatter(ax, oof.loc[valid, "y_true_log10"], oof.loc[valid, m], base_color=PARITY_BLUE, size=55)
        ax.plot(lims, lims, color=HARSH_RED, linestyle="--", linewidth=1.5, zorder=1)
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel(f"Actual {LOG10} permeability (Barrer)")
        ax.set_ylabel(f"Predicted {LOG10} permeability (Barrer)")
        r2v = log10_df.loc[log10_df["model"] == m, "R2"].values[0]
        ax.set_title(f"{clean_value(m)} ({R2} = {r2v:.3f})", fontsize=10)
    savefig(fig, filename)

# Split into groups of at most 4 panels each (per instruction: never more than
# 4 subfigures in one figure). These all go in the SI -- no count limit there.
for i, chunk in enumerate(balanced_chunks(classical_models, max_n=4), start=1):
    plot_parity_grid(chunk, f"parity_plots_classical_{i}.png")
for i, chunk in enumerate(balanced_chunks(nn_models, max_n=4), start=1):
    plot_parity_grid(chunk, f"parity_plots_nn_{i}.png")

print("=" * 70); print("3. PERMUTATION IMPORTANCE (single bar panel)"); print("=" * 70)
perm_df = pd.read_csv(MODELS / "permutation_importance.csv").sort_values("perm_importance_mean", ascending=False).head(15)
fig, ax = plt.subplots(figsize=(7, 6))
ax.barh([clean_label(f) for f in perm_df["feature"]][::-1], perm_df["perm_importance_mean"][::-1],
       xerr=perm_df["perm_importance_std"][::-1], color=PALETTE[0])
ax.set_xlabel(f"Permutation importance ({R2} drop)"); ax.set_title("Permutation importance (top 15)")
savefig(fig, "permutation_importance_top15.png")
write_md_table(perm_df, "Permutation importance (top 15 features)", "table_permutation_importance.md")

shap_df = pd.read_csv(MODELS / "shap_feature_importance.csv").sort_values("mean_abs_shap", ascending=False)
write_md_table(shap_df.head(15), "SHAP feature importance (top 15)", "table_shap_importance.md")

print("=" * 70); print("4. PARTIAL DEPENDENCE -- feature list table (figure made by 07b)"); print("=" * 70)
pdp_features = ["gas_kinetic_diameter_A", "R3_angstrom_value", "R4_angstrom_value", "tau3_ns_value", "FFV_percent_value"]
write_md_table(pd.DataFrame({"feature": [clean_label(f) for f in pdp_features]}),
              "Partial-dependence features (figure: partial_dependence_top5.png)", "table_pdp_features.md")

print("=" * 70); print("5. APPLICABILITY DOMAIN (Williams plot, clean labels)"); print("=" * 70)
ad_df = pd.read_csv(MODELS / "applicability_domain_williams.csv")
fig, ax = plt.subplots(figsize=(7, 6))
colors = np.where(ad_df["outside_AD"], PALETTE[1], PALETTE[0])
ax.scatter(ad_df["leverage"], ad_df["std_residual"], c=colors, alpha=0.75, edgecolor="k", linewidth=0.3)
h_star = ad_df["h_star"].iloc[0]
ax.axvline(h_star, color="gray", linestyle="--", label=f"Leverage threshold = {h_star:.3f}")
ax.axhline(3, color="gray", linestyle=":"); ax.axhline(-3, color="gray", linestyle=":")
ax.set_xlabel("Leverage"); ax.set_ylabel("Standardized residual")
ax.set_title("Applicability domain (Williams plot)")
ax.legend(["Outside domain", "Inside domain", f"Leverage threshold = {h_star:.3f}"], fontsize=8)
savefig(fig, "williams_plot_AD.png")
write_md_table(ad_df[ad_df["outside_AD"]].sort_values("leverage", ascending=False),
              "Points outside the applicability domain", "table_outside_AD.md")

print("=" * 70); print("6. UQ CALIBRATION (clean labels)"); print("=" * 70)
calib_df = pd.read_csv(MODELS / "uq_calibration.csv")
fig, ax = plt.subplots(figsize=(6.5, 5.5))
for i, (label, g) in enumerate(calib_df.groupby("uq_type")):
    nice = "Aleatoric (heteroscedastic NN)" if "aleatoric" in label else "Epistemic (deep ensemble)"
    ax.plot(g["mean_predicted_std"], g["mean_observed_abs_error"], marker="o", color=PALETTE[i], label=nice)
ax.set_xlabel("Mean predicted standard deviation (binned)")
ax.set_ylabel("Mean observed absolute error")
ax.set_title("Uncertainty calibration")
ax.legend()
savefig(fig, "uq_calibration.png")
write_md_table(calib_df, "Uncertainty calibration bins", "table_uq_calibration.md")

print("=" * 70); print("7. REPRESENTATION (PCA / t-SNE / UMAP) -- 3 panels, odd layout"); print("=" * 70)
repr_df = pd.read_csv(MODELS / "representation_embeddings.csv")
families = sorted(repr_df["polymer_family"].unique())
fig, axes = make_grid(3, panel_size=(5.5, 5))
# Vivid, consistently-saturated version of each family's PALETTE color --
# sphere_scatter's own radial gradient lightens a point toward its core, so
# an already-pale PALETTE entry (e.g. a light yellow/light blue) washed out
# almost to white; harsh_color() pins every family to the same punchy
# lightness/saturation band first, fixing this regardless of how light the
# original palette entry was.
family_colors = [harsh_color(PALETTE[fi % len(PALETTE)]) for fi in range(len(families))]
for ax, (ex, ey, title) in zip(axes, [("pca1", "pca2", "PCA"), ("tsne1", "tsne2", "t-SNE"), ("umap1", "umap2", "UMAP")]):
    for fi, fam in enumerate(families):
        m = repr_df["polymer_family"] == fam
        sphere_scatter(ax, repr_df.loc[m, ex], repr_df.loc[m, ey], base_color=family_colors[fi], size=40, max_lighten=0.32)
    ax.set_title(title); ax.set_xlabel(f"{title} dimension 1"); ax.set_ylabel(f"{title} dimension 2")
# sphere_scatter draws several unlabeled scatter layers per family, so the
# legend needs manual proxy handles (one per family, same color) rather than
# the per-call `label=` matplotlib normally picks up from a single scatter().
# sphere_legend_handles() draws each legend key as a mini sphere (rim + body
# + highlight) matching the actual marker shape, instead of a flat dot.
# Placed as a figure-level legend BELOW the third (UMAP) panel, in 3
# columns, rather than inside any panel -- an in-panel legend (even
# "loc=best") sat on top of real data points in dense corners. A first
# attempt combined fig.tight_layout() + bbox_inches="tight" on save, which
# still overlapped the UMAP panel's own tick labels/x-label: tight_layout()
# shrinks the margins to fit the AXES only (it has no idea a figure-level
# legend is coming), so there was almost no real gap below UMAP for the
# legend to sit in -- bbox_inches="tight" at save time just expanded the
# saved canvas around the overlap rather than preventing it. Fixed by
# explicitly reserving real bottom margin with subplots_adjust() BEFORE
# placing the legend, and skipping tight_layout()/bbox_inches="tight"
# entirely so that reserved margin is respected exactly.
fig.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.17, hspace=0.42, wspace=0.22)
legend_handles, legend_handler_map = sphere_legend_handles(families, family_colors, max_lighten=0.32)
fig.legend(handles=legend_handles, handler_map=legend_handler_map, fontsize=8, ncol=3,
          loc="lower center", bbox_to_anchor=(0.5, 0.005), framealpha=0.9, columnspacing=1.4, handletextpad=0.6)
fig.savefig(FIG / "representation_pca_tsne_umap.png", dpi=200)
plt.close(fig)
print("  wrote figures/representation_pca_tsne_umap.png")

print("=" * 70); print("8. LEARNING CURVE (single curve -> black)"); print("=" * 70)
lc_df = pd.read_csv(MODELS / "learning_curve.csv")
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.errorbar(lc_df["train_fraction"] * 100, lc_df["R2_mean"], yerr=lc_df["R2_std"], marker="o", color=BLACK)
ax.set_xlabel("Training-set fraction used (%)"); ax.set_ylabel(f"Held-out {R2}")
ax.set_title("Learning curve")
savefig(fig, "learning_curve.png")
write_md_table(lc_df, "Learning curve (sample-size scaling)", "table_learning_curve.md")

print("=" * 70); print("9. PARETO FRONTIER (distinct colors + legend, no text labels)"); print("=" * 70)
pareto_df = pd.read_csv(MODELS / "pareto_complexity_timing.csv")
fig, ax = plt.subplots(figsize=(8, 6.5))

ymin, ymax = pareto_df["R2"].min() - 0.07, pareto_df["R2"].max() + 0.03
xmin, xmax = pareto_df["train_time_s"].min() * 0.6, pareto_df["train_time_s"].max() * 1.6

# The achievable accuracy-vs-cost region: for any given training-time
# budget, the frontier gives the best R2 actually reached by any of the
# 23 model families at or below that cost. Drawn as a genuine shaded 2D
# region (a step boundary, not a smooth interpolation between models that
# don't actually exist in between), matching the convention used for
# paper 32's own Pareto-frontier figure.
frontier = pareto_df[pareto_df["is_pareto_optimal"]].sort_values("train_time_s")
fx = np.concatenate([[xmin], frontier["train_time_s"].values, [xmax]])
fy = np.concatenate([[frontier["R2"].values[0]], frontier["R2"].values, [frontier["R2"].values[-1]]])
ax.fill_between(fx, ymin, fy, step="post", color="#9ecae1", alpha=0.35, zorder=1,
                label="Achievable region (Pareto frontier)")
ax.step(fx, fy, where="post", color="#2166ac", lw=2.0, zorder=2)

for i, (_, row) in enumerate(pareto_df.iterrows()):
    marker = "*" if row["is_pareto_optimal"] else "o"
    size = 160 if row["is_pareto_optimal"] else 70
    ax.scatter(row["train_time_s"], row["R2"], color=PALETTE[i % len(PALETTE)], marker=marker, s=size,
              edgecolor="k", linewidth=0.4, zorder=3, label=clean_value(row["model"]))
ax.set_xscale("log")
ax.set_xlabel("Training time (seconds, log scale)"); ax.set_ylabel(f"Held-out {R2}")
ax.set_title("Pareto frontier: accuracy versus training cost\n(star = Pareto-optimal)")
ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
ax.legend(fontsize=7, ncol=2, loc="lower right", framealpha=0.9)
savefig(fig, "pareto_frontier.png")
write_md_table(pareto_df.sort_values("R2", ascending=False), "Computational complexity and Pareto frontier", "table_pareto_complexity.md")

print("=" * 70); print("10. SENSITIVITY ANALYSIS -- gradients + Sobol, 2 panels"); print("=" * 70)
grad_df = pd.read_csv(MODELS / "sensitivity_local_gradients.csv").sort_values("mean_abs_local_gradient", ascending=False).head(10)
sobol_df = pd.read_csv(MODELS / "sensitivity_sobol_approx.csv").sort_values("ST_total_order", ascending=False).head(10)
fig, axes = make_grid(2, panel_size=(6, 5.5))
axes[0].barh([clean_label(f) for f in grad_df["feature"]][::-1], grad_df["mean_abs_local_gradient"][::-1], color=PALETTE[0])
axes[0].set_xlabel("Mean absolute local gradient"); axes[0].set_title("Local sensitivity (gradients)")
axes[1].barh([clean_label(f) for f in sobol_df["feature"]][::-1], sobol_df["ST_total_order"][::-1], color=PALETTE[2])
axes[1].set_xlabel("Sobol total-order index (approx.)"); axes[1].set_title("Global sensitivity (Sobol)")
savefig(fig, "sensitivity_gradients_sobol.png")
write_md_table(grad_df, "Local gradient sensitivity (top 10)", "table_sensitivity_gradients.md")
write_md_table(sobol_df, "Global Sobol-style sensitivity (top 10, resampling approximation)", "table_sensitivity_sobol.md")

print("=" * 70); print("11. ELASTICITY (input perturbation, multi-curve)"); print("=" * 70)
elast_df = pd.read_csv(MODELS / "sensitivity_elasticity.csv")
fig, ax = plt.subplots(figsize=(6.5, 5.5))
for i, (feat, g) in enumerate(elast_df.groupby("feature")):
    g = g.sort_values("input_pct_change")
    ax.plot(g["input_pct_change"], g["mean_pct_change_in_permeability"], marker="o", color=PALETTE[i], label=clean_label(feat))
ax.axhline(0, color="gray", linewidth=0.7); ax.axvline(0, color="gray", linewidth=0.7)
ax.set_xlabel("Input perturbation (%)"); ax.set_ylabel("Mean change in permeability (%)")
ax.set_title("Elasticity of permeability to key PALS inputs")
ax.legend(fontsize=8)
savefig(fig, "sensitivity_elasticity.png")
write_md_table(elast_df, "Elasticity (input perturbation analysis)", "table_elasticity.md")

print("=" * 70); print("12. ABLATION -- feature groups + loss terms (table only, no figure)"); print("=" * 70)
# Report ablation results as tables only, not a bar-chart figure -- a
# handful of categories each, so a sorted table conveys the same ranking
# with exact numbers and no visual loss.
abl_feat = pd.read_csv(MODELS / "ablation_feature_groups.csv").sort_values("R2", ascending=False)
abl_loss = pd.read_csv(MODELS / "ablation_loss_terms.csv").sort_values("R2", ascending=False)
write_md_table(abl_feat, "Feature-group ablation", "table_ablation_features.md")
write_md_table(abl_loss, "Loss-function ablation", "table_ablation_loss.md")

print("=" * 70); print("13. HYPERPARAMETER SWEEPS -- 2 heatmap panels"); print("=" * 70)
hp_cb = pd.read_csv(MODELS / "hyperparameter_sweep_catboost.csv")
hp_ann = pd.read_csv(MODELS / "hyperparameter_sweep_ann_architecture.csv")
pivot_cb = hp_cb.pivot(index="depth", columns="n_estimators", values="R2")
pivot_ann = hp_ann.pivot(index="depth", columns="width", values="R2")
fig, axes = make_grid(2, panel_size=(5.5, 5))
for ax, pivot, title, xlab, ylab in [
    (axes[0], pivot_cb, "CatBoost depth and estimator sweep", "Number of estimators", "Tree depth"),
    (axes[1], pivot_ann, "ANN width and depth sweep", "Hidden width", "Network depth")]:
    im = ax.imshow(pivot.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(pivot.columns))); ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index))); ax.set_yticklabels(pivot.index)
    ax.set_xlabel(xlab); ax.set_ylabel(ylab); ax.set_title(title)
    for (i, j), v in np.ndenumerate(pivot.values):
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(im, ax=ax, label=R2, fraction=0.046)
savefig(fig, "hyperparameter_sweeps.png")
write_md_table(hp_cb, "CatBoost hyperparameter sweep", "table_hyperparameter_catboost.md")
write_md_table(hp_ann, "ANN architecture sweep", "table_hyperparameter_ann.md")

print("=" * 70); print("14. OOD CROSS-FAMILY TRANSFER (heatmap, diverging colormap)"); print("=" * 70)
ood_df = pd.read_csv(MODELS / "ood_crossfamily_transfer.csv")
ood_df["test_family_clean"] = ood_df["test_family"].str.replace("_(IN-FAMILY-CV-BASELINE)", " (in-family)", regex=False)
pivot_ood = ood_df.pivot_table(index="train_family", columns="test_family_clean", values="R2_transfer", aggfunc="first")
fig, ax = plt.subplots(figsize=(8, 6))
vmax = max(abs(pivot_ood.min().min()), abs(pivot_ood.max().max()))
im = ax.imshow(pivot_ood.values, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
ax.set_xticks(range(len(pivot_ood.columns))); ax.set_xticklabels(pivot_ood.columns, rotation=30, ha="right", fontsize=8)
ax.set_yticks(range(len(pivot_ood.index))); ax.set_yticklabels(pivot_ood.index)
ax.set_xlabel("Test family"); ax.set_ylabel("Train family")
ax.set_title(f"Cross-family transfer ({R2})")
for (i, j), v in np.ndenumerate(pivot_ood.values):
    if not np.isnan(v):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                color="white" if abs(v) > vmax * 0.5 else "black")
fig.colorbar(im, ax=ax, label=R2, fraction=0.046)
savefig(fig, "ood_crossfamily_transfer.png")
write_md_table(ood_df.drop(columns=["test_family_clean"]), "OOD cross-family transfer", "table_ood_transfer.md")

print("=" * 70); print("15. ROBUSTNESS TO NOISE (single curve -> black)"); print("=" * 70)
rob_df = pd.read_csv(MODELS / "robustness_noise_stress_test.csv")
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.plot(rob_df["noise_level_relative_std"] * 100, rob_df["R2"], marker="o", color=BLACK)
ax.set_xlabel("Injected relative noise on PALS features (%)"); ax.set_ylabel(f"Held-out {R2}")
ax.set_title("Robustness to measurement noise")
savefig(fig, "robustness_noise_stress_test.png")
write_md_table(rob_df, "Robustness to noise stress test", "table_robustness.md")

print("=" * 70); print("16. BIAS-VARIANCE DECOMPOSITION (single bar panel)"); print("=" * 70)
bv = json.loads((MODELS / "bias_variance_decomposition.json").read_text())
fig, ax = plt.subplots(figsize=(5.5, 5.5))
labels = ["Bias squared", "Variance", "Irreducible noise (estimate)"]
vals = [bv["bias_squared"], bv["variance"], bv["estimated_irreducible_noise"]]
ax.bar(labels, vals, color=[PALETTE[0], PALETTE[1], PALETTE[2]])
ax.set_ylabel("Contribution to mean squared error")
ax.set_title(f"Bias-variance decomposition ({bv['n_bootstrap']} bootstrap refits)")
plt.xticks(rotation=15, ha="right")
savefig(fig, "bias_variance_decomposition.png")
write_md_table(pd.DataFrame([bv]), "Bias-variance decomposition", "table_bias_variance.md")

print("=" * 70); print("17. FFV METHOD BIAS (table only, no figure)"); print("=" * 70)
# Table only, same rationale as the ablation figures -- a handful of
# categories (FFV methods), a sorted table conveys the ranking with exact
# numbers with no visual loss.
ffv_df = pd.read_csv(MODELS / "ffv_method_bias_analysis.csv").sort_values("R2", ascending=False)
write_md_table(ffv_df, "Free-volume method bias analysis", "table_ffv_method_bias.md")

print("=" * 70); print("18. SUBGROUP / SLICE ANALYSIS (2x2 panels)"); print("=" * 70)
slice_df = pd.read_csv(MODELS / "subgroup_slice_analysis.csv")
slice_types = slice_df["slice_type"].unique().tolist()
fig, axes = make_grid(len(slice_types), panel_size=(5.5, 5))
for ax, st in zip(axes, slice_types):
    g = slice_df[slice_df["slice_type"] == st].sort_values("R2", ascending=False)
    ax.bar([clean_value(v) for v in g["slice_value"]], g["R2"], color=PALETTE[0])
    ax.set_ylabel(R2); ax.set_title(clean_label(st))
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", fontsize=8)
savefig(fig, "subgroup_slice_analysis.png")
write_md_table(slice_df, "Subgroup / slice analysis", "table_subgroup_slice.md")

print("=" * 70); print("19. PER-GAS BREAKDOWN (2 panels: log10 and Barrer)"); print("=" * 70)
gas_df = pd.read_csv(MODELS / "per_gas_breakdown.csv")
fig, axes = make_grid(2, panel_size=(6, 5.5))
for ax, col, title in zip(axes, ["R2_log10", "R2_barrer"], [f"{LOG10} scale", "Barrer scale"]):
    gases = sorted(gas_df["gas"].unique())
    width = 0.25
    models_here = gas_df["model"].unique()
    xpos = np.arange(len(gases))
    for i, m in enumerate(models_here):
        g = gas_df[gas_df["model"] == m].set_index("gas").reindex(gases)
        ax.bar(xpos + i * width, g[col], width=width, color=PALETTE[i], label=clean_value(m))
    ax.set_xticks(xpos + width); ax.set_xticklabels([gas_label(g) for g in gases])
    ax.set_ylabel(R2); ax.set_title(f"Per-gas performance ({title})")
axes[0].legend(fontsize=7)
savefig(fig, "per_gas_breakdown.png")
write_md_table(gas_df, "Per-gas performance breakdown", "table_per_gas_breakdown.md")

print("=" * 70); print("20. ERROR / FAILURE-MODE ANALYSIS (residual histogram)"); print("=" * 70)
worst_df = pd.read_csv(MODELS / "worst_predictions_top20.csv")
oof_resid = (oof["y_true_log10"] - oof[log10_df.iloc[0]["model"]]).dropna()
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.hist(oof_resid, bins=25, color=BLACK, alpha=0.8)
ax.axvline(0, color=PALETTE[1], linestyle="--")
ax.set_xlabel(f"Residual ({LOG10} Barrer, actual minus predicted)"); ax.set_ylabel("Count")
ax.set_title(f"Residual distribution ({clean_value(log10_df.iloc[0]['model'])}, out of fold)")
savefig(fig, "error_residual_histogram.png")
write_md_table(worst_df, "Worst 20 predictions (failure-mode inspection)", "table_worst_predictions.md")

print("=" * 70); print("21. DATA LEAKAGE / CONFOUNDER CHECK (table only, no figure)"); print("=" * 70)
# Table only -- a sorted table conveys the polymer-level vs. strict
# paper-level R2 comparison with no visual loss.
leak = json.loads((MODELS / "leakage_confounder_check.json").read_text())
write_md_table(pd.DataFrame([leak]), "Data-leakage / confounder check", "table_leakage_check.md")

print("=" * 70); print("22. BEST-MODEL BOOTSTRAP CONFIDENCE INTERVAL (point + error bar)"); print("=" * 70)
boot_ci = json.loads((MODELS / "bootstrap_best_model_ci.json").read_text())
fig, ax = plt.subplots(figsize=(5, 5.5))
point = boot_ci["R2_point"]; lo = boot_ci["R2_ci_lower"]; hi = boot_ci["R2_ci_upper"]
ax.errorbar([0], [point], yerr=[[point - lo], [hi - point]], fmt="o", color=BLACK,
           markersize=12, capsize=8, elinewidth=2, capthick=2)
ax.set_xlim(-1, 1); ax.set_xticks([])
ax.set_ylabel(R2)
ax.set_title(f"{clean_value(boot_ci['best_model'])}\nsource-level cluster-bootstrap 95% CI\n"
            f"({boot_ci['n_bootstrap']} resamples)", fontsize=10)
ax.annotate(f"{point:.3f}\n[{lo:.3f}, {hi:.3f}]", xy=(0, point), xytext=(0.25, point),
           fontsize=10, va="center")
savefig(fig, "best_model_bootstrap_ci.png")
write_md_table(pd.DataFrame([boot_ci]), "Best-model source-level cluster-bootstrap confidence interval",
              "table_bootstrap_ci.md")

print("=" * 70); print("23. WORST-PREDICTIONS BAR CHART (labeled failure-mode inspection)"); print("=" * 70)
worst20 = worst_df.copy().sort_values("abs_resid_log10", ascending=True).reset_index(drop=True)
raw_labels = [f"{clean_value(p)} / {gas_label(g)}" for p, g in zip(worst20["polymer_name"], worst20["gas"])]
# Disambiguate duplicate (polymer, gas) pairs -- e.g. the same polymer measured
# under two different atmospheres -- so no two distinct rows silently collapse
# onto one bar (matplotlib merges identical categorical y-tick labels).
seen = {}
labels = []
for lbl in raw_labels:
    seen[lbl] = seen.get(lbl, 0) + 1
    labels.append(lbl if seen[lbl] == 1 else f"{lbl} ({seen[lbl]})")
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(labels, worst20["abs_resid_log10"], color=PALETTE[1])
ax.set_xlabel(f"Absolute residual ({LOG10} Barrer)")
ax.set_title(f"20 worst predictions ({clean_value(log10_df.iloc[0]['model'])}, out of fold)")
savefig(fig, "worst_predictions_bar.png")

print("=" * 70); print("24. DATASET COMPOSITION OVERVIEW (table only, no figure)"); print("=" * 70)
# Table only -- a sorted table conveys the family/gas/source-count
# breakdown with no visual loss.
raw_df = pd.read_csv(BASE / "data" / "pals_permeability_MODELING_READY.csv", dtype=str, keep_default_na=False)
fam_counts = raw_df.groupby("polymer_family").agg(
    n_rows=("polymer_family", "size"),
    n_unique_polymers=("polymer_name", "nunique"),
    n_unique_sources=("source_doi", "nunique"),
).reset_index().sort_values("n_rows", ascending=False)
fam_counts["pct_of_total"] = (100 * fam_counts["n_rows"] / fam_counts["n_rows"].sum()).round(1)
gas_counts = raw_df.groupby("gas").size().reset_index(name="n_rows").sort_values("n_rows", ascending=False)
gas_counts["pct_of_total"] = (100 * gas_counts["n_rows"] / gas_counts["n_rows"].sum()).round(1)

fam_counts_disp = fam_counts.copy(); fam_counts_disp["polymer_family"] = fam_counts_disp["polymer_family"].map(clean_value)
gas_counts_disp = gas_counts.copy(); gas_counts_disp["gas"] = gas_counts_disp["gas"].map(gas_label)
write_md_table(fam_counts_disp, "Dataset composition by polymer family", "table_dataset_family_breakdown.md", float_fmt="{:.1f}")
write_md_table(gas_counts_disp, "Dataset composition by gas", "table_dataset_gas_breakdown.md", float_fmt="{:.1f}")

print("=" * 70); print("25. CROSS-MODEL FEATURE-IMPORTANCE AGREEMENT (heatmaps, 2 panels)"); print("=" * 70)
# Do different model families (tree boosting x2, tree bagging, neural
# network) agree on which features matter? Data from
# 09_cross_model_feature_agreement.py (run once beforehand; not retrained
# here).
rho_mat = pd.read_csv(MODELS / "cross_model_feature_agreement_matrix.csv", index_col=0)
jac_mat = pd.read_csv(MODELS / "cross_model_feature_agreement_jaccard_matrix.csv", index_col=0)
agree_df = pd.read_csv(MODELS / "cross_model_feature_agreement.csv")
top10_df = pd.read_csv(MODELS / "cross_model_top10_features.csv", index_col=0)
top10_df_disp = top10_df.apply(lambda col: col.map(clean_label))

fig, axes = make_grid(2, panel_size=(5.5, 5))
for ax, (mat, title, cmap) in zip(axes, [(rho_mat, r"Spearman $\rho$ of feature importance", "RdBu_r"),
                                         (jac_mat, "Top-10 feature Jaccard overlap", "Blues")]):
    im = ax.imshow(mat.values, cmap=cmap, vmin=-1 if "RdBu" in cmap else 0, vmax=1)
    ax.set_xticks(range(len(mat.columns))); ax.set_xticklabels(mat.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(mat.index))); ax.set_yticklabels(mat.index)
    for i in range(len(mat.index)):
        for j in range(len(mat.columns)):
            ax.text(j, i, f"{mat.values[i, j]:.2f}", ha="center", va="center",
                   color="white" if abs(mat.values[i, j]) > 0.6 else "black", fontsize=9)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
savefig(fig, "cross_model_feature_agreement.png")
write_md_table(agree_df, "Cross-model feature-importance agreement (pairwise)", "table_cross_model_feature_agreement.md")
write_md_table(top10_df_disp.reset_index().rename(columns={"index": "Rank"}),
              "Top-10 features by model (permutation importance)", "table_cross_model_top10_features.md", rename=False)

print("\nAll figures and tables regenerated.")
print(f"Total figures in {FIG}: {len(list(FIG.glob('*.png')))}")
print(f"Total tables in {TABLES}: {len(list(TABLES.glob('*.md')))}")
