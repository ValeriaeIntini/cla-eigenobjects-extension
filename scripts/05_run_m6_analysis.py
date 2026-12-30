"""
M6 runner: Misclassification gallery, systematic eigenface interpretation, and
matched-k repeated-CV ablation on Olivetti Faces.

Run scripts/02_run_m1_to_m4.py first to build results/m4_olivetti_models.pkl.

Outputs:
  - results/m6_olivetti_analysis.json
  - figures/m6_misclassifications.png
  - figures/m6_misclassification_report.png
  - figures/m6_component_interpretation.png
  - figures/m6_matched_k_ablation.png
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings(
    "ignore", category=RuntimeWarning, message=".*encountered in matmul.*"
)

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
MODEL_PATH = RESULTS_DIR / "m4_olivetti_models.pkl"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_olivetti, make_stratified_split
from src.m6_analysis import (
    analyze_misclassifications,
    compute_component_diagnostics,
    run_matched_k_ablation,
)
from src.recognition import M4ModelBundle


def plot_misclassification_gallery(
    mis_results: dict,
    X_dev: np.ndarray,
    X_test: np.ndarray,
    image_shape: tuple[int, int],
    test_indices: list[int],
    out_path: Path,
) -> None:
    """Show both predictions and a closest true-subject photo for each query."""
    if not test_indices:
        return

    standard = mis_results["per_model_clean"]["pca_1nn_euclidean"]
    drop_three = mis_results["per_model_clean"]["pca_1nn_drop3"]
    standard_errors = {case["test_index"]: case for case in standard["cases"]}
    drop_three_errors = {case["test_index"]: case for case in drop_three["cases"]}

    n_rows = len(test_indices)
    figure_size = (7.2, 2.6) if n_rows == 1 else (9.6, 2.3 * n_rows + 0.6)
    fig, axes = plt.subplots(
        n_rows, 4, figsize=figure_size, squeeze=False, layout="constrained"
    )
    col_headers = [
        "Held-out query",
        f"Standard PCA (k={standard['k']})",
        f"Drop first 3 PCs (k={drop_three['k']})",
        "Closest true match",
    ]
    for col, header in enumerate(col_headers):
        axes[0, col].set_title(header, fontsize=10, pad=8)

    for row, test_i in zip(axes, test_indices):
        standard_choice = standard["gallery_predictions"][str(test_i)]
        drop_three_choice = drop_three["gallery_predictions"][str(test_i)]
        if test_i in standard_errors:
            case = standard_errors[test_i]
            reference = "Standard PCA space"
        else:
            case = drop_three_errors[test_i]
            reference = "Drop-three PCA space"
        true_subject = case["true_subject"]
        panels = [(X_test[test_i], f"Test #{test_i}\nTrue subject S{true_subject:02d}")]
        for choice in (standard_choice, drop_three_choice):
            subject = choice["predicted_subject"]
            status = "Correct" if subject == true_subject else "Wrong"
            panels.append((
                X_dev[choice["pred_train_index"]],
                f"{status} · S{subject:02d}\nd = {choice['pred_distance']:.2f}",
            ))
        panels.append((
            X_dev[case["true_train_index"]],
            f"S{true_subject:02d} · d = {case['true_nearest_distance']:.2f}\n{reference}",
        ))

        for ax, (photo, caption) in zip(row, panels):
            ax.imshow(photo.reshape(image_shape), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
            ax.set_xlabel(caption, fontsize=9, labelpad=4)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

    title = "Clean held-out misclassification" if n_rows == 1 else "Clean held-out misclassifications"
    fig.suptitle(title, fontsize=12)
    fig.savefig(out_path, dpi=240 if n_rows == 1 else 160)
    plt.close(fig)


def plot_component_interpretation(comp_diag: dict, out_path: Path) -> None:
    """Two-panel diagnostic: (left) |r| with illumination proxies; (right) variance vs. identity eta^2."""
    comps = comp_diag["components"]
    pcs = [c["pc_index"] for c in comps]

    # Left panel: top 12 PCs correlation heatmap with 4 physical descriptors
    n_heat = min(12, len(comps))
    desc_keys = ["global_brightness", "lr_contrast", "tb_contrast", "intensity_std"]
    desc_labels = ["Global\nbrightness", "Left–right\ncontrast", "Top–bottom\ncontrast", "Intensity\nstd dev"]
    corr_mat = np.array(
        [[abs(comps[i]["correlations"][k]) for k in desc_keys] for i in range(n_heat)]
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.0, 1.35]})

    im = ax1.imshow(corr_mat, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    ax1.set_xticks(range(len(desc_keys)))
    ax1.set_xticklabels(desc_labels, fontsize=8.5)
    ax1.set_yticks(range(n_heat))
    ax1.set_yticklabels([f"PC {i + 1}" for i in range(n_heat)], fontsize=8.5)
    ax1.set_title("Absolute Correlation |r| with Image Proxies (Dev)")
    for r in range(n_heat):
        for c_idx in range(len(desc_keys)):
            val = corr_mat[r, c_idx]
            txt_col = "white" if val > 0.58 else "black"
            ax1.text(c_idx, r, f"{val:.2f}", ha="center", va="center", fontsize=8, color=txt_col)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("|Pearson r|", fontsize=8.5)

    # Right panel: Explained variance (%) vs Identity ANOVA eta^2 (%)
    evr_pct = [c["explained_variance_ratio"] * 100.0 for c in comps]
    eta_pct = [c["identity_eta_squared"] * 100.0 for c in comps]

    ax2_twin = ax2.twinx()
    bars = ax2.bar(pcs, evr_pct, color="#4C78A8", alpha=0.55, label="Explained total variance (%)")
    line = ax2_twin.plot(
        pcs, eta_pct, color="#D62728", marker="o", ms=5, lw=2.0,
        label="Identity variance share η² (%)",
    )
    ax2.axvspan(0.5, 3.5, color="#F58518", alpha=0.12, label="Top 3 PCs (~45% total variance)")

    ax2.set_title("Explained Variance vs. Subject Identity Discriminability")
    ax2.set_xlabel("Principal component index")
    ax2.set_ylabel("Explained total variance (%)", color="#2B547E")
    ax2_twin.set_ylabel("Between-subject variance share η² (%)", color="#B22222")
    ax2.set_xticks(pcs)
    ax2.set_ylim(0, max(evr_pct) * 1.18)
    ax2_twin.set_ylim(0, 105)
    ax2.grid(True, axis="y", alpha=0.25)

    handles1, labels1 = ax2.get_legend_handles_labels()
    handles2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(handles1 + handles2, labels1 + labels2, loc="upper right", fontsize=8.2)

    fig.suptitle(
        "M6: What Do the Leading Eigenfaces Capture? (Development Set, n=320)",
        fontsize=12,
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_matched_k_ablation(ablation: dict, out_path: Path) -> None:
    """Plot matched-k repeated-CV accuracy across drop_first for Clean, Lighting, and Occlusion."""
    drop_grid = ablation["drop_grid"]
    k_values = ablation["k_values"]
    cond_meta = [
        ("clean", "Clean validation faces", "#1F77B4", "o"),
        ("lighting", f"Lighting ramp (strength={ablation['lighting_strength']:.1f})", "#D62728", "s"),
        ("eye_occlusion", f"Eye occlusion (frac={ablation['occlusion_frac']:.1f})", "#2CA02C", "^"),
    ]

    fig, axes = plt.subplots(1, len(k_values), figsize=(11.8, 4.9), sharey=True)
    if len(k_values) == 1:
        axes = [axes]

    for ax, k in zip(axes, k_values):
        for cond_key, label, color, marker in cond_meta:
            entry = ablation["results"][cond_key][f"k_{k}"]
            means = np.asarray(entry["mean_accuracy"]) * 100.0
            stds = np.asarray(entry["std_accuracy"]) * 100.0
            ax.errorbar(
                drop_grid,
                means,
                yerr=stds,
                marker=marker,
                ms=5,
                lw=1.8,
                capsize=3.5,
                color=color,
                label=label,
            )
        ax.set_title(f"Matched rank k = {k} retained coordinates")
        ax.set_xlabel("Number of leading PCs dropped (drop_first)")
        ax.set_xticks(drop_grid)
        ax.set_ylim(0, 102)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Repeated CV validation accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5)
    fig.suptitle(
        f"M6: Matched-k Effect of Dropping Leading PCs ({len(ablation['cv_seeds'])} Repeats × {ablation['n_splits']}-Fold Dev CV)",
        fontsize=11.5,
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 0.94))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-components", type=int, default=20, help="Number of leading PCs to diagnose.")
    args = parser.parse_args()

    try:
        bundle = M4ModelBundle.load(MODEL_PATH)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    dataset = load_olivetti()
    split = make_stratified_split(dataset, seed=bundle.seed)
    if (
        bundle.dataset_name != dataset.name
        or not np.array_equal(split.X_test, bundle.X_test)
        or not np.array_equal(split.y_test, bundle.y_test)
    ):
        parser.error("Current Olivetti split does not match the saved M4 bundle.")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    comp_diag = compute_component_diagnostics(
        bundle.eigenfaces, split.X_dev, split.y_dev, dataset.image_shape, n_components=args.n_components
    )
    mis_results = analyze_misclassifications(bundle, split.X_dev, split.y_dev, dataset.image_shape)
    matched_k = run_matched_k_ablation(
        split.X_dev, split.y_dev, dataset.image_shape, k_values=(30, 40), drop_grid=(0, 1, 2, 3, 5)
    )

    ov = mis_results["clean_error_overlap"]
    ordered_errors = (
        ov["shared_error_test_indices"]
        + ov["standard_only_error_test_indices"]
        + ov["drop3_only_error_test_indices"]
    )
    report_example = (ov["standard_only_error_test_indices"] or ordered_errors)[:1]
    for indices, filename in (
        (ordered_errors, "m6_misclassifications.png"),
        (report_example, "m6_misclassification_report.png"),
    ):
        plot_misclassification_gallery(
            mis_results, split.X_dev, bundle.X_test, dataset.image_shape, indices, FIG_DIR / filename
        )
    plot_component_interpretation(comp_diag, FIG_DIR / "m6_component_interpretation.png")
    plot_matched_k_ablation(matched_k, FIG_DIR / "m6_matched_k_ablation.png")

    output = {
        "dataset": dataset.name,
        "seed": bundle.seed,
        "component_diagnostics": comp_diag,
        "misclassifications": mis_results,
        "matched_k_ablation": matched_k,
    }
    out_json = RESULTS_DIR / "m6_olivetti_analysis.json"
    out_json.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print("=== M6 Component Diagnostics (Top 6 PCs, Dev Set) ===")
    for c in comp_diag["components"][:6]:
        corrs = c["correlations"]
        print(
            f"  PC {c['pc_index']:2d}: var={c['explained_variance_ratio']*100:5.2f}%  "
            f"eta^2={c['identity_eta_squared']*100:5.1f}%  "
            f"r_bright={corrs['global_brightness']:+.2f}  "
            f"r_LR={corrs['lr_contrast']:+.2f}  r_TB={corrs['tb_contrast']:+.2f}"
        )
    print("\n=== M6 Clean Test Misclassifications ===")
    print(f"  Standard errors: {len(mis_results['per_model_clean']['pca_1nn_euclidean']['cases'])}/80")
    print(f"  Drop-3 errors:   {len(mis_results['per_model_clean']['pca_1nn_drop3']['cases'])}/80")
    print(f"  Shared: {ov['shared_error_test_indices']} | Std-only: {ov['standard_only_error_test_indices']} | Drop3-only: {ov['drop3_only_error_test_indices']}")
    lo = mis_results["lighting_030_overlap"]
    print(f"  Lighting (0.30): Standard={lo['standard_errors']} errs -> Drop-3={lo['drop3_errors']} errs (rescued {lo['rescued_by_drop3']}, broken {lo['broken_by_drop3']})")
    print("\n=== M6 Matched-k Repeated Dev CV (Lighting=0.30) ===")
    for k in matched_k["k_values"]:
        means = matched_k["results"]["lighting"][f"k_{k}"]["mean_accuracy"]
        pairs = ", ".join(f"drop={d}: {m*100:.1f}%" for d, m in zip(matched_k["drop_grid"], means))
        print(f"  k={k}: {pairs}")
    print(f"\nSaved {out_json} and the M6 figures.")


if __name__ == "__main__":
    main()
