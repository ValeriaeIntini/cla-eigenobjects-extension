"""Figures for the eigenface basis, reconstruction, and choice of k."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.eigenfaces import EigenfacesModel
from src.recognition import MODEL_VARIANTS


def plot_m2_eigenfaces(model: EigenfacesModel, image_shape: tuple[int, int], out_path: Path) -> None:
    h, w = image_shape
    n_eigenfaces = 6
    fig, axes = plt.subplots(1, n_eigenfaces + 1, figsize=(11.2, 2.2), layout="constrained")

    axes[0].imshow(model.mean_face_.reshape(h, w), cmap="gray")
    axes[0].set_title("Mean face", fontsize=9, pad=5)
    axes[0].axis("off")

    evr = model.explained_variance_ratio_
    for i, ax in enumerate(axes[1:]):
        ax.imshow(model.components_[:, i].reshape(h, w), cmap="gray")
        ax.set_title(f"EF {i + 1} ({evr[i] * 100:.1f}%)", fontsize=9, pad=5)
        ax.axis("off")

    fig.suptitle(f"M2: Mean Face and Top {n_eigenfaces} Eigenfaces (First CV Fold)", fontsize=12)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_m3_variance_and_reconstruction(
    model: EigenfacesModel,
    X_val: np.ndarray,
    image_shape: tuple[int, int],
    summary: dict,
    out_path: Path,
) -> None:
    h, w = image_shape
    k_values = summary["k_grid"]

    fig = plt.figure(figsize=(15.2, 7.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.38)
    top = outer[0].subgridspec(1, 3, wspace=0.30)
    bottom = outer[1].subgridspec(1, 6, wspace=0.14)

    # Top-left: singular values (log scale)
    ax1 = fig.add_subplot(top[0, 0])
    s = model.singular_values_
    nonzero = s > 1e-12 * s[0]
    ax1.semilogy(np.arange(1, np.sum(nonzero) + 1), s[nonzero], lw=1.8)
    ax1.set_title("Singular Value Spectrum")
    ax1.set_xlabel("Component index i")
    ax1.set_ylabel("Singular value (log scale)")
    ax1.grid(True, alpha=0.3)

    # Top-middle: cumulative explained variance
    ax2 = fig.add_subplot(top[0, 1])
    cum = model.cumulative_explained_variance_
    ks_all = np.arange(1, len(cum) + 1)
    ax2.plot(ks_all, cum * 100.0, lw=1.8)
    for thr, y_off in ((0.80, -8), (0.90, -8), (0.95, -9)):
        k_thr = summary["variance_thresholds"][f"{int(thr * 100)}pct"]
        ax2.axhline(thr * 100.0, ls="--", lw=0.9, color="gray", alpha=0.7)
        ax2.axvline(k_thr, ls=":", lw=0.9, color="gray", alpha=0.7)
        ax2.annotate(f"{int(thr*100)}% (k={k_thr})", xy=(k_thr, thr * 100.0),
                     xytext=(k_thr + 7, thr * 100.0 + y_off), fontsize=8)
    ax2.set_title("Cumulative Explained Variance (Train)")
    ax2.set_xlabel("Number of components k")
    ax2.set_ylabel("Explained variance (%)")
    ax2.set_ylim(0, 102)
    ax2.grid(True, alpha=0.3)

    # Top-right: relative reconstruction error (train vs val)
    ax3 = fig.add_subplot(top[0, 2])
    ax3.plot(k_values, summary["train_rel_frob_error"], marker="o", ms=4, lw=1.8, label="Train (centered)")
    ax3.plot(k_values, summary["val_rel_frob_error"], marker="s", ms=4, lw=1.8, label="Validation (centered)")
    ax3.set_title("Relative Frobenius Reconstruction Error")
    ax3.set_xlabel("Number of components k")
    ax3.set_ylabel("Relative Frobenius error")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # Bottom row: visual reconstruction of one held-out validation face
    sample_face = X_val[0:1]
    rec_ks = [5, 15, 30, 60, 120]
    rec_ks = [k for k in rec_ks if k <= model.max_rank]

    ax_orig = fig.add_subplot(bottom[0, 0])
    ax_orig.imshow(sample_face.reshape(h, w), cmap="gray", vmin=0, vmax=1)
    ax_orig.set_title("Validation photo", fontsize=9)
    ax_orig.axis("off")

    for col_idx, k_rec in enumerate(rec_ks[:5], start=1):
        rec = model.reconstruct(sample_face, k=k_rec)
        ax_r = fig.add_subplot(bottom[0, col_idx])
        ax_r.imshow(np.clip(rec.reshape(h, w), 0, 1), cmap="gray", vmin=0, vmax=1)
        ax_r.set_title(f"k={k_rec}", fontsize=9)
        ax_r.axis("off")

    fig.suptitle("M3: Spectral Decay, Explained Variance, and Reconstruction Quality", fontsize=12, y=0.98)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_m4_accuracy(
    k_grid: list[int],
    cv_scores: dict[str, np.ndarray],
    pixel_scores: np.ndarray,
    selected: dict,
    variance_rules: dict,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for name, (label, _) in MODEL_VARIANTS.items():
        scores = cv_scores[name].mean(axis=0) * 100
        k = selected[name]["k_star"]
        ax.plot(k_grid, scores, marker="o", ms=4, lw=1.8, label=f"{label} (k={k})")

    pixel_mean = pixel_scores.mean() * 100
    ax.axhline(pixel_mean, color="black", ls="--", lw=1.3,
               label=f"Pixel-space 1-NN Euclidean ({pixel_mean:.1f}%)")

    for threshold in (80, 90, 95):
        k = variance_rules[f"var_{threshold}pct"]["k"]
        if k <= max(k_grid):
            ax.axvline(k, color="gray", ls="-.", lw=0.9, alpha=0.6)
            ax.text(k + 1.5, 66, f"{threshold}% dev var\n(k={k})", fontsize=8, color="dimgray")

    ax.set_title(f"M4: {len(pixel_scores)}-Fold Stratified CV Accuracy (Development Photos)")
    ax.set_xlabel("Number of retained eigenfaces k")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_ylim(0, 102)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
