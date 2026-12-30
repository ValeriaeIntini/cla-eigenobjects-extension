"""M5: test the saved M4 models on clean, relit, and occluded Olivetti photos."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections.abc import Callable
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

from src.data import add_eye_occlusion, add_left_right_lighting, load_olivetti
from src.recognition import M4ModelBundle


def plot_m5_sensitivity(
    levels: list[float],
    lighting_scores: dict[str, list[float]],
    occlusion_scores: dict[str, list[float]],
    bundle: M4ModelBundle,
    out_path: Path,
) -> None:
    """Compare the saved systems on the same held-out test photos."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    experiments = (
        (lighting_scores, "Lighting Ramp", "Lighting strength"),
        (
            occlusion_scores,
            "Eye-Band Occlusion",
            "Eye-band height fraction",
        ),
    )
    for ax, (scores, title, xlabel) in zip(axes, experiments):
        # Keep the model order and default colors consistent with the M4 plot.
        for name, model in bundle.models.items():
            ax.plot(
                levels,
                np.asarray(scores[name]) * 100.0,
                marker="o",
                ms=4,
                lw=1.8,
                label=f"{model.label} (k*={model.k})",
            )
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_xticks(levels)
        ax.set_ylim(0, 102)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Test accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8.5)
    fig.suptitle(
        f"M5: Robustness of CV-Selected Models (Single Test Split, Seed={bundle.seed})",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def evaluate_models(bundle: M4ModelBundle, X_query: np.ndarray) -> dict[str, float]:
    return {
        name: model.score(bundle.eigenfaces, X_query, bundle.y_test)
        for name, model in bundle.models.items()
    }


def sweep_perturbation(
    bundle: M4ModelBundle,
    image_shape: tuple[int, int],
    levels: list[float],
    perturb: Callable[[np.ndarray, tuple[int, int], float], np.ndarray],
    clean_scores: dict[str, float],
) -> dict[str, list[float]]:
    """Use the clean scores at zero, then score each positive perturbation level."""
    scores = {name: [score] for name, score in clean_scores.items()}
    for level in levels[1:]:
        perturbed = perturb(bundle.X_test, image_shape, level)
        for name, score in evaluate_models(bundle, perturbed).items():
            scores[name].append(score)
    return scores


def plot_perturbation_previews(
    face: np.ndarray,
    image_shape: tuple[int, int],
    image_index: int,
    levels: list[float],
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(12, 3.8), layout="constrained")
    grid = fig.add_gridspec(2, len(levels))

    def show_face(ax, pixels: np.ndarray, title: str) -> None:
        ax.imshow(pixels.reshape(image_shape), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    show_face(fig.add_subplot(grid[:, 0]), face, "Clean")
    for row, (label, perturb) in enumerate((
        ("Lighting", add_left_right_lighting),
        ("Eye occlusion", add_eye_occlusion),
    )):
        for column, level in enumerate(levels[1:], start=1):
            title = f"{label}\n{level:.1f}" if column == 1 else f"\n{level:.1f}"
            show_face(fig.add_subplot(grid[row, column]), perturb(face, image_shape, level), title)

    fig.suptitle(f"M5: Perturbations of Olivetti photo {image_index}")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image-index",
        type=int,
        default=0,
        help="Zero-based index in the full Olivetti dataset for the preview montage (default: 0).",
    )
    args = parser.parse_args()
    try:
        bundle = M4ModelBundle.load(MODEL_PATH)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    dataset = load_olivetti()
    if bundle.dataset_name != dataset.name:
        parser.error("The saved model bundle must use the Olivetti dataset.")
    if not 0 <= args.image_index < dataset.n_samples:
        parser.error(f"--image-index must be between 0 and {dataset.n_samples - 1}.")

    levels = [i / 10 for i in range(8)]
    clean_scores = evaluate_models(bundle, bundle.X_test)
    lighting_scores = sweep_perturbation(
        bundle, dataset.image_shape, levels, add_left_right_lighting, clean_scores
    )
    occlusion_scores = sweep_perturbation(
        bundle, dataset.image_shape, levels, add_eye_occlusion, clean_scores
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_path = FIG_DIR / "m5_accuracy_vs_perturbation.png"
    preview_path = FIG_DIR / "m5_perturbations.png"
    plot_m5_sensitivity(levels, lighting_scores, occlusion_scores, bundle, plot_path)
    plot_perturbation_previews(
        dataset.X[args.image_index : args.image_index + 1], dataset.image_shape,
        args.image_index, levels, preview_path,
    )

    results = {
        "dataset": bundle.dataset_name,
        "seed": bundle.seed,
        "evaluation_set": "M4 held-out test set",
        "n_train": bundle.eigenfaces.n_train_,
        "n_test": len(bundle.y_test),
        "model_source": str(MODEL_PATH.relative_to(ROOT)),
        "models": {
            name: {**model.settings(), "clean_test_accuracy": clean_scores[name]}
            for name, model in bundle.models.items()
        },
        "lighting": {"strengths": levels, "test_accuracy": lighting_scores},
        "eye_occlusion": {"fractions": levels, "test_accuracy": occlusion_scores},
    }
    result_path = RESULTS_DIR / "m5_olivetti_robustness.json"
    result_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Evaluated {len(bundle.y_test)} test photos with {len(bundle.models)} saved models.")
    print(f"Saved {result_path}, {plot_path}, and {preview_path}.")


if __name__ == "__main__":
    main()
