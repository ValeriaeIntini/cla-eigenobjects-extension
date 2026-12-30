"""M5: development-set learning curves for the M4-selected configurations.

Keep M4's development/test split fixed. Within development data, repeat four-fold
stratified CV with different seeds and vary training photos per person from 2 to 6.
Subsets are nested within each fold and shared by both configurations.

Only the settings are reused from M4: PCA and classifiers are fitted from scratch
on every training subset. The final test set is never scored. Since k was already
selected on development data, these curves are descriptive development results,
not an independent estimate of final-test performance.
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

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
MODEL_PATH = RESULTS_DIR / "m4_olivetti_models.pkl"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import iter_stratified_cv, load_olivetti, make_stratified_split
from src.eigenfaces import EigenfacesModel
from src.recognition import FittedRecognizer, M4ModelBundle

# Match the other runners' handling of macOS Accelerate/NumPy matmul warnings.
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul.*")


def sample_training_pool(
    y_train: np.ndarray, samples_per_person: int, seed: int
) -> np.ndarray:
    """Return a matrix of randomized row indices, one row per subject."""
    if samples_per_person < 1:
        raise ValueError("samples_per_person must be positive.")

    rng = np.random.default_rng(seed)
    selected = []
    for subject in np.unique(y_train):
        subject_indices = np.flatnonzero(y_train == subject)
        if samples_per_person > len(subject_indices):
            raise ValueError(
                f"Subject {subject} has only {len(subject_indices)} training images; "
                f"cannot select {samples_per_person}."
            )
        selected.append(rng.permutation(subject_indices)[:samples_per_person])
    return np.asarray(selected, dtype=np.int64)


def run_training_count_experiment(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    models: dict[str, FittedRecognizer],
    training_counts: list[int],
    cv_seeds: list[int],
    n_splits: int = 4,
    verbose: bool = True,
) -> dict:
    """Refit on smaller training subsets and evaluate the unchanged fold validation set."""
    if not training_counts or any(count < 1 for count in training_counts):
        raise ValueError("Provide at least one positive training count.")
    if training_counts != sorted(set(training_counts)):
        raise ValueError("Training counts must be increasing and unique.")
    if not cv_seeds or any(seed < 0 for seed in cv_seeds) or len(set(cv_seeds)) != len(cv_seeds):
        raise ValueError("CV seeds must be non-negative, non-empty, and unique.")

    # Axes: CV repetition, fold, training count. Preserve raw scores for the report.
    score_shape = (len(cv_seeds), n_splits, len(training_counts))
    fold_scores = {name: np.zeros(score_shape) for name in models}
    fold_details = []

    for repeat_index, cv_seed in enumerate(cv_seeds):
        folds = iter_stratified_cv(X_dev, y_dev, n_splits=n_splits, seed=cv_seed)
        for fold_index, (train_indices, val_indices) in enumerate(folds):
            X_train_pool, y_train_pool = X_dev[train_indices], y_dev[train_indices]
            X_val, y_val = X_dev[val_indices], y_dev[val_indices]
            subset_seed = cv_seed * n_splits + fold_index
            fold_details.append({
                "cv_seed": cv_seed,
                "fold": fold_index + 1,
                "subset_seed": subset_seed,
                "n_training_pool": len(train_indices),
                "n_validation": len(val_indices),
            })
            if verbose:
                print(f"CV seed {cv_seed}, fold {fold_index + 1}/{n_splits}", flush=True)

            pool = sample_training_pool(y_train_pool, training_counts[-1], subset_seed)
            for count_index, count in enumerate(training_counts):
                selected = pool[:, :count].ravel()
                X_train, y_train = X_train_pool[selected], y_train_pool[selected]

                # Centering limits rank to n_train - 1. Reject unsupported fixed k
                # rather than silently using fewer components for smaller subsets.
                rank_limit = min(X_train.shape[0] - 1, X_train.shape[1])
                for model in models.values():
                    if model.drop_first + model.k > rank_limit:
                        raise ValueError(
                            f"{count} photos/person cannot support {model.label}: "
                            f"k={model.k}, drop_first={model.drop_first}, rank limit={rank_limit}."
                        )

                # Fit ONE new PCA basis on this subset, then share it across variants.
                eigenfaces = EigenfacesModel("direct_svd").fit(X_train)
                for name, model in models.items():
                    fitted = FittedRecognizer.fit(eigenfaces, X_train, y_train, **model.settings())
                    accuracy = fitted.score(eigenfaces, X_val, y_val)
                    fold_scores[name][repeat_index, fold_index, count_index] = accuracy

    return {
        "cv_seeds": cv_seeds,
        "n_splits": n_splits,
        "scores_per_training_count": len(cv_seeds) * n_splits,
        "training_counts": training_counts,
        "training_images_total": [count * len(np.unique(y_dev)) for count in training_counts],
        "score_axes": ["cv_seed", "fold", "training_count"],
        "std_definition": "Population SD across all seed/fold scores (ddof=0), not a confidence interval.",
        "folds": fold_details,
        "models": {
            name: {
                **model.settings(),
                "fold_accuracy": fold_scores[name].tolist(),
                "mean_accuracy": fold_scores[name].mean(axis=(0, 1)).tolist(),
                "std_accuracy": fold_scores[name].std(axis=(0, 1)).tolist(),
            }
            for name, model in models.items()
        },
    }


def plot_training_count_results(results: dict, out_path: Path) -> None:
    """Match M4's colors, markers, line widths, grid, and output resolution."""
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    counts = results["training_counts"]
    for model in results["models"].values():
        mean = np.asarray(model["mean_accuracy"]) * 100.0
        std = np.asarray(model["std_accuracy"]) * 100.0
        line, = ax.plot(
            counts, mean, marker="o", ms=4, lw=1.8,
            label=f"{model['label']} (fixed k={model['k']})",
        )
        ax.fill_between(
            counts, np.maximum(mean - std, 0), np.minimum(mean + std, 100),
            color=line.get_color(), alpha=0.12,
        )

    repeats = len(results["cv_seeds"])
    ax.set_title(
        f"M5: Training Sample Count ({repeats} Repeats, {results['n_splits']}-Fold CV, Dev Set Only)"
    )
    ax.set_xlabel("Training images per person")
    ax.set_ylabel("CV validation accuracy (%)")
    ax.set_xticks(counts)
    ax.margins(y=0.08)
    lower, upper = ax.get_ylim()
    ax.set_ylim(max(0, lower), min(100, upper))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.text(
        0.5, 0.02,
        "Lines: mean; shading: +/-1 SD across folds/repeats. Fixed M4-selected settings.",
        ha="center", fontsize=8, color="dimgray",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="M5: vary training photos per person using repeated CV.")
    parser.add_argument("--training-counts", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    parser.add_argument("--cv-seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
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
        parser.error("The current dataset/split does not match the saved Olivetti M4 bundle.")

    print(f"Fixed development/test split seed: {bundle.seed}")
    print(f"Using {len(split.y_dev)} development images; the {len(split.y_test)} test images are reserved.")
    print(f"Training counts: {args.training_counts}; four-fold CV seeds: {args.cv_seeds}")
    print("Reusing M4 settings only; refitting PCA and classifiers on every subset.")
    try:
        results = run_training_count_experiment(
            split.X_dev, split.y_dev, bundle.models, args.training_counts, args.cv_seeds
        )
    except ValueError as error:
        parser.error(str(error))

    results.update({
        "dataset": dataset.name,
        "split_seed": bundle.seed,
        "n_development": len(split.y_dev),
        "n_test_reserved": len(split.y_test),
        "model_settings_source": str(MODEL_PATH.relative_to(ROOT)),
        "evaluation_set": "Development-set CV validation folds; final test set not scored.",
        "interpretation": "Descriptive learning curve with fixed settings previously selected on development data.",
    })
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_path = FIG_DIR / "m5_accuracy_vs_training_count.png"
    result_path = RESULTS_DIR / "m5_olivetti_training_count.json"
    plot_training_count_results(results, plot_path)
    result_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print("\nMean validation accuracy +/- SD (percentage points):")
    for model in results["models"].values():
        print(f"  {model['label']} (fixed k={model['k']}):")
        for count, mean, std in zip(
            results["training_counts"], model["mean_accuracy"], model["std_accuracy"]
        ):
            print(f"    {count} photos/person: {mean * 100:.2f}% +/- {std * 100:.2f}")
    print(f"Saved learning curves to {plot_path}")
    print(f"Saved numerical results to {result_path}")


if __name__ == "__main__":
    main()
