"""Run M1–M4 on Olivetti: split, inspect eigenfaces, choose k, and test."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import scipy
import sklearn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classifiers import NearestNeighborClassifier
#download of the dataste
from src.data import SplitData, iter_stratified_cv, load_olivetti, make_stratified_split
from src.eigenfaces import EigenfacesModel
from src.eigenfaces_plots import plot_m2_eigenfaces, plot_m3_variance_and_reconstruction, plot_m4_accuracy
from src.recognition import MODEL_VARIANTS, FittedRecognizer, M4ModelBundle
from src.solver_benchmark import benchmark_solvers, run_gram_conditioning_sweep

# Suppress spurious macOS Accelerate warnings from valid matrix products.
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul.*")

FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
SEED = 42
N_SPLITS = 4
K_RECONSTRUCTION = [1, 3, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 120, 150, 200]
K_CLASSIFICATION = [2, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150]
VARIANCE_THRESHOLDS = (0.80, 0.90, 0.95, 0.99)

#how well we can reconstruct a face using only k retained principal components 
def measure_reconstruction(
    model: EigenfacesModel, X_train: np.ndarray, X_val: np.ndarray, k_grid: list[int]
) -> dict:
    k_values = [k for k in k_grid if k < model.max_rank]
    train_errors = [model.relative_reconstruction_error(X_train, k) for k in k_values]
    val_errors = [model.relative_reconstruction_error(X_val, k) for k in k_values]
    return {
        "k_grid": k_values,
        "train_rel_frob_error": [round(e, 5) for e in train_errors],
        "val_rel_frob_error": [round(e, 5) for e in val_errors],
        "variance_thresholds": {
            f"{int(threshold * 100)}pct": model.k_for_variance(threshold)
            for threshold in VARIANCE_THRESHOLDS
        },
    }


#determine how classification accuracy changes with the number of retained principal components,
#using four fold cross validation 
def cross_validate(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    first_basis: EigenfacesModel,
    k_grid: list[int],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Score each k on the development folds, sharing the basis and projections."""
    scores = {name: np.empty((len(folds), len(k_grid))) for name in MODEL_VARIANTS}
    pixel_scores = np.empty(len(folds))
    projection_size = max(k_grid) + max(drop for _, drop in MODEL_VARIANTS.values())

    for fold, (train, val) in enumerate(folds):
        X_train, y_train = X_dev[train], y_dev[train]
        X_val, y_val = X_dev[val], y_dev[val]
        pixel_scores[fold] = NearestNeighborClassifier().fit(X_train, y_train).score(X_val, y_val)

        basis = first_basis if fold == 0 else EigenfacesModel().fit(X_train)
        if projection_size > min(basis.max_rank, len(train) - 1):
            raise ValueError(f"The k grid exceeds the available rank in CV fold {fold + 1}.")
        Z_train = basis.project(X_train, k=projection_size)
        Z_val = basis.project(X_val, k=projection_size)

        for name, (_, drop_first) in MODEL_VARIANTS.items():
            for i, k in enumerate(k_grid):
                columns = slice(drop_first, drop_first + k)
                classifier = NearestNeighborClassifier().fit(Z_train[:, columns], y_train)
                scores[name][fold, i] = classifier.score(Z_val[:, columns], y_val)

    return scores, pixel_scores


def select_k(k_grid: list[int], cv_scores: dict[str, np.ndarray]) -> dict:
    selected = {}
    for name, scores in cv_scores.items():
        means = scores.mean(axis=0)
        tied = np.flatnonzero(np.isclose(means, means.max(), rtol=0, atol=1e-12))
        best = min(tied, key=k_grid.__getitem__)
        selected[name] = {
            "k_star": k_grid[best],
            "cv_mean_acc": round(float(means[best]), 4),
            "cv_std_acc": round(float(scores[:, best].std()), 4),
        }
    return selected

#how well our selected model generalize to unseen images?
def evaluate_final_models(
    split: SplitData, selected: dict, dataset_name: str
) -> tuple[dict, M4ModelBundle]:
    """Refit on all development photos and score the reserved test photos."""
    basis = EigenfacesModel().fit(split.X_dev)
    pixel = NearestNeighborClassifier().fit(split.X_dev, split.y_dev)
    test_results = {"pixel_1nn_euclidean": round(pixel.score(split.X_test, split.y_test), 4)}

    # Fix these ranks from development data, then evaluate them on the same test set.
    variance_rules = {}
    for threshold in VARIANCE_THRESHOLDS:
        k = basis.k_for_variance(threshold)
        model = FittedRecognizer.fit(basis, split.X_dev, split.y_dev, label="Variance rule", k=k)
        variance_rules[f"var_{int(threshold * 100)}pct"] = {
            "k": k,
            "test_acc": round(model.score(basis, split.X_test, split.y_test), 4),
        }
    test_results["variance_rules_euclidean_1nn"] = variance_rules

    models = {}
    cv_selected_test = {}
    for name, (label, drop_first) in MODEL_VARIANTS.items():
        k = selected[name]["k_star"]
        model = FittedRecognizer.fit(
            basis, split.X_dev, split.y_dev, label=label, k=k, drop_first=drop_first
        )
        models[name] = model
        cv_selected_test[name] = {
            "k_star": k,
            "cv_mean_acc": selected[name]["cv_mean_acc"],
            "test_acc": round(model.score(basis, split.X_test, split.y_test), 4),
        }
    test_results["cv_selected_models"] = cv_selected_test

    bundle = M4ModelBundle(dataset_name, split.seed, basis, models, split.X_test, split.y_test)
    return test_results, bundle


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # M1: Reserve the test photos and build the development folds.
    dataset = load_olivetti()
    split = make_stratified_split(dataset, seed=SEED)
    folds = list(iter_stratified_cv(split.X_dev, split.y_dev, n_splits=N_SPLITS, seed=split.seed))
    first_train, first_val = folds[0]
    X_train, X_val = split.X_dev[first_train], split.X_dev[first_val]
    print(f"{dataset.name}: {len(split.y_dev)} development photos, {len(split.y_test)} test photos.")

    # M2–M3: Inspect the basis and reconstruction on the first development fold.
    first_basis, solver_bench = benchmark_solvers(X_train)
    plot_m2_eigenfaces(first_basis, dataset.image_shape, FIG_DIR / "m2_mean_and_eigenfaces.png")
    m3_summary = measure_reconstruction(first_basis, X_train, X_val, K_RECONSTRUCTION)
    plot_m3_variance_and_reconstruction(
        first_basis, X_val, dataset.image_shape, m3_summary,
        FIG_DIR / "m3_variance_and_reconstruction.png",
    )

    # M4: Select k on development photos, then refit and evaluate once on clean test photos.
    cv_scores, pixel_scores = cross_validate(split.X_dev, split.y_dev, folds, first_basis, K_CLASSIFICATION)
    selected = select_k(K_CLASSIFICATION, cv_scores)
    test_results, bundle = evaluate_final_models(split, selected, dataset.name)
    plot_m4_accuracy(
        K_CLASSIFICATION, cv_scores, pixel_scores, selected,
        test_results["variance_rules_euclidean_1nn"], FIG_DIR / "m4_accuracy_vs_k.png",
    )

    model_path = RESULTS_DIR / "m4_olivetti_models.pkl"
    bundle.save(model_path)
    summary = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "seed": split.seed,
        },
        "dataset": {
            "name": dataset.name,
            "n_samples": dataset.n_samples,
            "n_features": dataset.n_features,
            "image_shape": list(dataset.image_shape),
            "n_subjects": dataset.n_subjects,
            "preprocessing": dataset.preprocessing,
            "split_sizes": {
                "dev_total": len(split.y_dev),
                "test": len(split.y_test),
                "first_fold_train": len(first_train),
                "first_fold_val": len(first_val),
            },
        },
        "m2_solver_benchmark": solver_bench,
        "m3_variance_and_reconstruction": m3_summary,
        "m4_classification": {
            "n_cv_splits": len(folds),
            "k_grid": K_CLASSIFICATION,
            "cv_baselines": {
                "pixel_1nn_euclidean": {
                    "mean": round(float(pixel_scores.mean()), 4),
                    "std": round(float(pixel_scores.std()), 4),
                },
            },
            "cv_best_k": selected,
            "final_test_evaluation": test_results,
        },
    }
    summary_path = RESULTS_DIR / "m1_m4_olivetti_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Numerical difficult case: ill-conditioning sweep comparing direct vs. Gram SVD.
    cond_sweep = run_gram_conditioning_sweep(seed=split.seed)
    cond_path = RESULTS_DIR / "gram_conditioning_sweep.json"
    cond_path.write_text(json.dumps(cond_sweep, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"Pixel-space 1-NN: {test_results['pixel_1nn_euclidean']:.2%} test accuracy.")
    for name, model in bundle.models.items():
        accuracy = test_results["cv_selected_models"][name]["test_acc"]
        print(f"{model.label} (k={model.k}): {accuracy:.2%} test accuracy.")
    print(f"Saved {summary_path}, {cond_path}, and {model_path}.")


if __name__ == "__main__":
    main()
