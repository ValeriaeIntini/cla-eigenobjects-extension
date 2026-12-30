"""Check nested sampling, fold isolation, fresh fitting, and repeatability."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classifiers import NearestNeighborClassifier
from src.data import iter_stratified_cv
from src.eigenfaces import EigenfacesModel
from src.recognition import FittedRecognizer, MODEL_VARIANTS

spec = importlib.util.spec_from_file_location(
    "training_count", ROOT / "scripts" / "04_training_sample_count.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_nested_sampling() -> None:
    labels = np.repeat([3, 7, 11, 15], 6)
    pool = runner.sample_training_pool(labels, 6, seed=42)
    assert np.array_equal(pool, runner.sample_training_pool(labels, 6, seed=42))
    previous = set()
    for count in (2, 3, 4, 5, 6):
        selected = pool[:, :count].ravel()
        assert len(np.unique(selected)) == 4 * count
        assert np.all(np.unique(labels[selected], return_counts=True)[1] == count)
        assert previous.issubset(set(selected))
        assert np.array_equal(pool[:, :count], runner.sample_training_pool(labels, count, seed=42))
        previous = set(selected)
    assert not np.array_equal(
        pool,
        runner.sample_training_pool(labels, 6, seed=43),
    )
    with np.testing.assert_raises_regex(ValueError, "has only 6"):
        runner.sample_training_pool(labels, 7, seed=42)


def test_learning_curve_isolation() -> None:
    rng = np.random.default_rng(7)
    X_dev = rng.random((32, 12))
    X_dev[:, 0] = np.arange(32)  # Unique row IDs let us audit every PCA fit.
    y_dev = np.repeat([3, 7, 11, 15], 8)
    models = {}
    for name, (label, drop_first) in MODEL_VARIANTS.items():
        models[name] = FittedRecognizer(
            label=label,
            k=2,
            drop_first=drop_first,
            classifier=NearestNeighborClassifier(),
        )

    fit_rows = []
    classifier_sizes = []
    original_pca_fit = EigenfacesModel.fit
    original_classifier_fit = NearestNeighborClassifier.fit

    def record_pca_fit(self, X_train):
        fit_rows.append(X_train[:, 0].astype(int))
        return original_pca_fit(self, X_train)

    def record_classifier_fit(self, X_train, y_train):
        assert all(self is not model.classifier for model in models.values())
        classifier_sizes.append(len(y_train))
        return original_classifier_fit(self, X_train, y_train)

    counts, seeds = [2, 4, 6], [42, 43]
    with (
        patch.object(EigenfacesModel, "fit", record_pca_fit),
        patch.object(NearestNeighborClassifier, "fit", record_classifier_fit),
    ):
        results = runner.run_training_count_experiment(
            X_dev, y_dev, models, counts, seeds, verbose=False
        )

    # Exactly one PCA fit and one fresh classifier per variant for each fold/count.
    assert len(fit_rows) == 2 * 4 * 3
    n_models = len(models)
    assert len(classifier_sizes) == n_models * len(fit_rows)
    fit_index = 0
    for seed in seeds:
        for train_indices, val_indices in iter_stratified_cv(X_dev, y_dev, seed=seed):
            previous = set()
            for count in counts:
                selected = set(fit_rows[fit_index])
                assert selected.issubset(set(train_indices))
                assert selected.isdisjoint(set(val_indices))
                assert previous.issubset(selected)
                assert len(selected) == 4 * count
                assert np.all(np.unique(y_dev[list(selected)], return_counts=True)[1] == count)
                start = n_models * fit_index
                assert classifier_sizes[start:start + n_models] == [4 * count] * n_models
                previous = selected
                fit_index += 1

    repeated = runner.run_training_count_experiment(
        X_dev, y_dev, models, counts, seeds, verbose=False
    )
    assert results == repeated
    assert results["scores_per_training_count"] == 8
    for name, model in results["models"].items():
        raw_scores = np.asarray(model["fold_accuracy"])
        assert raw_scores.shape == (2, 4, 3)
        assert np.all((0 <= raw_scores) & (raw_scores <= 1))
        assert np.allclose(model["mean_accuracy"], raw_scores.reshape(8, 3).mean(axis=0))
        assert np.allclose(model["std_accuracy"], raw_scores.reshape(8, 3).std(axis=0))
        assert models[name].classifier.X_train_ is None  # Saved classifiers were not reused or changed.

    with np.testing.assert_raises_regex(ValueError, "cannot support"):
        runner.run_training_count_experiment(X_dev, y_dev, models, [1], [42], verbose=False)


if __name__ == "__main__":
    test_nested_sampling()
    print("PASS: balanced, nested, reproducible training subsets.")
    test_learning_curve_isolation()
    print("PASS: fold isolation, fresh models, score aggregation, and fixed-k rank checks.")
