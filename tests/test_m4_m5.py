"""Verify that M5 reuses M4's models and held-out data without fitting again."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classifiers import NearestNeighborClassifier
from src.data import FaceDataset, iter_stratified_cv, make_stratified_split
from src.eigenfaces import EigenfacesModel
from src.recognition import MODEL_VARIANTS, M4ModelBundle


def load_script(filename: str):
    spec = importlib.util.spec_from_file_location(filename, ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_m4_to_m5_reuse() -> None:
    m4 = load_script("02_run_m1_to_m4.py")
    m5 = load_script("03_run_m5_m6_template.py")
    rng = np.random.default_rng(7)
    dataset = FaceDataset(
        name="Synthetic faces",
        X=rng.uniform(0.0, 1.0, size=(40, 20)),
        y=np.repeat(np.arange(4), 10),
        image_shape=(4, 5),
        target_names=("a", "b", "c", "d"),
        preprocessing="Synthetic pixels in [0, 1].",
    )
    split = make_stratified_split(dataset, seed=42)
    k_grid = [2, 5]
    folds = list(iter_stratified_cv(split.X_dev, split.y_dev, seed=split.seed))
    fit_photos = []
    original_fit = EigenfacesModel.fit

    def record_fit(self, X_train):
        fit_photos.append(X_train)
        return original_fit(self, X_train)

    with patch.object(EigenfacesModel, "fit", record_fit):
        first_basis, _ = m4.benchmark_solvers(split.X_dev[folds[0][0]], k_bench=5)
        cv_scores, _ = m4.cross_validate(
            split.X_dev, split.y_dev, folds, first_basis, k_grid
        )
        selected = m4.select_k(k_grid, cv_scores)
        test_results, bundle = m4.evaluate_final_models(split, selected, dataset.name)

    # The benchmark fits two student solvers on fold 1. M4 reuses its direct SVD.
    expected_fits = [split.X_dev[folds[0][0]]] * 2
    expected_fits.extend(split.X_dev[train] for train, _ in folds[1:])
    expected_fits.append(split.X_dev)
    assert len(fit_photos) == len(expected_fits)
    assert all(np.array_equal(actual, expected) for actual, expected in zip(fit_photos, expected_fits))
    assert np.unique(np.concatenate([val for _, val in folds])).size == len(split.y_dev)

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "results" / "models.pkl"
        bundle.save(path)
        restored = M4ModelBundle.load(path)
        assert restored.models.keys() == MODEL_VARIANTS.keys()
        assert np.array_equal(restored.X_test, split.X_test)
        assert np.array_equal(restored.y_test, split.y_test)
        assert np.allclose(restored.eigenfaces.mean_face_, split.X_dev.mean(axis=0))
        for name, model in restored.models.items():
            expected = test_results["cv_selected_models"][name]
            assert model.k == expected["k_star"]
            assert len(model.classifier.y_train_) == len(split.y_dev)

        artifact_before = path.read_bytes()

        # Fail immediately if any part of M5 attempts to fit a model.
        with (
            patch.object(EigenfacesModel, "fit", side_effect=AssertionError("PCA refit")),
            patch.object(NearestNeighborClassifier, "fit", side_effect=AssertionError("Classifier refit")),
            patch.object(m5, "evaluate_models", wraps=m5.evaluate_models) as evaluate,
            patch.multiple(
                m5, ROOT=root, FIG_DIR=root / "figures",
                RESULTS_DIR=root / "results", MODEL_PATH=path,
                load_olivetti=lambda: dataset,
            ),
            patch.object(sys, "argv", ["m5", "--image-index", "1"]),
            redirect_stdout(io.StringIO()),
        ):
            m5.main()

        results = json.loads((root / "results" / "m5_olivetti_robustness.json").read_text())
        assert results["n_train"] == 32 and results["n_test"] == 8
        n_lighting = len(results["lighting"]["strengths"])
        n_occlusions = len(results["eye_occlusion"]["fractions"])
        assert evaluate.call_count == n_lighting + n_occlusions - 1
        for name, model_results in results["models"].items():
            expected = test_results["cv_selected_models"][name]
            clean = model_results["clean_test_accuracy"]
            assert round(clean, 4) == expected["test_acc"]
            assert results["lighting"]["test_accuracy"][name][0] == clean
            assert results["eye_occlusion"]["test_accuracy"][name][0] == clean
        assert (root / "figures" / "m5_perturbations.png").exists()
        assert (root / "figures" / "m5_accuracy_vs_perturbation.png").exists()
        assert path.read_bytes() == artifact_before

        # Both perturbations leave their source images unchanged.
        source = split.X_test.copy()
        m5.add_left_right_lighting(source, dataset.image_shape, strength=0.3)
        m5.add_eye_occlusion(source, dataset.image_shape, frac=0.2)
        assert np.array_equal(source, split.X_test)


if __name__ == "__main__":
    test_m4_to_m5_reuse()
    print("PASS: M4 persistence, M5 model reuse, clean scores, and preview regeneration.")
