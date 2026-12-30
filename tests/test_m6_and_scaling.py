"""Verification tests for M6 analysis and the computational scaling benchmark."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul.*")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import FaceDataset, make_stratified_split
from src.eigenfaces import EigenfacesModel
from src.m6_analysis import (
    analyze_misclassifications,
    compute_anova_eta_squared,
    compute_component_diagnostics,
    compute_image_descriptors,
    run_matched_k_ablation,
)
from src.recognition import MODEL_VARIANTS, FittedRecognizer, M4ModelBundle
from src.scaling import benchmark_single_matrix, make_synthetic_face_like_matrix, resample_faces


def test_anova_eta_squared_exact_extremes() -> None:
    labels = np.repeat(np.arange(4), 10)
    # Pure identity signal (zero within-subject variance) -> eta^2 = 1.0
    pure_identity = labels.astype(np.float64) * 3.0 + 1.0
    eta_id, _ = compute_anova_eta_squared(pure_identity, labels)
    assert np.isclose(eta_id, 1.0, atol=1e-12)

    # Identical subject means (pure within-subject nuisance) -> eta^2 = 0.0
    within_pattern = np.tile(np.linspace(-2.0, 2.0, 10), 4)
    eta_nuis, f_nuis = compute_anova_eta_squared(within_pattern, labels)
    assert np.isclose(eta_nuis, 0.0, atol=1e-12)
    assert np.isclose(f_nuis, 0.0, atol=1e-12)


def test_m6_descriptors_and_component_diagnostics() -> None:
    # Construct images whose top variation is pure global brightness & left-right ramp
    h, w = 8, 8
    n_subjects, per_subj = 5, 6
    n = n_subjects * per_subj
    rng = np.random.default_rng(7)
    y = np.repeat(np.arange(n_subjects), per_subj)

    base = rng.uniform(0.3, 0.7, size=(n_subjects, h, w))
    ramp = np.linspace(-0.2, 0.2, w)[np.newaxis, :]
    imgs = np.zeros((n, h, w))
    for i in range(n):
        imgs[i] = base[y[i]] + rng.uniform(-0.15, 0.15) + rng.uniform(-1.0, 1.0) * ramp
    X = np.clip(imgs, 0.0, 1.0).reshape(n, h * w)

    desc = compute_image_descriptors(X, (h, w))
    assert set(desc.keys()) == {"global_brightness", "lr_contrast", "tb_contrast", "intensity_std"}
    assert all(len(v) == n for v in desc.values())

    ef = EigenfacesModel("direct_svd").fit(X)
    diag = compute_component_diagnostics(ef, X, y, (h, w), n_components=5)
    assert diag["n_components_analyzed"] == 5
    for c in diag["components"]:
        assert 0.0 <= c["identity_eta_squared"] <= 1.0
        for r in c["correlations"].values():
            assert -1.0 <= r <= 1.0


def test_m6_misclassifications_and_matched_k() -> None:
    rng = np.random.default_rng(19)
    dataset = FaceDataset(
        name="Synthetic faces",
        X=rng.uniform(0.0, 1.0, size=(60, 24)),
        y=np.repeat(np.arange(6), 10),
        image_shape=(4, 6),
        target_names=tuple(f"s{i}" for i in range(6)),
        preprocessing="Synthetic.",
    )
    split = make_stratified_split(dataset, seed=42)
    basis = EigenfacesModel("direct_svd").fit(split.X_dev)
    models = {
        name: FittedRecognizer.fit(basis, split.X_dev, split.y_dev, label=label, k=5, drop_first=drop)
        for name, (label, drop) in MODEL_VARIANTS.items()
    }
    bundle = M4ModelBundle(dataset.name, 42, basis, models, split.X_test, split.y_test)

    # Misclassification analysis must NOT refit PCA
    with patch.object(EigenfacesModel, "fit", side_effect=AssertionError("Unexpected PCA refit")):
        mis = analyze_misclassifications(bundle, split.X_dev, split.y_dev, dataset.image_shape)

    for name, model in models.items():
        expected_acc = model.score(basis, split.X_test, split.y_test)
        entry = mis["per_model_clean"][name]
        assert np.isclose(entry["accuracy"], expected_acc, atol=1e-4)
        for case in entry["cases"]:
            assert case["true_subject"] != case["predicted_subject"]
            assert case["true_nearest_distance"] >= case["pred_distance"] - 1e-12

        gallery = mis["clean_error_overlap"]["all_unique_error_test_indices"]
        predictions = entry["gallery_predictions"]
        assert sorted(map(int, predictions)) == gallery
        query_coordinates = basis.project(split.X_test[gallery], k=model.k, drop_first=model.drop_first)
        labels = model.classifier.predict(query_coordinates)
        for i, label in zip(gallery, labels):
            choice = predictions[str(i)]
            assert choice["predicted_subject"] == label == split.y_dev[choice["pred_train_index"]]

    ablation = run_matched_k_ablation(
        split.X_dev, split.y_dev, dataset.image_shape,
        k_values=(4, 6), drop_grid=(0, 1, 2), cv_seeds=(42, 43), n_splits=4,
    )
    assert ablation["n_folds_total"] == 8
    for cond in ("clean", "lighting", "eye_occlusion"):
        for k in (4, 6):
            means = ablation["results"][cond][f"k_{k}"]["mean_accuracy"]
            assert len(means) == 3
            assert all(0.0 <= m <= 1.0 for m in means)


def test_scaling_benchmark_small_matrix() -> None:
    X = make_synthetic_face_like_matrix(n=40, d=64, seed=12)
    X_res = resample_faces(X, (8, 8), target_size=12)
    assert X_res.shape == (40, 144)
    assert 0.0 <= X_res.min() and X_res.max() <= 1.0

    row = benchmark_single_matrix(X_res, k=10, n_repeats=2)
    assert row["n_samples"] == 40 and row["n_features"] == 144 and row["k"] == 10
    assert set(row["solvers"].keys()) == {"direct_svd", "gram_svd"}
    for solver in ("direct_svd", "gram_svd"):
        s = row["solvers"][solver]
        assert s["median_fit_ms"] > 0.0
        assert s["traced_peak_mib"] > 0.0
        assert s["theoretical_working_mib"] > 0.0
        assert s["orthogonality_defect_k"] < 1e-11
    assert abs(row["solvers"]["gram_svd"]["excess_frob_err_vs_direct"]) < 1e-5


def run_all() -> None:
    tests = [
        test_anova_eta_squared_exact_extremes,
        test_m6_descriptors_and_component_diagnostics,
        test_m6_misclassifications_and_matched_k,
        test_scaling_benchmark_small_matrix,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print("\nAll M6 and scaling verification checks passed.")


if __name__ == "__main__":
    run_all()
