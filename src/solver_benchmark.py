"""Measure fit time, traced allocations, and rank-k accuracy on one training set."""

from __future__ import annotations

import time
import tracemalloc

import numpy as np
from sklearn.decomposition import PCA

from src.eigenfaces import EigenfacesModel


def measure_fit(model, X_train: np.ndarray):
    tracemalloc.start()
    start = time.perf_counter()
    try:
        model.fit(X_train)
        elapsed_ms = (time.perf_counter() - start) * 1_000
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return model, {"fit_ms": round(elapsed_ms, 2), "peak_mem_mb": round(peak_bytes / 1024**2, 2)}


def benchmark_solvers(
    X_train: np.ndarray, k_bench: int = 50
) -> tuple[EigenfacesModel, dict]:
    """Return the fitted direct SVD model and exact-solver comparison results."""
    direct, direct_timing = measure_fit(EigenfacesModel(), X_train)
    k = min(k_bench, direct.max_rank - 1)
    reference = direct.reconstruct(X_train, k=k)
    centered_norm = np.linalg.norm(X_train - direct.mean_face_, ord="fro")
    reference_singular_values = direct.singular_values_[:k]

    def compare(reconstructed: np.ndarray, singular_values: np.ndarray) -> dict:
        reconstruction_error = np.linalg.norm(X_train - reconstructed, ord="fro")
        difference_from_direct = np.linalg.norm(reconstructed - reference, ord="fro")
        sigma_difference = np.abs(singular_values - reference_singular_values)
        return {
            "rel_frob_err_k": round(float(reconstruction_error / centered_norm), 5),
            "max_sigma_rel_diff_vs_direct": float(np.max(sigma_difference / reference_singular_values)),
            "rec_rel_diff_vs_direct": float(difference_from_direct / centered_norm),
        }

    gram, gram_timing = measure_fit(EigenfacesModel("gram_svd"), X_train)
    sklearn_pca, sklearn_timing = measure_fit(PCA(n_components=k, svd_solver="full"), X_train)

    results = {
        "k_bench": k,
        "direct_svd": {
            **direct_timing,
            "orthogonality_defect_k": direct.orthogonality_defect(k=k),
            **compare(reference, reference_singular_values),
        },
        "gram_svd": {
            **gram_timing,
            "orthogonality_defect_k": gram.orthogonality_defect(k=k),
            **compare(gram.reconstruct(X_train, k=k), gram.singular_values_[:k]),
        },
        "sklearn_pca_full": {
            **sklearn_timing,
            **compare(sklearn_pca.inverse_transform(sklearn_pca.transform(X_train)), sklearn_pca.singular_values_),
        },
    }
    return direct, results


def run_gram_conditioning_sweep(
    d: int = 200,
    n: int = 40,
    k_eval: int = 20,
    kappas: tuple[float, ...] = (1e2, 1e4, 1e6, 1e8),
    seed: int = 42,
) -> dict:
    """Compare direct and Gram SVD on synthetic matrices as condition number grows.

    With eigval_rel_tol = 1e-12, Gram SVD discards eigenvalues gamma_j <= 1e-12 * gamma_1,
    which removes any singular value with sigma_j <= 1e-6 * sigma_1 (including genuine
    tail modes once kappa > 1e6).
    """
    rng = np.random.default_rng(seed)
    rank = n - 1
    U0, _ = np.linalg.qr(rng.standard_normal((d, rank)), mode="reduced")
    V0, _ = np.linalg.qr(rng.standard_normal((n, rank)), mode="reduced")
    V0 = V0 - V0.mean(axis=0, keepdims=True)
    V0, _ = np.linalg.qr(V0, mode="reduced")

    rows = []
    for kappa in kappas:
        sigmas = np.geomspace(1.0, 1.0 / kappa, rank)
        X = (U0 @ np.diag(sigmas) @ V0.T).T  # shape (n, d), exact column mean 0
        direct = EigenfacesModel("direct_svd").fit(X)
        gram = EigenfacesModel("gram_svd").fit(X)
        k_ret = gram.max_rank
        k_sub = min(k_eval, k_ret)
        rel_sigma_ret = float(
            np.max(
                np.abs(gram.singular_values_[:k_ret] - direct.singular_values_[:k_ret])
                / direct.singular_values_[:k_ret]
            )
        )
        rel_sigma_sub = float(
            np.max(
                np.abs(gram.singular_values_[:k_sub] - direct.singular_values_[:k_sub])
                / direct.singular_values_[:k_sub]
            )
        )
        rows.append(
            {
                "kappa": float(kappa),
                "total_active_modes": rank,
                "gram_retained_modes": k_ret,
                "direct_orth_defect_all": direct.orthogonality_defect(k=k_ret),
                "gram_orth_defect_all": gram.orthogonality_defect(k=k_ret),
                "gram_orth_defect_top20": gram.orthogonality_defect(k=k_sub),
                "gram_max_rel_sigma_err_all": rel_sigma_ret,
                "gram_max_rel_sigma_err_top20": rel_sigma_sub,
            }
        )
    return {
        "description": "Synthetic zero-mean matrices with geometric singular-value decay from 1 to 1/kappa.",
        "d": d,
        "n": n,
        "k_eval": k_eval,
        "seed": seed,
        "rows": rows,
    }
