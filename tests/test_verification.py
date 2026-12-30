"""Verification suite for CLA Project 8.

Tests:
  1. Synthetic matrix with known exact SVD & Eckart-Young-Mirsky error bounds.
  2. Consistency across direct_svd, gram_svd (tall d>=n and wide d<n), and sklearn PCA.
  3. Orthogonality defect ||I - U^T U||_2, Gram null-mode filtering, and ill-conditioning sweep.
  4. Zero-leakage check, custom Euclidean 1-NN agreement with sklearn, and edge cases.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier

# Known macOS Apple Silicon + NumPy 2.0 Accelerate BLAS spurious FPU flag warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul.*")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classifiers import NearestNeighborClassifier, pairwise_distances
from src.eigenfaces import EigenfacesModel
from src.solver_benchmark import run_gram_conditioning_sweep


def make_known_centered_matrix(d: int = 80, n: int = 20, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct a synthetic matrix X_train (n, d) whose centered column matrix
    A_c = X_c^T has known singular values sigma_1 > ... > sigma_{n-1} > 0.
    """
    rng = np.random.default_rng(seed)
    # Random orthonormal columns U_true in R^{d x (n-1)}
    U_true, _ = np.linalg.qr(rng.standard_normal((d, n - 1)), mode="reduced")
    # Random orthonormal columns V_true orthogonal to the all-ones vector 1_n
    ones = np.ones((n, 1)) / np.sqrt(n)
    M = rng.standard_normal((n, n - 1))
    M = M - ones @ (ones.T @ M)
    V_true, _ = np.linalg.qr(M, mode="reduced")

    true_sigmas = np.geomspace(10.0, 0.05, num=n - 1)
    A_c = U_true @ np.diag(true_sigmas) @ V_true.T
    mean_shift = rng.uniform(-2.0, 2.0, size=(d, 1))
    X_train = (A_c + mean_shift).T
    return X_train, true_sigmas


def test_known_svd_and_eckart_young() -> None:
    X_train, true_sigmas = make_known_centered_matrix(d=80, n=20, seed=0)
    model = EigenfacesModel(solver="direct_svd").fit(X_train)

    # Check recovered singular values match ground truth
    assert np.allclose(model.singular_values_[: len(true_sigmas)], true_sigmas, rtol=1e-12, atol=1e-12)
    # Last singular value should be ~0 because rows are centered
    assert model.singular_values_[-1] < 1e-12

    # Verify Eckart-Young-Mirsky in spectral and Frobenius norms for k = 5
    k = 5
    X_hat = model.reconstruct(X_train, k=k)
    E = (X_train - X_hat).T  # d x n residual
    spectral_err = np.linalg.norm(E, ord=2)
    frob_err = np.linalg.norm(E, ord="fro")
    expected_frob = np.sqrt(np.sum(true_sigmas[k:] ** 2))

    assert np.isclose(spectral_err, true_sigmas[k], rtol=1e-12)
    assert np.isclose(frob_err, expected_frob, rtol=1e-12)

    # Verify relative Frobenius error identity on training data
    rel_err = model.relative_reconstruction_error(X_train, k=k, centered=True)
    expected_rel = np.sqrt(1.0 - model.cumulative_explained_variance_[k - 1])
    assert np.isclose(rel_err, expected_rel, rtol=1e-12)

    # Verify orthogonality defect
    assert model.orthogonality_defect(k=10) < 1e-13


def test_solvers_agree_with_sklearn_pca() -> None:
    # Tall case (d > n)
    X_train, _ = make_known_centered_matrix(d=100, n=25, seed=7)
    k = 10

    m_direct = EigenfacesModel(solver="direct_svd").fit(X_train)
    m_gram = EigenfacesModel(solver="gram_svd").fit(X_train)
    sk_pca = PCA(n_components=k, svd_solver="full").fit(X_train)

    # Gram SVD must cleanly filter out the centering null mode (rank n - 1 = 24)
    assert m_gram.max_rank == 24
    assert m_gram.orthogonality_defect() < 1e-11

    # Compare singular values across direct, Gram, and scikit-learn
    assert np.allclose(m_direct.singular_values_[:k], m_gram.singular_values_[:k], rtol=1e-10)
    assert np.allclose(m_direct.singular_values_[:k], sk_pca.singular_values_, rtol=1e-12)

    # Compare subspaces via reconstruction agreement (invariant to vector sign)
    X_rec_direct = m_direct.reconstruct(X_train, k=k)
    X_rec_gram = m_gram.reconstruct(X_train, k=k)
    X_rec_sk = sk_pca.inverse_transform(sk_pca.transform(X_train))

    assert np.allclose(X_rec_direct, X_rec_gram, atol=1e-10)
    assert np.allclose(X_rec_direct, X_rec_sk, atol=1e-12)

    # Wide case (d < n): tests the C = A_c A_c^T branch of gram_svd
    rng = np.random.default_rng(11)
    X_wide = rng.standard_normal((40, 15))
    m_dir_w = EigenfacesModel("direct_svd").fit(X_wide)
    m_grm_w = EigenfacesModel("gram_svd").fit(X_wide)
    assert np.allclose(m_dir_w.singular_values_[:10], m_grm_w.singular_values_[:10], rtol=1e-11)
    assert np.allclose(m_dir_w.reconstruct(X_wide, k=10), m_grm_w.reconstruct(X_wide, k=10), atol=1e-11)
    assert m_dir_w.orthogonality_defect(k=10) < 1e-12
    assert m_grm_w.orthogonality_defect(k=10) < 1e-11


def test_gram_ill_conditioning_degradation() -> None:
    """Verify numerical difficult case: Gram orthogonality degrades ~eps*kappa^2 while direct SVD holds."""
    sweep = run_gram_conditioning_sweep(d=200, n=40, k_eval=20, kappas=(1e2, 1e4, 1e6, 1e8), seed=42)
    by_kappa = {int(round(r["kappa"])): r for r in sweep["rows"]}
    for r in sweep["rows"]:
        assert r["direct_orth_defect_all"] < 1e-13
    assert by_kappa[100]["gram_orth_defect_all"] < 1e-11
    assert by_kappa[10**6]["gram_orth_defect_all"] > 1e-6
    # Eigenvalue threshold 1e-12 * gamma_1 corresponds to sigma_j <= 1e-6 * sigma_1,
    # dropping 10 of 39 geometric tail modes when kappa = 1e8.
    assert by_kappa[10**8]["gram_retained_modes"] == 29
    assert by_kappa[10**8]["total_active_modes"] == 39


def test_zero_leakage_edge_cases_and_classifiers() -> None:
    rng = np.random.default_rng(123)
    X_train = rng.standard_normal((60, 40))
    y_train = np.repeat(np.arange(10), 6)
    X_test_1 = rng.standard_normal((20, 40))
    X_test_2 = rng.standard_normal((20, 40)) * 50.0 + 100.0

    m = EigenfacesModel(solver="direct_svd").fit(X_train)
    mean_before = m.mean_face_.copy()
    basis_before = m.components_.copy()
    _ = m.project(X_test_2, k=10)
    assert np.array_equal(mean_before, m.mean_face_)
    assert np.array_equal(basis_before, m.components_)

    # Compare custom Euclidean 1-NN against scikit-learn
    Z_tr = m.project(X_train, k=10)
    Z_te = m.project(X_test_1, k=10)
    ours = NearestNeighborClassifier().fit(Z_tr, y_train).predict(Z_te)
    ref = KNeighborsClassifier(n_neighbors=1, metric="euclidean").fit(Z_tr, y_train).predict(Z_te)
    assert np.array_equal(ours, ref), "Euclidean 1-NN mismatch"

    # Exact zero self-distance
    D_self = pairwise_distances(X_test_1, X_test_1)
    assert np.array_equal(np.diag(D_self), np.zeros(len(X_test_1)))

    # Error handling checks
    unfit = EigenfacesModel()
    try:
        unfit.project(X_train, k=5)
        raise AssertionError("Expected RuntimeError on unfitted model")
    except RuntimeError:
        pass

    try:
        EigenfacesModel("unknown_solver").fit(X_train)  # type: ignore[arg-type]
        raise AssertionError("Expected ValueError for unknown solver")
    except ValueError:
        pass

    # Unreachable variance threshold on truncated model must raise ValueError
    m_trunc = EigenfacesModel("direct_svd", n_components=5).fit(X_train)
    try:
        m_trunc.k_for_variance(0.99)
        raise AssertionError("Expected ValueError when cumulative variance cannot reach threshold")
    except ValueError:
        pass

    # Constant (zero-variance) input matrix should not crash
    X_const = np.full((8, 12), 0.5)
    for solver in ("direct_svd", "gram_svd"):
        m_c = EigenfacesModel(solver).fit(X_const)
        assert m_c.total_energy_ == 0.0


def run_all() -> None:
    tests = [
        test_known_svd_and_eckart_young,
        test_solvers_agree_with_sklearn_pca,
        test_gram_ill_conditioning_degradation,
        test_zero_leakage_edge_cases_and_classifiers,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print("\nAll verification checks passed.")


if __name__ == "__main__":
    run_all()
