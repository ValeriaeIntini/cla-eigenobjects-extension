"""Eigenfaces (PCA) via direct compact SVD and Gram-matrix snapshot SVD.

Public methods accept row-major arrays X of shape (n, d). Internally, images
are columns of A = X^T in R^{d x n}, centered as A_c = A - mu 1^T.
"""

from __future__ import annotations

from typing import Literal

import numpy as np


SolverName = Literal["direct_svd", "gram_svd"]


def canonicalize_signs(U: np.ndarray, Vt: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Fix the +/- sign of each singular vector by its largest-magnitude entry."""
    max_abs_rows = np.argmax(np.abs(U), axis=0)
    signs = np.sign(U[max_abs_rows, np.arange(U.shape[1])])
    signs[signs == 0.0] = 1.0
    U_fixed = U * signs[np.newaxis, :]
    Vt_fixed = Vt * signs[:, np.newaxis] if Vt is not None else None
    return U_fixed, Vt_fixed


def compact_svd_direct(A_c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact compact SVD of A_c in R^{d x n} via LAPACK."""
    U, s, Vt = np.linalg.svd(A_c, full_matrices=False)
    U_fixed, Vt_fixed = canonicalize_signs(U, Vt)
    return U_fixed, s, Vt_fixed


def _top_symmetric_eigh(
    M: np.ndarray, eigval_rel_tol: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return retained singular values and eigenvectors of a symmetric Gram matrix."""
    M = 0.5 * (M + M.T)
    eigvals, vecs = np.linalg.eigh(M)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    vecs = vecs[:, order]

    lam_tol = eigval_rel_tol * eigvals[0] if eigvals.size > 0 and eigvals[0] > 0.0 else 0.0
    keep = eigvals > lam_tol
    return np.sqrt(eigvals[keep]), vecs[:, keep]


def compact_svd_gram(
    A_c: np.ndarray,
    eigval_rel_tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute compact SVD via the smaller symmetric Gram matrix (Turk & Pentland).

    - If d >= n: eigendecompose G = A_c^T A_c in R^{n x n}, then U = A_c V S^{-1}.
    - If d < n:  eigendecompose C = A_c A_c^T in R^{d x d}, then V = A_c^T U S^{-1}.

    Eigenvalues gamma_j <= eigval_rel_tol * gamma_1 are discarded. Because
    sigma_j = sqrt(gamma_j), the default eigval_rel_tol = 1e-12 drops all modes
    with sigma_j <= 1e-6 * sigma_1 (removing the centering null mode, and also
    genuine tail modes when kappa(A_c) > 1e6). Forming the Gram matrix squares
    the effective condition number, so singular-vector orthogonality degrades
    like O(eps_mach * kappa^2) on ill-conditioned matrices.
    """
    d, n = A_c.shape
    if d >= n:
        s_keep, V_keep = _top_symmetric_eigh(A_c.T @ A_c, eigval_rel_tol)
        U_keep = (A_c @ V_keep) / s_keep[np.newaxis, :]
    else:
        s_keep, U_keep = _top_symmetric_eigh(A_c @ A_c.T, eigval_rel_tol)
        V_keep = (A_c.T @ U_keep) / s_keep[np.newaxis, :]
    U_keep, Vt_keep = canonicalize_signs(U_keep, V_keep.T)
    return U_keep, s_keep, Vt_keep


class EigenfacesModel:
    """Eigenfaces / PCA model fitted strictly on training images.

    Parameters
    ----------
    solver : {'direct_svd', 'gram_svd'}
        Factorization method used to compute the eigenface basis.
    n_components : int or None
        Optional rank cap applied after fitting (defaults to full compact rank).
    """

    def __init__(
        self,
        solver: SolverName = "direct_svd",
        n_components: int | None = None,
    ) -> None:
        self.solver = solver
        self.n_components = n_components

        self.mean_face_: np.ndarray | None = None       # shape (d,)
        self.components_: np.ndarray | None = None      # U, shape (d, r)
        self.singular_values_: np.ndarray | None = None # s, shape (r,)
        self.n_train_: int = 0
        self.total_energy_: float = 0.0                 # ||A_c||_F^2

    def fit(self, X_train: np.ndarray) -> "EigenfacesModel":
        """Fit mean face and eigenface basis strictly on X_train (n_train, d)."""
        X_train = np.asarray(X_train, dtype=np.float64)
        self.n_train_ = X_train.shape[0]
        A = X_train.T  # shape (d, n_train)

        mu = A.mean(axis=1)
        A_c = A - mu[:, np.newaxis]
        self.mean_face_ = mu
        self.total_energy_ = float(np.sum(A_c ** 2))

        if self.solver == "direct_svd":
            U, s, _ = compact_svd_direct(A_c)
        elif self.solver == "gram_svd":
            U, s, _ = compact_svd_gram(A_c)
        else:
            raise ValueError(f"Unknown solver: {self.solver}")

        if self.n_components is not None:
            k = min(self.n_components, U.shape[1])
            U, s = U[:, :k], s[:k]

        self.components_ = U
        self.singular_values_ = s
        return self

    def _check_fitted(self) -> None:
        if self.components_ is None or self.mean_face_ is None or self.singular_values_ is None:
            raise RuntimeError("EigenfacesModel must be fitted before calling this method.")

    @property
    def max_rank(self) -> int:
        self._check_fitted()
        return int(self.components_.shape[1])

    @property
    def explained_variance_ratio_(self) -> np.ndarray:
        """Fraction of total centered training energy captured by each component."""
        self._check_fitted()
        if self.total_energy_ == 0.0:
            return np.zeros_like(self.singular_values_)
        return (self.singular_values_ ** 2) / self.total_energy_

    @property
    def cumulative_explained_variance_(self) -> np.ndarray:
        return np.cumsum(self.explained_variance_ratio_)

    def k_for_variance(self, threshold: float) -> int:
        """Smallest rank k whose cumulative explained variance >= threshold."""
        if not (0.0 < threshold <= 1.0):
            raise ValueError("threshold must be in (0, 1].")
        cum = self.cumulative_explained_variance_
        if len(cum) == 0 or float(cum[-1]) < threshold - 1e-12:
            reached = 0.0 if len(cum) == 0 else float(cum[-1])
            raise ValueError(
                f"Retained basis reaches only {reached:.4f} cumulative variance "
                f"(below requested threshold {threshold:.4f})."
            )
        idx = int(np.searchsorted(cum, threshold))
        return min(idx + 1, self.max_rank)

    def _basis_slice(self, k: int | None, drop_first: int = 0) -> tuple[np.ndarray, np.ndarray]:
        self._check_fitted()
        start = drop_first
        end = self.max_rank if k is None else min(start + k, self.max_rank)
        if start < 0 or end <= start:
            raise ValueError(f"Invalid slice: drop_first={drop_first}, k={k}, max_rank={self.max_rank}")
        return self.components_[:, start:end], self.singular_values_[start:end]

    def project(
        self,
        X: np.ndarray,
        k: int | None = None,
        drop_first: int = 0,
    ) -> np.ndarray:
        """Project face rows X (m, d) into k eigenface coordinates (m, k)."""
        U_sel, _ = self._basis_slice(k=k, drop_first=drop_first)
        X_c = np.asarray(X, dtype=np.float64) - self.mean_face_[np.newaxis, :]
        return X_c @ U_sel

    def reconstruct(
        self,
        X: np.ndarray,
        k: int,
        drop_first: int = 0,
    ) -> np.ndarray:
        """Project X onto the selected eigenface subspace and map back to pixel space."""
        U_sel, _ = self._basis_slice(k=k, drop_first=drop_first)
        Z = self.project(X, k=k, drop_first=drop_first)
        return self.mean_face_[np.newaxis, :] + Z @ U_sel.T

    def relative_reconstruction_error(
        self,
        X: np.ndarray,
        k: int,
        centered: bool = True,
    ) -> float:
        """
        Relative Frobenius reconstruction error:
          - centered=True:  ||(X - mu) - (X_hat - mu)||_F / ||X - mu||_F
            (equals sqrt(1 - cumulative_explained_variance[k-1]) on X_train!)
          - centered=False: ||X - X_hat||_F / ||X||_F
        """
        X = np.asarray(X, dtype=np.float64)
        X_hat = self.reconstruct(X, k=k)
        num = float(np.linalg.norm(X - X_hat, ord="fro"))
        if centered:
            denom = float(np.linalg.norm(X - self.mean_face_[np.newaxis, :], ord="fro"))
        else:
            denom = float(np.linalg.norm(X, ord="fro"))
        return num / denom if denom > 0.0 else 0.0

    def orthogonality_defect(self, k: int | None = None) -> float:
        """Return ||I_k - U_k^T U_k||_2 as a numerical stability diagnostic."""
        U_sel, _ = self._basis_slice(k=k, drop_first=0)
        gram = U_sel.T @ U_sel
        return float(np.linalg.norm(np.eye(gram.shape[0]) - gram, ord=2))
