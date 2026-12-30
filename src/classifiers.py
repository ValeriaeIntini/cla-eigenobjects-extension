"""
M4: Transparent Euclidean 1-Nearest-Neighbor classifier for Eigenfaces
and pixel-space baselines (pure NumPy implementation).
"""

from __future__ import annotations

import numpy as np


#A -> query vectors
#B -> training vectors
#the 80 held out test images becomes query images
def pairwise_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Compute exact pairwise Euclidean distances between rows of A (m, p) and
    rows of B (n, p). Returns matrix D of shape (m, n).
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)

    same_array = A is B
    sq_a = np.sum(A ** 2, axis=1, keepdims=True)
    sq_b = sq_a.T if same_array else np.sum(B ** 2, axis=1, keepdims=True).T
    sq_dists = np.maximum(sq_a + sq_b - 2.0 * (A @ B.T), 0.0)
    if same_array:
        np.fill_diagonal(sq_dists, 0.0)
    return np.sqrt(sq_dists)


class NearestNeighborClassifier:
    """Euclidean 1-Nearest-Neighbor classifier (custom NumPy implementation)."""

    def __init__(self) -> None:
        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None

    #store the training examples and their corresponding labels
    #the training essencially consist of memorizing the samples
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "NearestNeighborClassifier":
        self.X_train_ = np.asarray(X_train, dtype=np.float64)
        self.y_train_ = np.asarray(y_train)
        return self

    #compute the pairwise distance and then chooses the minimum 
    #find the nearest neighbor
    def predict(self, X_query: np.ndarray) -> np.ndarray:
        if self.X_train_ is None or self.y_train_ is None:
            raise RuntimeError("Classifier must be fitted before predict().")
        D = pairwise_distances(X_query, self.X_train_)
        nearest_idx = np.argmin(D, axis=1)
        return self.y_train_[nearest_idx]

    def score(self, X_query: np.ndarray, y_true: np.ndarray) -> float:
        preds = self.predict(X_query)
        return float(np.mean(preds == np.asarray(y_true)))
