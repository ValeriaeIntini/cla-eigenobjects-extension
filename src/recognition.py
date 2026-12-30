#connects the algorithm used in classifier.py and eigenfaces.py


"""Save M4's fitted recognition systems for reuse in M5 and M6 without retraining."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.classifiers import NearestNeighborClassifier
from src.eigenfaces import EigenfacesModel


MODEL_VARIANTS = {
    "pca_1nn_euclidean": ("Eigenfaces 1-NN (Euclidean)", 0),
    "pca_1nn_drop3": ("Eigenfaces 1-NN (Drop top 3 PCs)", 3),
}


@dataclass
class FittedRecognizer:
    """One fitted Euclidean 1-NN classifier and the projection settings from M4 CV."""

    label: str
    k: int
    drop_first: int
    classifier: NearestNeighborClassifier

    @classmethod
    def fit(
        cls,
        eigenfaces: EigenfacesModel,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        label: str,
        k: int,
        drop_first: int = 0,
        #the method is expected to return an object belonging to the FittedRecognizer class.
    ) -> FittedRecognizer:
        coordinates = eigenfaces.project(X_train, k=k, drop_first=drop_first)
        classifier = NearestNeighborClassifier().fit(coordinates, y_train)
        return cls(label, k, drop_first, classifier)

    def score(
        self, eigenfaces: EigenfacesModel, X_query: np.ndarray, y_true: np.ndarray
    ) -> float:
        coordinates = eigenfaces.project(X_query, k=self.k, drop_first=self.drop_first)
        return self.classifier.score(coordinates, y_true)

    def settings(self) -> dict:
        return {
            "label": self.label,
            "k": self.k,
            "drop_first": self.drop_first,
        }


@dataclass
class M4ModelBundle:
    """Two recognizers sharing one PCA basis, with their held-out test set."""

    dataset_name: str
    seed: int
    eigenfaces: EigenfacesModel
    models: dict[str, FittedRecognizer]
    X_test: np.ndarray
    y_test: np.ndarray

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            pickle.dump(self, file, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> M4ModelBundle:
        """Load the model bundle produced locally by the current M1–M4 runner."""
        rebuild = "Run python scripts/02_run_m1_to_m4.py to generate the current bundle."
        if not path.is_file():
            raise FileNotFoundError(f"Saved M4 models are missing. {rebuild}")
        with path.open("rb") as file:
            bundle = pickle.load(file)
        if not isinstance(bundle, cls):
            raise ValueError(f"Not an M4 model bundle: {path}")
        if bundle.models.keys() != MODEL_VARIANTS.keys():
            raise ValueError(f"Saved M4 models use an earlier experiment configuration. {rebuild}")
        return bundle
