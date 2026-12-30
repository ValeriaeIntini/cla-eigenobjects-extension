"""
M1: Dataset loading and leakage-free splitting utilities for CLA Project 8.

Supports:
  - Dog faces (AT&T / ORL): 400 aligned 64x64 grayscale faces, 40 dog individuals x 10.

  - Labeled Faces in the Wild (LFW): unconstrained real-world faces for difficult-case
    and scaling experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
from sklearn.datasets import fetch_lfw_people, fetch_olivetti_faces
from sklearn.model_selection import StratifiedKFold, train_test_split


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@dataclass(frozen=True)
class FaceDataset:
    """Container for a vectorized grayscale face dataset."""

    name: str
    X: np.ndarray            # shape (N, d), float64 in [0, 1]
    y: np.ndarray            # shape (N,), integer subject labels
    image_shape: Tuple[int, int]
    target_names: Tuple[str, ...]
    preprocessing: str

    #Returns the number of images, corresponding to the number of rows of X
    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    #Return the number of features, corresponding to the number of columns of X
    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    #Return the number of dog subjects
    @property
    def n_subjects(self) -> int:
        return int(len(np.unique(self.y)))


@dataclass(frozen=True)
class SplitData:
    """Development photos for cross-validation and a reserved test set."""

    #Stores the data of the dataset splitting 
    X_dev: np.ndarray
    y_dev: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    seed: int

def load_olivetti(data_dir: Path | str = DEFAULT_DATA_DIR) -> FaceDataset:
    """Load the Olivetti Faces (AT&T / ORL) dataset in float64 [0, 1]."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    raw = fetch_olivetti_faces(data_home=str(data_dir), shuffle=False)
    #extract images and labels
    X = raw.data.astype(np.float64)
    y = raw.target.astype(np.int64)
    h, w = raw.images.shape[1:]
    names = tuple(f"subject_{i:02d}" for i in range(len(np.unique(y))))
    return FaceDataset(
        name="Olivetti Faces (AT&T / ORL)",
        X=X,
        y=y,
        image_shape=(int(h), int(w)),
        target_names=names,
        preprocessing=(
            "Aligned 64x64 grayscale faces (scikit-learn downsampled version of the "
            "92x112 AT&T/ORL portraits), intensities scaled to [0, 1], float64."
        ),
    )


def load_dogs(
    data_dir: Path | str = Path.home() / "Desktop" / "preprocessed.npz"
) -> FaceDataset:

    """Load the preprocessed DogFaceNet dataset."""

    data_dir = Path(data_dir)

    # Extract images and labels
    with np.load(data_dir) as raw:
        X = raw["X"].astype(np.float64)
        labels = raw["y"]

    # Convert string labels into integer labels
    names, y = np.unique(labels, return_inverse=True)
    names = tuple(names)

    # Recover the image dimensions
    h = w = int(np.sqrt(X.shape[1]))

    return FaceDataset(
        name="DogFaceNet",
        X=X,
        y=y,
        image_shape=(h, w),
        target_names=names,
        preprocessing=(
            f"Grayscale images resized to {h}x{w}, "
            "pixel intensities normalized to [0, 1], float64."
        ),
    )

def load_mandrillus(
    data_dir: Path | str = Path.home() / "Desktop" / "mandrillus_preprocessed.npz"
) -> FaceDataset:

    """Load the preprocessed Mandrillus Face Dataset."""

    data_dir = Path(data_dir)


    # Extract images and labels
    with np.load(data_dir) as raw:
        X = raw["X"].astype(np.float64)
        labels = raw["y"]

    # Convert string labels into integer labels
    names, y = np.unique(labels, return_inverse=True)
    names = tuple(names)

    # Recover the image dimensions
    h = w = int(np.sqrt(X.shape[1]))

    return FaceDataset(
        name="Mandrillus",
        X=X,
        y=y,
        image_shape=(h, w),
        target_names=names,
        preprocessing=(
                 "Aligned frontal faces, converted to grayscale, "
            "resized to 64x64 pixels, "
            "intensities normalized to [0, 1], float64."
        ),
    )

def load_objects(
    data_dir: Path | str = Path.home() / "Desktop" / "coil100_preprocessed.npz"
) -> FaceDataset:

    """Load the preprocessed Objects Face Dataset."""

    data_dir = Path(data_dir)


    # Extract images and labels
    with np.load(data_dir) as raw:
        X = raw["X"].astype(np.float64)
        labels = raw["y"]

    # Convert string labels into integer labels
    names, y = np.unique(labels, return_inverse=True)
    names = tuple(names)

    # Recover the image dimensions
    h = w = int(np.sqrt(X.shape[1]))

    return FaceDataset(
        name="Objects",
        X=X,
        y=y,
        image_shape=(h, w),
        target_names=names,
        preprocessing=(
                 "Aligned frontal faces, converted to grayscale, "
            "resized to 64x64 pixels, "
            "intensities normalized to [0, 1], float64."
        ),
    )

#The purpose of load_lfw() is to load a more challenging 
# human face dataset and convert it into the same standardized FaceDataset structure used throughout
#  your project.
#useful for computational scaling: M6
"""def load_lfw(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    min_faces_per_person: int = 50,
    resize: float = 0.5,
) -> FaceDataset:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    raw = fetch_lfw_people(
        data_home=str(data_dir),
        min_faces_per_person=min_faces_per_person,
        resize=resize,
    )
    X = raw.data.astype(np.float64)
    if X.max() > 1.0:
        X = X / 255.0
    y = raw.target.astype(np.int64)
    h, w = raw.images.shape[1:]
    names = tuple(str(name) for name in raw.target_names)
    return FaceDataset(
        name=f"LFW (min_faces={min_faces_per_person}, resize={resize})",
        X=X,
        y=y,
        image_shape=(int(h), int(w)),
        target_names=names,
        preprocessing=(
            f"Funneled grayscale crops resized by factor {resize} to {h}x{w}, "
            "intensities normalized to [0, 1], float64."
        ),
    )
    """


#load the dataset into development and test sets while preserving the proportion of each subject
def make_stratified_split(
    dataset: FaceDataset,
    test_size: float = 0.20,
    seed: int = 42,
) -> SplitData:
    """Reserve 2 of 10 photos per subject with the Olivetti defaults."""
    X_dev, X_test, y_dev, y_test = train_test_split(
        dataset.X,
        dataset.y,
        test_size=test_size,
        stratify=dataset.y,
        random_state=seed,
    )
    return SplitData(
        X_dev=X_dev,
        y_dev=y_dev,
        X_test=X_test,
        y_test=y_test,
        seed=seed,
    )


def iter_stratified_cv(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    n_splits: int = 4,
    seed: int = 42,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield stratified CV train/val index pairs inside the development set."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    yield from skf.split(X_dev, y_dev)


#M5 and M6
"""def add_left_right_lighting(
    X: np.ndarray, image_shape: tuple[int, int], strength: float = 0.30
) -> np.ndarray:
    h, w = image_shape
    ramp = np.linspace(-strength, strength, w)[np.newaxis, :]
    imgs = X.reshape(-1, h, w) + ramp[np.newaxis, :, :]
    return np.clip(imgs, 0.0, 1.0).reshape(X.shape)


def add_eye_occlusion(
    X: np.ndarray, image_shape: tuple[int, int], frac: float = 0.20
) -> np.ndarray:
    if not 0.0 <= frac <= 1.0:
        raise ValueError("frac must be between 0 and 1.")
    h, w = image_shape
    imgs = X.reshape(-1, h, w).copy()
    center = 0.35 * h
    start = max(0, int(round(center - frac * h / 2)))
    end = min(h, int(round(center + frac * h / 2)))
    imgs[:, start:end, :] = 0.0
    return imgs.reshape(X.shape)
"""

if __name__ == "__main__":

    #sanity check
    dataset = load_objects()

    print(dataset.name)
    print(dataset.n_samples)
    print(dataset.n_subjects)
    print(dataset.n_features)
    print(dataset.image_shape)
    print(dataset.target_names)