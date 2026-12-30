"""Preprocess the COIL-100 subset for the PCA / 1-NN recognition pipeline."""

from argparse import ArgumentParser
from pathlib import Path
import re

import numpy as np
from PIL import Image


EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
FOLDER_PATTERN = re.compile(r"obj(\d+)", re.IGNORECASE)
FILENAME_PATTERN = re.compile(r"obj(\d+)__(\d+)", re.IGNORECASE)
VALID_ANGLES = set(range(0, 360, 5))


def preprocess_image(
    path: Path,
    image_size: tuple[int, int] = (64, 64),
) -> np.ndarray:
    """Convert one image into a flattened float64 vector in [0, 1]."""

    # image_size is (width, height), as expected by Pillow.
    with Image.open(path) as img:
        img = img.convert("L")
        img = img.resize(image_size, Image.Resampling.LANCZOS)
        img_array = np.asarray(img, dtype=np.float64) / 255.0

    return img_array.ravel()


def preprocess_dataset(
    root: Path,
    image_size: tuple[int, int] = (64, 64),
    n_objects: int = 40,
    images_per_object: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Preprocess every image chosen by datafiltering.py, without resampling."""

    root = Path(root).expanduser().resolve()

    if not root.is_dir():
        raise FileNotFoundError(f"Subset directory not found: {root}")

    if min(image_size) < 1:
        raise ValueError("Image dimensions must be positive.")

    if not 1 <= n_objects <= 100 or not 1 <= images_per_object <= 72:
        raise ValueError("Expected 1-100 objects and 1-72 images per object.")

    # Identify the object folders and sort numerically by object ID.
    folders = {}

    for folder in root.iterdir():
        if not folder.is_dir():
            continue

        match = FOLDER_PATTERN.fullmatch(folder.name)

        if match is None:
            continue

        object_id = int(match.group(1))

        if not 1 <= object_id <= 100 or object_id in folders:
            raise ValueError(f"Invalid or duplicate object folder: {folder}")

        folders[object_id] = folder

    if len(folders) != n_objects:
        raise ValueError(f"Expected {n_objects} objects, found {len(folders)}.")

    X = []
    y = []
    angles = []
    image_paths = []

    for object_id, folder in sorted(folders.items()):
        views = {}

        for path in sorted(folder.iterdir()):
            if (not path.is_file() or path.suffix.lower() not in EXTENSIONS
                    or path.name.startswith(".")):
                continue

            match = FILENAME_PATTERN.fullmatch(path.stem)

            if match is None or int(match.group(1)) != object_id:
                raise ValueError(f"Image filename does not match object folder: {path}")

            angle = int(match.group(2))

            if angle not in VALID_ANGLES or angle in views:
                raise ValueError(f"Invalid or duplicate viewing angle: {path}")

            views[angle] = path

        if len(views) != images_per_object:
            raise ValueError(
                f"{folder.name}: expected {images_per_object} images, "
                f"found {len(views)}."
            )

        for angle, path in sorted(views.items()):
            # A corrupted image should stop preprocessing rather than silently
            # produce an unbalanced dataset.
            try:
                vector = preprocess_image(path, image_size)
            except (OSError, ValueError) as error:
                raise ValueError(f"Could not preprocess {path}: {error}") from error

            X.append(vector)
            y.append(f"obj{object_id}")
            angles.append(angle)
            image_paths.append(path.relative_to(root).as_posix())

    # Each row of X represents one image and each entry of y its object ID.
    return (
        np.stack(X),
        np.array(y),
        np.array(angles, dtype=np.int64),
        np.array(image_paths),
    )


def save_preview_images(
    X: np.ndarray,
    y: np.ndarray,
    angles: np.ndarray,
    image_shape: tuple[int, int],
    destination: Path,
) -> None:
    """Optionally save the preprocessed grayscale images for inspection."""

    destination.mkdir(parents=True, exist_ok=False)

    for vector, label, angle in zip(X, y, angles):
        folder = destination / str(label)
        folder.mkdir(exist_ok=True)

        # Reverse the flattening and convert [0, 1] back to 8-bit pixels.
        img_array = np.rint(vector.reshape(image_shape) * 255).astype(np.uint8)
        Image.fromarray(img_array).save(folder / f"{label}__{angle}.png")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=Path.home() / "Desktop" / "coil100_subset",
    )
    parser.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=Path.home() / "Desktop" / "coil100_preprocessed.npz",
    )
    parser.add_argument("--size", type=int, default=64, help="Square image side in pixels.")
    parser.add_argument("--objects", type=int, default=40)
    parser.add_argument("--images-per-object", type=int, default=10)
    parser.add_argument(
        "--preview-dir",
        type=Path,
        help="Optional directory for preprocessed PNG images.",
    )
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    preview_dir = (
        args.preview_dir.expanduser().resolve() if args.preview_dir else None
    )

    if output.suffix != ".npz":
        raise ValueError("Output filename must end in .npz.")

    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")

    if preview_dir is not None:
        if preview_dir.exists():
            raise FileExistsError(f"Preview directory already exists: {preview_dir}")
        if root == preview_dir or root in preview_dir.parents:
            raise ValueError("Choose a preview directory outside the input dataset.")
        if output == preview_dir or preview_dir in output.parents or output in preview_dir.parents:
            raise ValueError("Choose separate paths for the NPZ and preview directory.")

    image_size = (args.size, args.size)
    # NumPy image shape is (height, width).
    image_shape = (image_size[1], image_size[0])

    X, y, angles, image_paths = preprocess_dataset(
        root=root,
        image_size=image_size,
        n_objects=args.objects,
        images_per_object=args.images_per_object,
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    # Store metadata alongside the feature matrix and the identity labels.
    np.savez_compressed(
        output,
        X=X,
        y=y,
        angles=angles,
        image_paths=image_paths,
        image_shape=np.array(image_shape, dtype=np.int64),
    )

    if preview_dir is not None:
        save_preview_images(X, y, angles, image_shape, preview_dir)
        print(f"Preprocessed PNG images saved to: {preview_dir}")

    print(f"Number of objects: {len(np.unique(y))}")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"Image shape: {image_shape}")
    print(f"Data type: {X.dtype}")
    print(f"Pixel range: [{X.min():.4f}, {X.max():.4f}]")
    print(f"Preprocessed dataset saved to: {output}")
