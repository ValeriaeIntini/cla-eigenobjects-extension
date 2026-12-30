"""Prepare two matched Mandrillus datasets: standard grayscale and exposure-normalized.

Both archives use the same images, ordering, labels, and acquisition dates.
No dataset-wide statistics are estimated before splitting.
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from PIL import Image

DESKTOP = Path.home() / "Desktop"


def normalize_illumination(X: np.ndarray, clip: float = 3.0) -> np.ndarray:
    """Per-image standardization, with a fixed [-clip,+clip] to [0,1] mapping.

    X contains one flattened grayscale image per row. Normalization uses only
    pixels of that image; it does not learn from the rest of the dataset.
    Use this exact function for the normalized Olivetti comparison as well.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or clip <= 0:
        raise ValueError("Expected a 2D image matrix and a positive clip value.")
    centered = X - X.mean(axis=1, keepdims=True)
    z = centered / np.maximum(X.std(axis=1, keepdims=True), 1e-8)
    return (np.clip(z, -clip, clip) + clip) / (2 * clip)


def preprocess_image(path: Path, image_size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as img:
        gray = img.convert("L").resize(image_size, Image.Resampling.LANCZOS)
        return (np.asarray(gray, dtype=np.float64) / 255.0).ravel()


def save_preview(vector: np.ndarray, size: tuple[int, int], path: Path) -> None:
    """Save an 8-bit view of the float64 vector without altering the data matrix."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    pixels = np.rint(vector.reshape(h, w) * 255).astype(np.uint8)
    Image.fromarray(pixels).save(path)


def preprocess_dataset(root: Path, destination: Path,
                       image_size: tuple[int, int] = (64, 64),
                       n_individuals: int = 40, images_per_individual: int = 10,
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Use every approved image exactly once; verify the balanced manifest."""
    root, destination = Path(root), Path(destination)
    if not root.is_dir():
        raise FileNotFoundError(root)
    if min(image_size) < 1:
        raise ValueError("Image dimensions must be positive.")
    metadata = pd.read_csv(root / "selected_metadata.csv", dtype={"Id": str}, parse_dates=["Shootdate"])
    metadata["relative_path"] = [str(Path(identity) / (Path(name).stem + ".png"))
                                 for identity, name in zip(metadata["Id"], metadata["Photo_Name"])]
    counts = metadata.groupby("Id").size()
    dates = metadata.groupby("Id")["Shootdate"].nunique()
    if (len(counts) != n_individuals or not counts.eq(images_per_individual).all()
            or not dates.eq(images_per_individual).all() or metadata["relative_path"].duplicated().any()):
        raise ValueError("Expected 40 distinct individuals with 10 distinct-date images each.")
    # Detect accidental omissions or extra manually added images.
    expected = set(metadata["relative_path"])
    found = {str(p.relative_to(root)) for p in root.glob("*/*.png") if p.is_file()}
    if expected != found:
        raise ValueError(f"Folder does not match manifest (missing {len(expected - found)}, extra {len(found - expected)}).")
    metadata = metadata.sort_values(["Id", "relative_path"]).reset_index(drop=True)
    paths = metadata["relative_path"].to_numpy(dtype=str)
    y = metadata["Id"].to_numpy(dtype=str)
    dates = metadata["Shootdate"].dt.strftime("%Y-%m-%d").to_numpy(dtype=str)
    X = np.stack([preprocess_image(root / p, image_size) for p in paths])
    X_normalized = normalize_illumination(X)
    destination.mkdir(parents=True, exist_ok=False)
    for path, raw, normalized in zip(paths, X, X_normalized):
        save_preview(raw, image_size, destination / "raw" / path)
        save_preview(normalized, image_size, destination / "normalized" / path)
    metadata.to_csv(destination / "selected_metadata.csv", index=False)
    return X, X_normalized, y, paths, dates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DESKTOP / "Mandrillus_expB")
    parser.add_argument("--destination", type=Path, default=DESKTOP / "Mandrillus_preprocessedB")
    parser.add_argument("--raw-output", type=Path, default=DESKTOP / "mandrillus_preprocessedB.npz")
    parser.add_argument("--normalized-output", type=Path, default=DESKTOP / "mandrillus_preprocessedB_normalized.npz")
    parser.add_argument("--size", type=int, default=64)
    args = parser.parse_args()
    if args.raw_output.resolve() == args.normalized_output.resolve():
        raise ValueError("The two output paths must be different.")
    for p in (args.raw_output, args.normalized_output):
        if p.suffix.lower() != ".npz":
            raise ValueError("Archive output names must end in .npz.")
        if p.exists():
            raise FileExistsError(f"Choose a new output path instead of overwriting {p}")
    X, X_norm, y, paths, dates = preprocess_dataset(args.root, args.destination, (args.size, args.size))
    for p, values, description in (
        (args.raw_output, X, "grayscale, LANCZOS, intensities in [0,1]"),
        (args.normalized_output, X_norm, "same grayscale images, per-image z-score, clipped at +/-3 sigma, mapped to [0,1]"),
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, X=values, y=y, image_paths=paths, shoot_dates=dates,
                            image_shape=np.array([args.size, args.size]), preprocessing=np.array(description))
        print(f"{p}: X={values.shape}, y={y.shape}, range=[{values.min():.3f}, {values.max():.3f}]")
    print(f"Individuals: {len(np.unique(y))}; previews: {args.destination}")


if __name__ == "__main__":
    main()
