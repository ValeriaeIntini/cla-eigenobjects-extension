"""Create a balanced subset of COIL-100: 40 objects x 10 views by default."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import csv
import random
import re
import shutil

from PIL import Image


FILENAME_PATTERN = re.compile(r"obj(\d+)__(\d+)", re.IGNORECASE)
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
ALL_ANGLES = list(range(0, 360, 5))


def get_selected_angles(images_per_object: int = 10) -> list[int]:
    """Choose approximately equally spaced views over one full rotation."""

    if not 1 <= images_per_object <= len(ALL_ANGLES):
        raise ValueError("images_per_object must be between 1 and 72.")

    # COIL-100 has 72 available viewing angles, at intervals of 5 degrees.
    indices = [
        round(i * len(ALL_ANGLES) / images_per_object)
        for i in range(images_per_object)
    ]

    return [ALL_ANGLES[i] for i in indices]


def get_valid_images(root: Path, angles: list[int]) -> dict[int, dict[int, Path]]:
    """Return one valid image per requested angle for each object."""

    objects = defaultdict(dict)

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue

        # Ignore hidden files and macOS ZIP metadata.
        if any(part.startswith(".") or part == "__MACOSX"
               for part in path.relative_to(root).parts):
            continue

        match = FILENAME_PATTERN.fullmatch(path.stem)

        if match is None:
            continue

        object_id = int(match.group(1))
        angle = int(match.group(2))

        if not 1 <= object_id <= 100 or angle not in angles:
            continue

        # Do not select multiple files representing the same object and angle.
        if angle in objects[object_id]:
            continue

        try:
            with Image.open(path) as img:
                img.load()  # Check that the image can actually be decoded.

        except (OSError, ValueError):
            print(f"Skipping corrupted image: {path}")
            continue

        objects[object_id][angle] = path

    return dict(objects)


def filter_dataset(
    root: Path,
    destination: Path,
    n_objects: int = 40,
    images_per_object: int = 10,
    seed: int = 42,
) -> list[int]:
    """Select distinct identities and copy the same evenly spaced views."""

    root = Path(root).expanduser().resolve()
    destination = Path(destination).expanduser().resolve()

    if not root.is_dir():
        raise FileNotFoundError(f"Dataset not found: {root}")

    if not 1 <= n_objects <= 100:
        raise ValueError("n_objects must be between 1 and 100.")

    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")

    if root == destination or root in destination.parents:
        raise ValueError("Choose a destination outside the original dataset.")

    angles = get_selected_angles(images_per_object)

    # Keep only objects with a valid image at every requested viewing angle.
    objects = get_valid_images(root, angles)

    eligible = sorted(
        object_id for object_id, views in objects.items()
        if all(angle in views for angle in angles)
    )

    if len(eligible) < n_objects:
        raise ValueError(
            f"Only {len(eligible)} objects have all {images_per_object} "
            f"required views; {n_objects} are needed. No files copied."
        )

    # Sample object IDs without replacement, using a fixed random seed.
    rng = random.Random(seed)
    selected_ids = sorted(rng.sample(eligible, n_objects))

    # Organize the selected images into one folder per object identity.
    destination.mkdir(parents=True, exist_ok=False)
    manifest_path = destination / "selected_images.csv"

    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["object_id", "angle", "source_path", "output_path"])

        for object_id in selected_ids:
            object_folder = destination / f"obj{object_id}"
            object_folder.mkdir()

            for angle in angles:
                source = objects[object_id][angle]
                output = object_folder / source.name

                # Copy the original image without changing its pixel values.
                shutil.copy2(source, output)

                writer.writerow([
                    object_id,
                    angle,
                    source.relative_to(root).as_posix(),
                    output.relative_to(destination).as_posix(),
                ])

    print(f"Eligible objects: {len(eligible)}")
    print(f"Selected objects: {len(selected_ids)}")
    print(f"Images per object: {images_per_object}")
    print(f"Total images: {len(selected_ids) * images_per_object}")
    print(f"Selected object IDs: {selected_ids}")
    print(f"Selected angles: {angles}")
    print(f"Random seed: {seed}")
    print(f"Subset saved to: {destination}")
    print(f"Selection manifest: {manifest_path}")

    return selected_ids


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)

    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=Path.home() / "Desktop" / "coil-100",
    )
    parser.add_argument(
        "destination",
        nargs="?",
        type=Path,
        default=Path.home() / "Desktop" / "coil100_subset",
    )
    parser.add_argument("--objects", type=int, default=40)
    parser.add_argument("--images-per-object", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    filter_dataset(
        root=args.root,
        destination=args.destination,
        n_objects=args.objects,
        images_per_object=args.images_per_object,
        seed=args.seed,
    )
