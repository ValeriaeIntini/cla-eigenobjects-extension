"""Explore an extracted COIL-100 dataset without modifying any images."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import re

import pandas as pd
from PIL import Image


# Standard COIL-100 names: obj1__0.png, obj1__5.png, ..., obj100__355.png.
FILENAME_PATTERN = re.compile(r"obj(\d+)__(\d+)", re.IGNORECASE)
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
EXPECTED_OBJECTS = set(range(1, 101))
EXPECTED_ANGLES = set(range(0, 360, 5))


def explore_dataset(root: Path) -> pd.DataFrame:
    root = Path(root).expanduser()

    if not root.is_dir():
        raise ValueError(f"Dataset directory not found: {root}")

    objects = defaultdict(list)
    dimensions = Counter()
    modes = Counter()
    corrupted = []
    unrecognized = []

    # Unlike DogFaceNet, the object identity and angle are in the filename.
    # rglob also works if the extracted images are inside a subfolder.
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        if any(part.startswith(".") or part == "__MACOSX"
               for part in path.relative_to(root).parts):
            continue

        match = FILENAME_PATTERN.fullmatch(path.stem)

        if match is None:
            unrecognized.append(path)
            continue

        object_id = int(match.group(1))
        angle = int(match.group(2))

        objects[object_id].append((path, angle))

    records = []

    # Check all recognized images, grouped by object identity.
    for object_id, images in sorted(objects.items()):
        valid_angles = Counter()
        n_valid = 0

        for path, angle in images:
            try:
                with Image.open(path) as img:
                    img.load()  # Force decoding to detect corrupted images.
                    dimensions[img.size] += 1
                    modes[img.mode] += 1

                n_valid += 1
                valid_angles[angle] += 1

            except (OSError, ValueError) as error:
                corrupted.append((path, str(error)))

        missing_angles = sorted(EXPECTED_ANGLES - set(valid_angles))
        unexpected_angles = sorted(set(valid_angles) - EXPECTED_ANGLES)
        duplicate_angles = sorted(
            angle for angle, count in valid_angles.items() if count > 1
        )

        records.append({
            "object_id": object_id,
            "n_images": len(images),
            "n_valid_images": n_valid,
            "n_unique_angles": len(valid_angles),
            "missing_angles": missing_angles,
            "unexpected_angles": unexpected_angles,
            "duplicate_angles": duplicate_angles,
        })

    df = pd.DataFrame(records, columns=[
        "object_id", "n_images", "n_valid_images", "n_unique_angles",
        "missing_angles", "unexpected_angles", "duplicate_angles",
    ])

    print("\nCOIL-100 DATASET EXPLORATION")
    print(f"Dataset directory: {root}")
    print(f"Number of objects: {len(df)} / {len(EXPECTED_OBJECTS)}")
    print(f"Total recognized images: {df['n_images'].sum()}")
    print(f"Total valid images: {df['n_valid_images'].sum()}")
    print(f"Corrupted images: {len(corrupted)}")
    print(f"Unrecognized image filenames: {len(unrecognized)}")

    if df.empty:
        print("\nNo COIL-100 images found. Check the directory and filenames.")
        return df

    print("\nFirst five objects:")
    print(df[["object_id", "n_images", "n_valid_images", "n_unique_angles"]]
          .head().to_string(index=False))

    print("\nNumber of images per object:")
    print(df["n_images"].describe().to_string())

    print("\nDistribution of valid image counts:")
    print(df["n_valid_images"].value_counts().sort_index().to_string())

    print("\nImage dimensions (width, height):")
    for size, count in dimensions.most_common():
        print(f"  {size}: {count}")

    print("\nImage modes:")
    for mode, count in modes.most_common():
        print(f"  {mode}: {count}")

    print("\nMissing object IDs:", sorted(EXPECTED_OBJECTS - set(objects)))
    print("Unexpected object IDs:", sorted(set(objects) - EXPECTED_OBJECTS))

    complete = df[
        df["object_id"].isin(EXPECTED_OBJECTS)
        & (df["n_images"] == len(EXPECTED_ANGLES))
        & (df["n_valid_images"] == len(EXPECTED_ANGLES))
        & df["missing_angles"].map(lambda angles: not angles)
        & df["unexpected_angles"].map(lambda angles: not angles)
        & df["duplicate_angles"].map(lambda angles: not angles)
    ]
    print(f"Complete objects (all 72 valid views): {len(complete)}")

    incomplete = df.loc[~df.index.isin(complete.index)]
    if not incomplete.empty:
        print("\nObjects with incomplete or unexpected views:")
        for row in incomplete.itertuples(index=False):
            print(f"  Object {row.object_id}: {row.n_valid_images}/{row.n_images} valid; "
                  f"{len(row.missing_angles)} missing angles; "
                  f"unexpected={row.unexpected_angles}; duplicates={row.duplicate_angles}")

    if corrupted:
        print("\nCorrupted files:")
        for path, error in corrupted:
            print(f"  {path.relative_to(root)}: {error}")

    if unrecognized:
        print("\nUnrecognized filenames (excluded from object counts):")
        for path in unrecognized:
            print(f"  {path.relative_to(root)}")

    return df


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=Path.home() / "Desktop" / "coil-100",
        help="Path to the extracted dataset folder.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        help="Optional path for saving the per-object summary as CSV.",
    )
    args = parser.parse_args()

    df = explore_dataset(args.root)

    if args.csv is not None:
        df.to_csv(args.csv, index=False)
        print(f"\nSummary saved to {args.csv}")
