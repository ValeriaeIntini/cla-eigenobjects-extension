from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
import cv2


extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

#
def sharpness(img: Image.Image) -> float:
    gray = np.array(img.convert("L"))
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def get_valid_images(folder: Path) -> list[Path]:
    valid_images = []

    #iteration over the images of the folder
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue

        try:
            with Image.open(path) as img:
                img.load()
            
            valid_images.append(path)

        except (OSError, ValueError):
            continue

    return valid_images

#let's compute the threshold of the laplacian to discard the 10% of the images
def compute_threshold(root: Path, percentile: float = 10) -> float:

    scores = []

    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue

        for path in get_valid_images(folder):
            with Image.open(path) as img:
                scores.append(sharpness(img))

    threshold = np.percentile(scores, percentile)

    return threshold

def filter_dataset(
    root: Path,
    destination: Path,
    min_images: int = 10
) -> pd.DataFrame:

    if not root.is_dir():
        raise FileNotFoundError(f"Dataset not found: {root}")

    threshold = compute_threshold(root)
    destination.mkdir(exist_ok=False)

    records = []

    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue

        #select valid images
        valid_images = get_valid_images(folder)

        #select sharp images
        sharp_images = []

        for path in valid_images:
            with Image.open(path) as img:
                if sharpness(img) >= threshold:
                    sharp_images.append(path)

        if len(sharp_images) < min_images:
            continue

        new_folder = destination / folder.name
        new_folder.mkdir()

        for path in sharp_images:
            shutil.copy2(path, new_folder / path.name)

        records.append({
            "dog_id": folder.name,
            "n_valid_images": len(sharp_images)
        })

    return pd.DataFrame(
        records,
        columns=["dog_id", "n_valid_images"]
    )

if __name__ == "__main__":
    root = Path("/Users/valeriaintini/Desktop/DogFaceNet_224resized")
    destination = Path("/Users/valeriaintini/Desktop/DogFaceNet_filtered")

    df = filter_dataset(root, destination, min_images=10)

    print("Eligible dogs:", len(df))
    print("Total copied images:", df["n_valid_images"].sum())
    print(df.head())
