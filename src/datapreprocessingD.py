
from pathlib import Path
import random

import numpy as np
from PIL import Image
import cv2


extensions = {".jpg", ".jpeg", ".png", ".bmp",
              ".webp", ".tif", ".tiff"}

def preprocess_image(
    path: Path,
    image_size: tuple[int, int],
    output_path: Path | None = None,
    eyes: tuple | None = None
) -> np.ndarray:

    with Image.open(path) as img:

        # Convert to grayscale
        img = img.convert("L")

        # Additional facial alignment, if landmarks are available
        if eyes is not None:

            img = align_face(
                img,
                eyes[0],
                eyes[1],
                image_size
            )

        else:
            img = img.resize(
                image_size,
                Image.Resampling.LANCZOS
            )

        # Pixel normalization
        img_array = np.array(img, dtype=np.float64) / 255.0

        # Illumination normalization
        img_array = normalize_illumination(img_array)

        # Save the normalized image for visual inspection
        if output_path is not None:





            pixels = np.rint(
                img_array * 255
            ).astype(np.uint8)

            Image.fromarray(pixels).save(
                output_path,
                format="PNG"
            )

    return img_array.ravel()

def preprocess_dataset(
    root: Path,
    destination: Path,
    images_per_dog: int = 10,
    image_size: tuple[int, int] = (64, 64),
    seed: int = 42,
    realign: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    root = Path(root)
    destination = Path(destination)

    if not root.is_dir():
        raise FileNotFoundError(f"Dataset not found: {root}")

    destination.mkdir(parents=True, exist_ok=False)

    rng = random.Random(seed)

    X = []
    y = []
    image_paths = []

    for folder in sorted(root.iterdir()):

        if not folder.is_dir():
            continue

        images = [
            path for path in sorted(folder.iterdir())
            if path.is_file()
            and path.suffix.lower() in extensions
        ]

        if len(images) < images_per_dog:
            raise ValueError(f"{folder.name} has too few images.")

        selected_images = sorted(
            rng.sample(images, images_per_dog)
        )

        new_folder = destination / folder.name
        new_folder.mkdir()

        for path in selected_images:

            output_path = new_folder / (path.stem + ".png")

            if realign:
                eyes = get_eye_landmarks(path)
            else:
                eyes = None

            X.append(
                preprocess_image(
                    path,
                    image_size,
                    output_path,
                    eyes=eyes
                )
            )

            y.append(folder.name)
            image_paths.append(str(path.relative_to(root)))

    if not X:
        raise ValueError("No dog images found.")

    return np.stack(X), np.array(y), np.array(image_paths)

def normalize_illumination(img_array: np.ndarray) -> np.ndarray:

    mean = img_array.mean()
    std = img_array.std()

    normalized = (img_array - mean) / (std + 1e-8)

    # Clip extreme values
    normalized = np.clip(normalized, -3, 3)

    # Map intensities back to [0, 1]
    normalized = (normalized + 3) / 6

    return normalized

def align_face(
    img: Image.Image,
    left_eye: tuple[float, float],
    right_eye: tuple[float, float],
    image_size: tuple[int, int]
) -> Image.Image:

    left = np.array(left_eye, dtype=np.float64)
    right = np.array(right_eye, dtype=np.float64)

    dx, dy = right - left

    # Rotation angle
    angle = np.degrees(np.arctan2(dy, dx))

    # Distance between eyes
    eye_distance = np.linalg.norm(right - left)

    if eye_distance < 1:
        raise ValueError("Invalid eye landmarks.")

    width, height = image_size

    # Desired distance between eyes
    desired_distance = 0.40 * width

    scale = desired_distance / eye_distance

    # Midpoint between eyes
    center = (left + right) / 2

    # Transformation matrix
    M = cv2.getRotationMatrix2D(
        tuple(center), angle, scale
    )

    # Desired position of the midpoint
    M[0, 2] += width * 0.50 - center[0]
    M[1, 2] += height * 0.35 - center[1]

    aligned = cv2.warpAffine(
        np.array(img),
        M,
        image_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )

    return Image.fromarray(aligned)

if __name__ == "__main__":

    root = Path.home() / "Desktop" / "expA"

    destination = Path.home() / "Desktop" / "preprocessed_normalized"

    X, y, image_paths = preprocess_dataset(
        root,
        destination,
        image_size=(64, 64),
        realign=False
    )

    output = Path.home() / "Desktop" / "preprocessed_normalized.npz"

    np.savez_compressed(
        output,
        X=X,
        y=y,
        image_paths=image_paths
    )

    print("Number of dogs:", len(np.unique(y)))
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Pixel range:", X.min(), X.max())
    print("Images saved to:", destination)
    print("Matrices saved to:", output)

