from pathlib import Path
from collections import Counter

import pandas as pd
from PIL import Image

root = Path.home() / "Desktop" / "DogFaceNet_224resized"

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

records = []
dimensions = Counter()
modes = Counter()
corrupted = []


#let's check if the images are valid
for folder in sorted(root.iterdir()):
    if folder.is_dir():

        images = [
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
                ]

        #if the list is empty: skips the rest of the current iteration of the loop and moves directly to the next iteration.
        if not images:
            continue

        n_valid = 0

        for path in images:
            try:
                with Image.open(path) as img:
                    img.load()
                    dimensions[img.size] += 1
                    modes[img.mode] += 1
                    n_valid += 1

            except (OSError, ValueError):
                corrupted.append(path)

        records.append({
            "dog_id": folder.name,
            "n_images": len(images),
            "n_valid_images": n_valid
    })


        
df = pd.DataFrame(records)

print("Number of dogs:", len(records))
print("First five dogs:", records[:5])

df = pd.DataFrame(records)
print(df.shape)


#other experimets: 
def select_subset(individuals: int, images_per_folder: int):
    #let's see how many images for dog we have
    #for n in [5, 10, 20, 12]:
    #    print(f"At least {n} images: {(df.n_images >= n).sum()} dogs")

    #let's pick the subset of folders with at least 10 images
    eligible = df[df.n_images >= images_per_folder]
    #selected = eligible.sample(n = individuals, random_state = 42)

    #select is a dataframe containg only the selected samples
    #print(selected["identity"].count())

    return eligible


def converting_in_gray_scale(root: Path) -> pd.DataFrame:

    records = []

    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue

        for img_path in folder.iterdir():
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            with Image.open(img_path) as img:
                gray = img.convert("L")
                gray_array = np.array(gray)

            records.append({
                "dog_id": folder.name,
                "image": gray_array
            })

    return pd.DataFrame(records)
