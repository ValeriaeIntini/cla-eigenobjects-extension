"""Mandrillus: quality filtering, deterministic selection and visual review.

Run once to generate the contact sheets. Put unsuitable Photo_Name values in
rejected_photos.txt (one per line), then rerun. After inspecting the final
selection, run with --finalize to export the approved grayscale images.
"""
from pathlib import Path
import argparse
import math

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

DESKTOP = Path.home() / "Desktop"
MIN_AGE = 5.0
N_INDIVIDUALS = 40
IMAGES_PER_INDIVIDUAL = 10
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def filter_metadata(metadata_path: Path, min_age: float = MIN_AGE) -> pd.DataFrame:
    """Use metadata only: frontal, highest annotated quality, age at acquisition."""
    df = pd.read_csv(metadata_path)
    required = {"Photo_Name", "Id", "FaceView", "FaceQual", "Shootdate", "dob"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {required - set(df.columns)}")
    df = df[(df["FaceView"] == 1) & (df["FaceQual"] == 3)].copy()
    df["Shootdate"] = pd.to_datetime(df["Shootdate"], errors="coerce").dt.normalize()
    df["dob"] = pd.to_datetime(df["dob"], errors="coerce")
    df = df.dropna(subset=["Photo_Name", "Id", "Shootdate", "dob"])
    df["age_years"] = (df["Shootdate"] - df["dob"]).dt.days / 365.25
    df = df[df["age_years"] >= min_age].copy()
    if df["Photo_Name"].duplicated().any():
        raise ValueError("Duplicate filenames in the metadata.")
    return df.reset_index(drop=True)


def count_eligible(df: pd.DataFrame, per_individual: int = IMAGES_PER_INDIVIDUAL) -> int:
    return int((df.groupby("Id")["Shootdate"].nunique() >= per_individual).sum())


def image_index(root: Path, filenames: set[str]) -> dict[str, Path]:
    """Find the original images even if the image directory has subfolders."""
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    paths = {}
    for path in root.rglob("*"):
        if (path.is_file() and path.suffix.lower() in EXTENSIONS
                and path.name in filenames):
            if path.name in paths:
                raise ValueError(f"Ambiguous filename in source directory: {path.name}")
            paths[path.name] = path
    return paths


def image_quality(path: Path) -> dict | None:
    """Check decoding, resolution, exposure, contrast and Laplacian sharpness.

    This is not a pose detector. Moderate exposure/contrast cutoffs are practical
    screening heuristics, not standardized thresholds for mandrills.
    """
    try:
        with Image.open(path) as img:
            img.load()
            width, height = img.size
            if min(width, height) < 64:
                return None
            gray = img.convert("L").resize((224, 224), Image.Resampling.LANCZOS)
            x = np.asarray(gray, dtype=np.float64) / 255.0
    except (OSError, ValueError):
        return None
    mean = float(x.mean())
    contrast = float(x.std())
    saturation = float(((x <= 2 / 255) | (x >= 253 / 255)).mean())
    # Broad screening: virtually black/white, flat or heavily clipped images.
    if not 0.10 <= mean <= 0.90 or contrast < 0.04 or saturation > 0.30:
        return None
    lap = (4 * x[1:-1, 1:-1] - x[:-2, 1:-1] - x[2:, 1:-1]
           - x[1:-1, :-2] - x[1:-1, 2:])
    return {"width": width, "height": height, "brightness": mean,
            "contrast": contrast, "saturated_fraction": saturation,
            "sharpness": float(lap.var())}


def read_rejections(path: Path) -> set[str]:
    if not path.exists():
        path.write_text("# Add one rejected original filename per line.\n", encoding="utf-8")
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")}


def filter_images(df: pd.DataFrame, root: Path, rejected: set[str],
                  blur_percentile: float = 10.0) -> pd.DataFrame:
    """Check actual files, then discard the bottom percentile of sharpness."""
    if not 0 <= blur_percentile < 100:
        raise ValueError("blur_percentile must be in [0, 100).")
    # Compute the blur cutoff before manual exclusions, so rerunning visual
    # review does not change the meaning of the automatic threshold.
    paths = image_index(root, set(df["Photo_Name"]))
    records = []
    for row in df.to_dict("records"):
        path = paths.get(row["Photo_Name"])
        if path is None:
            continue
        quality = image_quality(path)
        if quality is not None:
            records.append({**row, **quality, "source_path": str(path.relative_to(root))})
    if not records:
        raise ValueError("No valid images found. Check the dataset path and quality filters.")
    valid = pd.DataFrame(records)
    threshold = float(np.percentile(valid["sharpness"], blur_percentile))
    print(f"Decoded and passed exposure/contrast checks: {len(valid)}")
    print(f"Laplacian-variance cutoff (p{blur_percentile:g}): {threshold:.6g}")
    valid = valid[(valid["sharpness"] >= threshold)
                  & (~valid["Photo_Name"].isin(rejected))].copy()
    print(f"Images after blur and manual-rejection filters: {len(valid)}")
    return valid


def select_individuals(df: pd.DataFrame, n_individuals: int = N_INDIVIDUALS,
                       images_per_individual: int = IMAGES_PER_INDIVIDUAL) -> pd.DataFrame:
    """One sharpest image per date, shortest 10-date window, top 40 identities.

    Selection never uses classification accuracy or between-individual distances.
    """
    if min(n_individuals, images_per_individual) < 1:
        raise ValueError("Selection counts must be positive.")
    df = df.sort_values(["Id", "Shootdate", "sharpness", "saturated_fraction", "Photo_Name"],
                        ascending=[True, True, False, True, True])
    df = df.drop_duplicates(subset=["Id", "Shootdate"])
    candidates = []
    for identity, group in df.groupby("Id"):
        group = group.sort_values("Shootdate").reset_index(drop=True)
        if len(group) < images_per_individual:
            continue
        # All windows of consecutive, distinct acquisition dates.
        spans = (group["Shootdate"].shift(-(images_per_individual - 1))
                 - group["Shootdate"]).dt.days
        # For tied spans, choose the window with the highest average sharpness.
        starts = spans.index[spans == spans.min()]
        start = max(starts, key=lambda i: group.iloc[i:i + images_per_individual]["sharpness"].mean())
        selected = group.iloc[start:start + images_per_individual].copy()
        selected["date_span_days"] = int(spans.loc[start])
        candidates.append((int(spans.loc[start]), -float(selected["sharpness"].mean()),
                           identity, selected))
    candidates.sort(key=lambda item: item[:3])
    if len(candidates) < n_individuals:
        raise ValueError(f"Only {len(candidates)} eligible individuals; need {n_individuals}. "
                         "Check missing images and quality cutoffs; do not silently relax the protocol.")
    return pd.concat([item[3] for item in candidates[:n_individuals]], ignore_index=True)


def contact_sheets(selected: pd.DataFrame, root: Path, directory: Path) -> None:
    """Show actual original color images for manual pose/occlusion review."""
    directory.mkdir(parents=True, exist_ok=False)
    cols, tile_w, tile_h, thumb = 5, 226, 252, 208
    for identity, group in selected.groupby("Id"):
        rows = math.ceil(len(group) / cols)
        sheet = Image.new("RGB", (cols * tile_w, rows * tile_h + 27), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((8, 6), f"Individual {identity} | age at photo and filename", fill="black")
        for i, row in enumerate(group.itertuples(index=False)):
            x, y = (i % cols) * tile_w + 8, (i // cols) * tile_h + 27
            with Image.open(root / row.source_path) as img:
                photo = img.convert("RGB")
                photo.thumbnail((thumb, thumb), Image.Resampling.LANCZOS)
            sheet.paste(photo, (x + (thumb - photo.width) // 2, y))
            draw.text((x, y + thumb + 3), row.Photo_Name, fill="black")
            draw.text((x, y + thumb + 17), f"{row.age_years:.1f} years | {row.Shootdate:%Y-%m-%d}", fill="black")
        sheet.save(directory / f"individual_{identity}.png")


def finalize_selection(manifest: Path, root: Path, destination: Path,
                       rejected: set[str], min_age: float = MIN_AGE,
                       n_individuals: int = N_INDIVIDUALS,
                       images_per_individual: int = IMAGES_PER_INDIVIDUAL) -> None:
    """Export exactly the reviewed candidate set, without reselecting it."""
    df = pd.read_csv(manifest, parse_dates=["Shootdate"])
    if df["Photo_Name"].duplicated().any() or df["Photo_Name"].isin(rejected).any():
        raise ValueError("The manifest has duplicates or rejected photos. Run review again.")
    counts = df.groupby("Id").size()
    dates = df.groupby("Id")["Shootdate"].nunique()
    if len(counts) != n_individuals or not counts.eq(images_per_individual).all() or not dates.eq(images_per_individual).all():
        raise ValueError("Manifest does not contain the required balanced, distinct-date selection.")
    if not (df["age_years"].ge(min_age) & df["FaceView"].eq(1) & df["FaceQual"].eq(3)).all():
        raise ValueError("Manifest violates the age or annotation criteria.")
    for path in df["source_path"]:
        if not (root / path).is_file():
            raise FileNotFoundError(root / path)
    destination.mkdir(parents=True, exist_ok=False)
    for row in df.itertuples(index=False):
        folder = destination / str(row.Id)
        folder.mkdir(exist_ok=True)
        with Image.open(root / row.source_path) as img:
            img.convert("L").save(folder / (Path(row.Photo_Name).stem + ".png"))
    df.to_csv(destination / "selected_metadata.csv", index=False)
    print(f"Exported {len(df)} grayscale images for {len(counts)} individuals to {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=DESKTOP / "MFD_metadatas.csv")
    parser.add_argument("--image-root", type=Path, default=DESKTOP / "Mandrillus")
    parser.add_argument("--review-dir", type=Path, default=DESKTOP / "Mandrillus_review")
    parser.add_argument("--destination", type=Path, default=DESKTOP / "Mandrillus_expB")
    parser.add_argument("--min-age", type=float, default=MIN_AGE)
    parser.add_argument("--blur-percentile", type=float, default=10.0)
    parser.add_argument("--finalize", action="store_true", help="Export only after reviewing the current sheet round.")
    args = parser.parse_args()
    args.review_dir.mkdir(parents=True, exist_ok=True)
    rejections = read_rejections(args.review_dir / "rejected_photos.txt")
    manifest = args.review_dir / "selected_metadata.csv"
    if args.finalize:
        finalize_selection(manifest, args.image_root, args.destination, rejections, args.min_age)
        return
    metadata = filter_metadata(args.metadata, args.min_age)
    print(f"Eligible from age/orientation/quality metadata: {count_eligible(metadata)}")
    valid = filter_images(metadata, args.image_root, rejections, args.blur_percentile)
    print(f"Eligible after actual-image checks: {count_eligible(valid)}")
    selected = select_individuals(valid)
    # Keep prior review rounds separate so there are no stale contact sheets.
    round_number = 1
    while (args.review_dir / f"sheets_{round_number:03d}").exists():
        round_number += 1
    sheets = args.review_dir / f"sheets_{round_number:03d}"
    contact_sheets(selected, args.image_root, sheets)
    selected.to_csv(manifest, index=False)
    print(f"Selected: {selected['Id'].nunique()} individuals, {len(selected)} photos")
    print(f"Acquisition spans: {selected['date_span_days'].min()}–{selected['date_span_days'].max()} days")
    print(f"REVIEW THESE SHEETS: {sheets}")
    print(f"Reject unsuitable filenames in {args.review_dir / 'rejected_photos.txt'} and rerun.")
    print("Only when all current photos pass visual inspection, run again with --finalize.")


if __name__ == "__main__":
    main()
