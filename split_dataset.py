import argparse
import random
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def split_dataset(source, output, val_ratio=0.2, seed=42):
    source, output = Path(source).resolve(), Path(output).resolve()
    if not 0 < val_ratio < 1:
        raise ValueError("Validation ratio must be between 0 and 1.")
    if not source.is_dir():
        raise ValueError(f"Source folder does not exist: {source}")
    if any((output / name).exists() for name in ("train", "val")):
        raise ValueError("Train or val already exists. Choose a fresh --output directory.")

    classes = []
    for folder in sorted(source.iterdir()):
        if not folder.is_dir() or folder.name in {"train", "val"}:
            continue
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if files:
            if len(files) < 2:
                raise ValueError(f"At least two images are needed in {folder.name}.")
            classes.append((folder.name, files))
    if not classes:
        raise ValueError("No class folders containing images were found.")

    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    counts = {"train": 0, "val": 0}
    with tempfile.TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        for name, files in classes:
            rng.shuffle(files)
            n_val = min(len(files) - 1, max(1, round(len(files) * val_ratio)))
            for split, items in (("val", files[:n_val]), ("train", files[n_val:])):
                destination = stage / split / name
                destination.mkdir(parents=True)
                for image in items:
                    shutil.copy2(image, destination / image.name)
                counts[split] += len(items)
        for split in ("train", "val"):
            (stage / split).rename(output / split)
    return counts


def main():
    parser = argparse.ArgumentParser(description="Copy class images into reproducible train/val splits.")
    parser.add_argument("--source", type=Path, default=ROOT / "dataset")
    parser.add_argument("--output", type=Path, help="Defaults to the source folder.")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        counts = split_dataset(args.source, args.output or args.source, args.val_ratio, args.seed)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Copied {counts['train']} training and {counts['val']} validation images.")


if __name__ == "__main__":
    main()
