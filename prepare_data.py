"""Prepare an exploratory image-level split of the radiography dataset."""

import argparse
import hashlib
import random
import shutil
from pathlib import Path


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="archive/COVID-19_Radiography_Dataset")
    parser.add_argument("--output", default="data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    source, output = Path(args.source), Path(args.output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise SystemExit("Output must be an empty folder or a new path.")

    classes = ["COVID", "Normal", "Viral Pneumonia"]
    groups = {}
    seen = {}
    for label in classes:
        folder = source / label / "images"
        if not folder.is_dir():
            raise SystemExit(f"Missing folder: {folder}")
        images = []
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                continue
            fingerprint = file_hash(path)
            if fingerprint in seen:
                if seen[fingerprint] != label:
                    raise SystemExit(f"Duplicate image with conflicting labels: {path}")
                continue
            seen[fingerprint] = label
            images.append(path)
        if len(images) < 7:
            raise SystemExit(f"Too few unique images in {folder}")
        groups[label] = images

    rng = random.Random(args.seed)
    for label, images in groups.items():
        rng.shuffle(images)
        train_end = int(len(images) * 0.70)
        val_end = train_end + int(len(images) * 0.15)
        splits = {
            "train": images[:train_end],
            "validation": images[train_end:val_end],
            "test": images[val_end:],
        }
        for split, paths in splits.items():
            dest = output / split / label
            dest.mkdir(parents=True, exist_ok=True)
            for path in paths:
                shutil.copy2(path, dest / path.name)
            print(f"{label} / {split}: {len(paths)}")
    print("Done. This is an image-level split; check patient IDs and sources before reporting results.")


if __name__ == "__main__":
    main()
