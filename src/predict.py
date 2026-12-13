"""
Command-line prediction for one image or a whole folder of images.

Usage examples
--------------
    python -m src.predict path/to/lesion.jpg
    python -m src.predict path/to/folder --threshold 0.3
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from src import config
from src.model import predict_image


def collect_images(target: Path) -> list[Path]:
    """Return the image itself, or all images inside a folder."""
    if target.is_file():
        return [target]
    return sorted(p for p in target.rglob("*")
                  if p.suffix.lower() in config.IMAGE_EXTENSIONS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify skin-lesion images.")
    parser.add_argument("path", type=Path, help="Image file or folder of images.")
    parser.add_argument("--threshold", type=float, default=config.DEFAULT_THRESHOLD)
    args = parser.parse_args()

    images = collect_images(args.path)
    if not images:
        raise SystemExit(f"No images found at {args.path}")

    print(f"{'file':<40} {'P(melanoma)':>12}  prediction")
    for path in images:
        with Image.open(path) as img:
            result = predict_image(img, args.threshold)
        print(f"{path.name:<40} {result.probability:>12.3f}  {result.class_name}")


if __name__ == "__main__":
    main()
