"""
Классификация одного изображения или содержимого папки из командной строки.

Примеры запуска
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
    """Возвращает переданный файл или все изображения из папки."""
    if target.is_file():
        return [target]
    return sorted(p for p in target.rglob("*")
                  if p.suffix.lower() in config.IMAGE_EXTENSIONS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Классификация снимков кожных образований.")
    parser.add_argument("path", type=Path, help="Файл изображения или папка с изображениями.")
    parser.add_argument("--threshold", type=float, default=config.DEFAULT_THRESHOLD,
                        help="Порог классификации (по умолчанию %(default)s).")
    args = parser.parse_args()

    images = collect_images(args.path)
    if not images:
        raise SystemExit(f"Изображения по пути {args.path} не найдены.")

    print(f"{'Файл':<40} {'P(меланома)':>12}  Класс")
    for path in images:
        with Image.open(path) as img:
            result = predict_image(img, args.threshold)
        print(f"{path.name:<40} {result.probability:>12.3f}  {result.class_name}")


if __name__ == "__main__":
    main()
