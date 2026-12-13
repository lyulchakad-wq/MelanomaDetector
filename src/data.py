"""
Работа с набором данных Skin Cancer Dataset с Kaggle.

Изображения сгруппированы по классам в папках "benign" и "malignant",
которые могут находиться внутри train/, test/ или других папок.
При обходе дерева папок класс определяется по словам "benign" и "malignant",
а выборка — по именам "train", "test", "val" и "valid". Это позволяет
обрабатывать разные структуры папок.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src import config


@dataclass
class Sample:
    path: Path
    label: int   # 1 — меланома, 0 — доброкачественное образование
    split: str   # "train", "test", "val" или "unknown"


def download_dataset() -> Path:
    """
    Скачивает набор данных через `kagglehub` и возвращает путь к локальной папке.

    Файлы сохраняются в кэше ~/.cache/kagglehub. Если Kaggle запрашивает
    учётные данные, см. раздел «Набор данных» в README.
    """
    import kagglehub  # Импорт нужен только при скачивании.

    path = kagglehub.dataset_download(config.KAGGLE_DATASET_ID)
    return Path(path)


def _label_from_parts(parts: tuple[str, ...]) -> int | None:
    """Возвращает 1 или 0, если в пути указан класс, иначе None."""
    # Сначала проверяем ближайшую к файлу папку, затем родительские.
    for part in reversed(parts):
        name = part.lower()
        if any(k in name for k in config.MALIGNANT_KEYWORDS):
            return 1
        if any(k in name for k in config.BENIGN_KEYWORDS):
            return 0
    return None


def _split_from_parts(parts: tuple[str, ...]) -> str:
    """Определяет выборку по именам папок, если она указана."""
    for part in parts:
        name = part.lower()
        if name in ("train", "training"):
            return "train"
        if name in ("test", "testing"):
            return "test"
        if name in ("val", "valid", "validation"):
            return "val"
    return "unknown"


def scan_dataset(root: Path) -> pd.DataFrame:
    """
    Рекурсивно обходит `root` и возвращает таблицу со столбцами path, label и split.

    Изображения, класс которых невозможно определить по пути, пропускаются.
    """
    root = Path(root)
    rows = []
    for file in sorted(root.rglob("*")):
        if file.suffix.lower() not in config.IMAGE_EXTENSIONS:
            continue
        rel_parts = file.relative_to(root).parts[:-1]  # Только имена папок.
        label = _label_from_parts(rel_parts)
        if label is None:
            continue
        rows.append(Sample(file, label, _split_from_parts(rel_parts)).__dict__)

    if not rows:
        raise FileNotFoundError(
            f"В папке {root} не найдено размеченных изображений. "
            "Ожидаются папки 'benign' и 'malignant'."
        )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Подсчитывает изображения по выборкам и классам для проверки баланса."""
    table = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    return table.rename(columns={0: "benign", 1: "malignant"})
