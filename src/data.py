"""
Access to the model's native dataset (Kaggle "Skin Cancer Dataset").

The dataset is a folder tree of images grouped into "benign" and
"malignant" classes (possibly inside train/ and test/ sub-folders).
Instead of hard-coding one exact layout, we walk the whole tree and infer:
  * the label  - from a folder name containing "benign" / "malignant",
  * the split  - from a folder name "train", "test", "val"/"valid".
This keeps the code working even if the Kaggle author re-organises folders.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src import config


@dataclass
class Sample:
    path: Path
    label: int   # 1 = malignant, 0 = benign
    split: str   # "train", "test", "val" or "unknown"


def download_dataset() -> Path:
    """
    Download the dataset with `kagglehub` and return the local folder.

    The files are cached in ~/.cache/kagglehub, so the download happens once.
    If Kaggle asks for authentication, see the README ("Dataset" section).
    """
    import kagglehub  # lazy import: only needed when downloading

    path = kagglehub.dataset_download(config.KAGGLE_DATASET_ID)
    return Path(path)


def _label_from_parts(parts: tuple[str, ...]) -> int | None:
    """Return 1/0 if any folder in the path names a class, else None."""
    # Look from the deepest folder upwards: the closest folder wins.
    for part in reversed(parts):
        name = part.lower()
        if any(k in name for k in config.MALIGNANT_KEYWORDS):
            return 1
        if any(k in name for k in config.BENIGN_KEYWORDS):
            return 0
    return None


def _split_from_parts(parts: tuple[str, ...]) -> str:
    """Return the data split encoded in the folder names, if any."""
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
    Walk `root` recursively and build a table of all labelled images.

    Returns a DataFrame with columns: path, label, split.
    Images whose class cannot be inferred from the path are skipped.
    """
    root = Path(root)
    rows = []
    for file in sorted(root.rglob("*")):
        if file.suffix.lower() not in config.IMAGE_EXTENSIONS:
            continue
        rel_parts = file.relative_to(root).parts[:-1]  # folders only
        label = _label_from_parts(rel_parts)
        if label is None:
            continue
        rows.append(Sample(file, label, _split_from_parts(rel_parts)).__dict__)

    if not rows:
        raise FileNotFoundError(
            f"No labelled images found under {root}. Expected folders named "
            f"'benign' and 'malignant'."
        )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Count images per split and class - useful to check class balance."""
    table = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    return table.rename(columns={0: "benign", 1: "malignant"})
