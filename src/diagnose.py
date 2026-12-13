"""
Diagnose bad predictions: inspect the model and find the correct preprocessing.

Why: if the input is prepared differently from training (wrong pixel range,
double rescaling, wrong class order), a good model gives near-random or
constant answers. The model card is the only documentation, and it may be
wrong, so we test every reasonable variant on real dataset images.

Usage
-----
    python -m src.diagnose                          # 50 images/class from train split
    python -m src.diagnose --per-class 100 --split test
    python -m src.diagnose --data-dir data/skin-cancer-dataset

What it prints
--------------
1. where the model file is stored on disk,
2. model input/output shape and its first/last layers (look for a
   Rescaling / Normalization layer = the model scales pixels itself),
3. a table: for each preprocessing variant -> accuracy, ROC-AUC and the
   average predicted P(melanoma) for benign and malignant images,
4. the recommended settings to copy into src/config.py.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score

from src import config
from src.data import download_dataset, scan_dataset, summarize
from src.model import load_model, output_to_melanoma_proba, preprocess_batch

SCALINGS = ("0_1", "0_255", "-1_1", "imagenet")
INTERPOLATIONS = ("nearest", "bilinear")


def describe_model(model) -> None:
    """Print where the model is cached and the layers that matter for preprocessing."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(config.HF_REPO_ID, config.HF_MODEL_FILENAME)
    print("=" * 70)
    print("MODEL FILE:", path)
    print("Input shape :", model.input_shape)
    print("Output shape:", model.output_shape)

    layers = model.layers
    print("\nFirst layers (a Rescaling/Normalization/Lambda here means the model "
          "scales pixels by itself):")
    for layer in layers[:6]:
        print(f"  - {layer.__class__.__name__:<22} {layer.name}")
        # Nested models (e.g. MobileNetV2 used as one layer): show their start too
        if hasattr(layer, "layers") and layer.layers:
            for sub in layer.layers[:3]:
                print(f"      · {sub.__class__.__name__:<18} {sub.name}")

    last = layers[-1]
    activation = getattr(last, "activation", None)
    print(f"\nLast layer: {last.__class__.__name__} {last.name}, "
          f"activation = {getattr(activation, '__name__', activation)}")
    print("=" * 70)


def load_sample(data_dir: Path | None, split: str, per_class: int) -> pd.DataFrame:
    """Pick a balanced random sample of images from the dataset."""
    df = scan_dataset(data_dir or download_dataset())
    print("\nImages per split and class:\n", summarize(df))
    if split != "all" and split in set(df["split"]):
        df = df[df["split"] == split]
    else:
        split = "all (dataset has no such split)"
    parts = [
        df[df["label"] == c].sample(min(per_class, (df["label"] == c).sum()), random_state=0)
        for c in (0, 1)
    ]
    sample = pd.concat(parts).reset_index(drop=True)
    # Show which folders were mapped to which label - a wrong mapping is a classic bug
    folders = sample.groupby("label")["path"].apply(lambda s: sorted({Path(p).parent.name for p in s}))
    print(f"\nUsing {len(sample)} images from split '{split}'. Folder -> label mapping:")
    for label, names in folders.items():
        print(f"  label {label} ({config.CLASS_NAMES[label]}): folders {names}")
    return sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Find the correct preprocessing for Melanoma-003.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--split", default="train", help="train, test, val or all (default: train)")
    parser.add_argument("--per-class", type=int, default=50)
    args = parser.parse_args()

    model = load_model()
    describe_model(model)

    sample = load_sample(args.data_dir, args.split, args.per_class)
    images = [Image.open(p).convert("RGB") for p in sample["path"]]
    y_true = sample["label"].to_numpy()

    # Raw output stats on the config preprocessing: is the model "stuck"?
    raw = model.predict(preprocess_batch(images), verbose=0)
    print(f"\nRaw output with current config ({config.PIXEL_SCALING}, {config.RESIZE_INTERPOLATION}): "
          f"shape {raw.shape}, min {raw.min():.4f}, max {raw.max():.4f}, std {raw.std():.4f}")
    if raw.std() < 1e-3:
        print("  -> output is almost constant: the input format is almost certainly wrong.")

    # Try all preprocessing variants
    rows = []
    for scaling, interp in product(SCALINGS, INTERPOLATIONS):
        batch = preprocess_batch(images, scaling, interp)
        proba = output_to_melanoma_proba(model.predict(batch, verbose=0), invert=False)
        auc = roc_auc_score(y_true, proba)
        # accuracy in the "right" direction (inverted output if AUC < 0.5)
        directed = 1 - proba if auc < 0.5 else proba
        rows.append({
            "scaling": scaling,
            "interpolation": interp,
            "accuracy@0.5": accuracy_score(y_true, proba >= 0.5),
            "roc_auc": auc,
            # AUC far below 0.5 = the model ranks well but the output is inverted
            "best_auc_any_direction": max(auc, 1 - auc),
            "best_accuracy@0.5": accuracy_score(y_true, directed >= 0.5),
            "mean_P_benign": proba[y_true == 0].mean(),
            "mean_P_malignant": proba[y_true == 1].mean(),
        })

    # Rank first by how well images are ranked (AUC), then by accuracy at the
    # 0.5 threshold - several scalings can have the same AUC but only the one
    # used in training also puts the 0.5 threshold in the right place.
    table = pd.DataFrame(rows)
    table["_auc_rounded"] = table["best_auc_any_direction"].round(2)
    table = (table.sort_values(["_auc_rounded", "best_accuracy@0.5"], ascending=False)
                  .drop(columns="_auc_rounded"))
    print("\nPreprocessing variants (sorted by ranking quality):")
    print(table.round(3).to_string(index=False))

    best = table.iloc[0]
    invert = best["roc_auc"] < 0.5
    print("\n" + "=" * 70)
    print("RECOMMENDATION - put these values into src/config.py:")
    print(f'  PIXEL_SCALING = "{best["scaling"]}"')
    print(f'  RESIZE_INTERPOLATION = "{best["interpolation"]}"')
    print(f"  INVERT_OUTPUT = {invert}")
    if best["best_auc_any_direction"] < 0.7:
        print("\nNote: even the best variant ranks images poorly (AUC < 0.7). Possible causes:\n"
              "  * the Kaggle dataset version differs from the one used for training,\n"
              "  * the model file is not compatible with your Keras version "
              "(check warnings printed while loading),\n"
              "  * the ~99% accuracy on the model card is not reproducible.\n"
              "  Report this honestly in the README - it is a valid project finding.")
    print("=" * 70)


if __name__ == "__main__":
    main()
