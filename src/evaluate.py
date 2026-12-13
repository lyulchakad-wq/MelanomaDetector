"""
Evaluate the pre-trained model on its native Kaggle dataset.

Usage examples
--------------
    # download the dataset automatically and evaluate on the test split
    python -m src.evaluate

    # use a dataset you already downloaded/unzipped yourself
    python -m src.evaluate --data-dir data/skin-cancer-dataset

    # quick smoke test on 200 random images
    python -m src.evaluate --limit 200

Outputs (written to reports/):
    metrics.json          accuracy, precision, recall, specificity, F1, ROC-AUC
    predictions.csv       one row per image: path, true label, probability
    threshold_table.csv   sensitivity/specificity for several thresholds
    confusion_matrix.png  confusion matrix plot
    roc_curve.png         ROC curve plot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render plots to files, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tqdm import tqdm

from src import config
from src.data import download_dataset, scan_dataset, summarize
from src.model import predict_proba, preprocess_batch


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def run_inference(paths: list[Path], batch_size: int) -> np.ndarray:
    """Predict P(melanoma) for every image path, in batches to save memory."""
    probabilities = []
    for start in tqdm(range(0, len(paths), batch_size), desc="Predicting"):
        chunk = paths[start:start + batch_size]
        images = [Image.open(p) for p in chunk]
        probabilities.append(predict_proba(preprocess_batch(images)))
        for img in images:
            img.close()
    return np.concatenate(probabilities)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Standard binary-classification metrics at one decision threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "n_images": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        # Recall on the malignant class = sensitivity: share of melanomas found.
        "recall_sensitivity": recall_score(y_true, y_pred, zero_division=0),
        # Specificity: share of benign lesions correctly left alone.
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def threshold_table(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    """
    Show the trade-off between missed melanomas and false alarms.

    For a screening tool a missed melanoma (false negative) is far more
    costly than an extra visit to a dermatologist (false positive), so it is
    useful to see how lowering the threshold changes the results.
    """
    rows = []
    for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        m = compute_metrics(y_true, y_prob, t)
        rows.append({
            "threshold": t,
            "sensitivity": round(m["recall_sensitivity"], 4),
            "specificity": round(m["specificity"], 4),
            "missed_melanomas_fn": m["confusion_matrix"]["fn"],
            "false_alarms_fp": m["confusion_matrix"]["fp"],
        })
    return pd.DataFrame(rows)


def save_plots(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, out: Path) -> None:
    """Save the confusion matrix and ROC curve as PNG files."""
    y_pred = (y_prob >= threshold).astype(int)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["benign", "malignant"], cmap="Blues", ax=ax
    )
    ax.set_title(f"Confusion matrix (threshold = {threshold})")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    if len(set(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_true, y_prob):.3f}")
        ax.plot([0, 1], [0, 1], "--", color="grey", label="random guess")
        ax.set_xlabel("False positive rate (1 - specificity)")
        ax.set_ylabel("True positive rate (sensitivity)")
        ax.set_title("ROC curve")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "roc_curve.png", dpi=120)
        plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Melanoma-003 on its dataset.")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="Local dataset folder. If omitted, download via kagglehub.")
    parser.add_argument("--split", default="test",
                        help="Which split to evaluate: test, train, val or all (default: test).")
    parser.add_argument("--threshold", type=float, default=config.DEFAULT_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None,
                        help="Evaluate only N random images (quick check).")
    parser.add_argument("--out-dir", type=Path, default=config.REPORTS_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Locate the data ------------------------------------------------------
    data_dir = args.data_dir or download_dataset()
    print(f"Dataset folder: {data_dir}")
    df = scan_dataset(data_dir)
    print("Images per split and class:\n", summarize(df), "\n")

    # 2. Pick the split -------------------------------------------------------
    # The model was trained on this dataset, so the honest number is the one
    # on the held-out test split. Fall back to all images if no split exists.
    if args.split != "all":
        if args.split in set(df["split"]):
            df = df[df["split"] == args.split]
        else:
            print(f"Split '{args.split}' not found - evaluating on ALL images. "
                  "Note: these may include training images, so scores can be optimistic.")
    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=42)
    df = df.reset_index(drop=True)

    # 3. Predict --------------------------------------------------------------
    y_true = df["label"].to_numpy()
    y_prob = run_inference(list(df["path"]), args.batch_size)

    # 4. Metrics and reports --------------------------------------------------
    metrics = compute_metrics(y_true, y_prob, args.threshold)
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    df.assign(probability=y_prob,
              predicted=(y_prob >= args.threshold).astype(int)
              ).to_csv(args.out_dir / "predictions.csv", index=False)

    table = threshold_table(y_true, y_prob)
    table.to_csv(args.out_dir / "threshold_table.csv", index=False)
    save_plots(y_true, y_prob, args.threshold, args.out_dir)

    # 5. Console summary ------------------------------------------------------
    print("\n=== Results ===")
    for key in ("n_images", "accuracy", "precision", "recall_sensitivity",
                "specificity", "f1", "roc_auc"):
        value = metrics[key]
        print(f"{key:>20}: {value:.4f}" if isinstance(value, float) else f"{key:>20}: {value}")
    print("\nThreshold trade-off:\n", table.to_string(index=False))
    print(f"\nReports saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
