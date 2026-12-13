"""
Оценка предобученной модели на наборе данных с Kaggle.

Примеры запуска
---------------
    # скачать набор автоматически и проверить модель на тестовой выборке
    python -m src.evaluate

    # использовать ранее скачанный и распакованный набор
    python -m src.evaluate --data-dir data/skin-cancer-dataset

    # быстро проверить модель на 200 случайных изображениях
    python -m src.evaluate --limit 200

Файлы в папке reports/:
    metrics.json          доля верных ответов, точность, чувствительность, специфичность, F1, ROC-AUC
    predictions.csv       путь, истинный класс и вероятность для каждого изображения
    threshold_table.csv   чувствительность и специфичность при разных порогах
    confusion_matrix.png  матрица ошибок
    roc_curve.png         ROC-кривая
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Сохраняем графики в файлы без открытия окон.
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
# Расчёты и графики
# --------------------------------------------------------------------------- #
def run_inference(paths: list[Path], batch_size: int) -> np.ndarray:
    """Оценивает вероятность меланомы для каждого снимка. Пакеты экономят память."""
    probabilities = []
    for start in tqdm(range(0, len(paths), batch_size), desc="Обработка снимков"):
        chunk = paths[start:start + batch_size]
        images = [Image.open(p) for p in chunk]
        probabilities.append(predict_proba(preprocess_batch(images)))
        for img in images:
            img.close()
    return np.concatenate(probabilities)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Рассчитывает метрики бинарной классификации при заданном пороге."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "n_images": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        # Чувствительность равна доле выявленных меланом.
        "recall_sensitivity": recall_score(y_true, y_pred, zero_division=0),
        # Специфичность равна доле верно распознанных доброкачественных образований.
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def threshold_table(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    """
    Показывает, как порог влияет на число пропущенных меланом и ложных тревог.

    В задачах раннего выявления пропуск меланомы имеет более серьёзные
    последствия, чем дополнительный осмотр после ложной тревоги.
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
    """Сохраняет матрицу ошибок и ROC-кривую в файлах PNG."""
    y_pred = (y_prob >= threshold).astype(int)

    fig, ax = plt.subplots(figsize=(6, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["Доброкачественное\nобразование", "Меланома"], cmap="Blues", ax=ax
    )
    ax.set(xlabel="Класс по прогнозу", ylabel="Истинный класс",
           title=f"Матрица ошибок (порог {threshold})")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    if len(set(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_true, y_prob):.3f}")
        ax.plot([0, 1], [0, 1], "--", color="grey", label="Случайный прогноз")
        ax.set_xlabel("Доля ложных тревог (1 − специфичность)")
        ax.set_ylabel("Чувствительность")
        ax.set_title("ROC-кривая")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "roc_curve.png", dpi=120)
        plt.close(fig)


# --------------------------------------------------------------------------- #
# Командная строка
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Оценка Melanoma-003 на исходном наборе данных.")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="Папка набора данных. Без неё набор скачивается через kagglehub.")
    parser.add_argument("--split", default="test",
                        help="Выборка: test, train, val или all (по умолчанию test).")
    parser.add_argument("--threshold", type=float, default=config.DEFAULT_THRESHOLD,
                        help="Порог классификации.")
    parser.add_argument("--batch-size", type=int, default=32, help="Размер пакета изображений.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Проверить модель на указанном числе случайных снимков.")
    parser.add_argument("--out-dir", type=Path, default=config.REPORTS_DIR, help="Папка для отчётов.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Находим набор данных.
    data_dir = args.data_dir or download_dataset()
    print(f"Папка набора данных: {data_dir}")
    df = scan_dataset(data_dir)
    print("Число изображений по выборкам и классам:\n", summarize(df), "\n")

    # 2. Выбираем тестовую выборку для независимой оценки. Если её нет, берём весь набор.
    if args.split != "all":
        if args.split in set(df["split"]):
            df = df[df["split"] == args.split]
        else:
            print(f"Выборка '{args.split}' не найдена. Проверяем все изображения. "
                  "Метрики могут быть завышены, если среди них есть обучающие снимки.")
    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=42)
    df = df.reset_index(drop=True)

    # 3. Получаем прогнозы.
    y_true = df["label"].to_numpy()
    y_prob = run_inference(list(df["path"]), args.batch_size)

    # 4. Рассчитываем метрики и сохраняем отчёты.
    metrics = compute_metrics(y_true, y_prob, args.threshold)
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    df.assign(probability=y_prob,
              predicted=(y_prob >= args.threshold).astype(int)
              ).to_csv(args.out_dir / "predictions.csv", index=False)

    table = threshold_table(y_true, y_prob)
    table.to_csv(args.out_dir / "threshold_table.csv", index=False)
    save_plots(y_true, y_prob, args.threshold, args.out_dir)

    # 5. Выводим результаты в консоль.
    print("\n=== Результаты ===")
    for key, caption in {
        "n_images": "Число снимков",
        "accuracy": "Доля верных ответов",
        "precision": "Точность",
        "recall_sensitivity": "Чувствительность",
        "specificity": "Специфичность",
        "f1": "F1",
        "roc_auc": "ROC-AUC",
    }.items():
        value = metrics[key]
        value_text = f"{value:.4f}" if isinstance(value, float) else (value if value is not None else "—")
        print(f"{caption:>20}: {value_text}")
    print("\nРезультаты при разных порогах:\n", table.rename(columns={
        "threshold": "Порог",
        "sensitivity": "Чувствительность",
        "specificity": "Специфичность",
        "missed_melanomas_fn": "Пропуски (FN)",
        "false_alarms_fp": "Ложные тревоги (FP)",
    }).to_string(index=False))
    print(f"\nОтчёты сохранены в {args.out_dir}")


if __name__ == "__main__":
    main()
