"""
Диагностика прогнозов и подбор предобработки.

Если подготовка изображений отличается от использованной при обучении,
модель может выдавать почти случайные или постоянные оценки. Возможные
причины — неверный диапазон значений пикселей, повторное масштабирование
и перепутанные классы. Скрипт сравнивает варианты на исходном наборе.

Запуск
------
    python -m src.diagnose                          # до 50 снимков каждого класса из train
    python -m src.diagnose --per-class 100 --split test
    python -m src.diagnose --data-dir data/skin-cancer-dataset

Что выводит скрипт
------------------
1. Путь к файлу модели.
2. Форму входа и выхода, первые и последние слои. Слои Rescaling и
   Normalization могут указывать на масштабирование внутри модели.
3. Долю верных ответов, ROC-AUC и среднюю вероятность меланомы для
   каждого класса по каждому варианту предобработки.
4. Рекомендуемые настройки для src/config.py.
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
    """Выводит путь к модели и сведения о слоях, важных для предобработки."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(config.HF_REPO_ID, config.HF_MODEL_FILENAME)
    print("=" * 70)
    print("ФАЙЛ МОДЕЛИ:", path)
    print("Форма входа:", model.input_shape)
    print("Форма выхода:", model.output_shape)

    layers = model.layers
    print("\nПервые слои (Rescaling, Normalization и Lambda могут менять масштаб пикселей):")
    for layer in layers[:6]:
        print(f"  - {layer.__class__.__name__:<22} {layer.name}")
        # Показываем и первые слои вложенных моделей, например MobileNetV2.
        if hasattr(layer, "layers") and layer.layers:
            for sub in layer.layers[:3]:
                print(f"      · {sub.__class__.__name__:<18} {sub.name}")

    last = layers[-1]
    activation = getattr(last, "activation", None)
    print(f"\nПоследний слой: {last.__class__.__name__} {last.name}, "
          f"активация = {getattr(activation, '__name__', activation)}")
    print("=" * 70)


def load_sample(data_dir: Path | None, split: str, per_class: int) -> pd.DataFrame:
    """Случайно выбирает изображения, по возможности поровну из каждого класса."""
    df = scan_dataset(data_dir or download_dataset())
    print("\nЧисло изображений по выборкам и классам:\n", summarize(df))
    if split != "all" and split in set(df["split"]):
        df = df[df["split"] == split]
    else:
        split = "все изображения"
    parts = [
        df[df["label"] == c].sample(min(per_class, (df["label"] == c).sum()), random_state=0)
        for c in (0, 1)
    ]
    sample = pd.concat(parts).reset_index(drop=True)
    # Показываем привязку папок к классам, чтобы заметить ошибки разметки.
    folders = sample.groupby("label")["path"].apply(lambda s: sorted({Path(p).parent.name for p in s}))
    print(f"\nВыбрано изображений: {len(sample)}. Выборка: {split}. Соответствие папок классам:")
    for label, names in folders.items():
        print(f"  Класс {label} ({config.CLASS_NAMES[label]}): папки {names}")
    return sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Подбор предобработки для Melanoma-003.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Папка набора данных.")
    parser.add_argument("--split", default="train", help="Выборка: train, test, val или all (по умолчанию train).")
    parser.add_argument("--per-class", type=int, default=50, help="Максимум изображений каждого класса.")
    args = parser.parse_args()

    model = load_model()
    describe_model(model)

    sample = load_sample(args.data_dir, args.split, args.per_class)
    images = [Image.open(p).convert("RGB") for p in sample["path"]]
    y_true = sample["label"].to_numpy()

    # Проверяем разброс выхода модели при текущих настройках предобработки.
    raw = model.predict(preprocess_batch(images), verbose=0)
    print(f"\nВыход модели с текущими настройками ({config.PIXEL_SCALING}, {config.RESIZE_INTERPOLATION}): "
          f"форма {raw.shape}, мин. {raw.min():.4f}, макс. {raw.max():.4f}, ст. откл. {raw.std():.4f}")
    if raw.std() < 1e-3:
        print("  → Выход почти постоянный. Проверьте формат входных данных.")

    # Проверяем все варианты предобработки.
    rows = []
    for scaling, interp in product(SCALINGS, INTERPOLATIONS):
        batch = preprocess_batch(images, scaling, interp)
        proba = output_to_melanoma_proba(model.predict(batch, verbose=0), invert=False)
        auc = roc_auc_score(y_true, proba)
        # При AUC < 0,5 считаем долю верных ответов с инвертированным выходом.
        directed = 1 - proba if auc < 0.5 else proba
        rows.append({
            "scaling": scaling,
            "interpolation": interp,
            "accuracy@0.5": accuracy_score(y_true, proba >= 0.5),
            "roc_auc": auc,
            # AUC значительно ниже 0,5 указывает на обратный порядок классов.
            "best_auc_any_direction": max(auc, 1 - auc),
            "best_accuracy@0.5": accuracy_score(y_true, directed >= 0.5),
            "mean_P_benign": proba[y_true == 0].mean(),
            "mean_P_malignant": proba[y_true == 1].mean(),
        })

    # Сначала сортируем по AUC, затем по доле верных ответов при пороге 0,5.
    # При одинаковом AUC вариант с лучшей долей ответов лучше подходит для этого порога.
    table = pd.DataFrame(rows)
    table["_auc_rounded"] = table["best_auc_any_direction"].round(2)
    table = (table.sort_values(["_auc_rounded", "best_accuracy@0.5"], ascending=False)
                  .drop(columns="_auc_rounded"))
    print("\nВарианты предобработки (в порядке убывания качества):")
    print(table.rename(columns={
        "scaling": "Масштабирование",
        "interpolation": "Интерполяция",
        "accuracy@0.5": "Верные ответы при 0,5",
        "roc_auc": "ROC-AUC",
        "best_auc_any_direction": "Лучший AUC",
        "best_accuracy@0.5": "Лучшая доля верных ответов при 0,5",
        "mean_P_benign": "Средняя P для класса 0",
        "mean_P_malignant": "Средняя P для класса 1",
    }).round(3).to_string(index=False))

    best = table.iloc[0]
    invert = best["roc_auc"] < 0.5
    print("\n" + "=" * 70)
    print("РЕКОМЕНДАЦИЯ. Укажите эти значения в src/config.py:")
    print(f'  PIXEL_SCALING = "{best["scaling"]}"')
    print(f'  RESIZE_INTERPOLATION = "{best["interpolation"]}"')
    print(f"  INVERT_OUTPUT = {invert}")
    if best["best_auc_any_direction"] < 0.7:
        print("\nДаже лучший вариант слабо различает классы (AUC < 0,7). Возможные причины:\n"
              "  * версия набора Kaggle отличается от обучающей,\n"
              "  * файл модели несовместим с вашей версией Keras (см. предупреждения при загрузке),\n"
              "  * заявленные в карточке модели 99 % верных ответов не воспроизводятся.\n"
              "  Зафиксируйте этот результат в README.")
    print("=" * 70)


if __name__ == "__main__":
    main()
