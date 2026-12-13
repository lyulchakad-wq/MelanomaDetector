"""
Загрузка предобученной модели с Hugging Face и получение прогнозов.

Веб-приложение Gradio, командная утилита и сценарий оценки используют
общую предобработку и классификацию через Keras и TensorFlow.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

import numpy as np
from PIL import Image

from src import config

# Keras 3 поддерживает несколько вычислительных бэкендов. Для этой модели нужен
# TensorFlow, поэтому переменную нужно задать до первого импорта keras.
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
# Скрываем информационные сообщения и предупреждения TensorFlow при запуске.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


@dataclass
class Prediction:
    """Результат классификации одного изображения."""

    probability: float  # Вероятность меланомы по модели, от 0 до 1.
    label: int          # Класс после применения порога: 1 — меланома, 0 — доброкачественное образование.
    threshold: float    # Порог, по которому оценка преобразуется в класс.

    @property
    def class_name(self) -> str:
        return config.CLASS_NAMES[self.label]


# --------------------------------------------------------------------------- #
# Загрузка модели
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def load_model():
    """
    Загружает предобученную модель Keras, при первом запуске скачивает её.

    `hf_hub_download` сохраняет файл в локальном кэше Hugging Face
    (~/.cache/huggingface) для быстрых повторных запусков без скачивания.
    `lru_cache` хранит загруженную модель до завершения процесса.
    """
    import keras  # Отложенный импорт позволяет запускать тесты без TensorFlow.
    from huggingface_hub import hf_hub_download

    model_path = hf_hub_download(
        repo_id=config.HF_REPO_ID,
        filename=config.HF_MODEL_FILENAME,
    )
    # Для получения прогнозов модель можно загрузить без оптимизатора обучения.
    model = keras.saving.load_model(model_path, compile=False)
    return model


# --------------------------------------------------------------------------- #
# Предобработка
# --------------------------------------------------------------------------- #
_INTERPOLATION = {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR}
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def scale_pixels(array: np.ndarray, mode: str) -> np.ndarray:
    """Масштабирует значения от 0 до 255 по правилу `mode` (см. config.PIXEL_SCALING)."""
    if mode == "0_1":
        return array / 255.0
    if mode == "0_255":
        return array
    if mode == "-1_1":
        return array / 127.5 - 1.0
    if mode == "imagenet":
        return (array / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    raise ValueError(f"Неизвестный способ масштабирования пикселей: {mode}")


def preprocess_image(
    image: Image.Image | np.ndarray,
    scaling: str | None = None,
    interpolation: str | None = None,
) -> np.ndarray:
    """
    Преобразует изображение в тензор в формате, ожидаемом моделью.

    1. Преобразует изображение в RGB с тремя каналами, включая случаи
       с оттенками серого или альфа-каналом.
    2. Меняет размер на 224 × 224.
    3. Масштабирует значения пикселей по настройке из config (по умолчанию ImageNet).

    Параметры `scaling` и `interpolation` переопределяют настройки для сравнения
    вариантов предобработки в src/diagnose.py. Возвращает массив формы
    (224, 224, 3) с типом float32.
    """
    scaling = scaling or config.PIXEL_SCALING
    interpolation = interpolation or config.RESIZE_INTERPOLATION

    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8))

    image = image.convert("RGB")
    image = image.resize(config.IMAGE_SIZE, _INTERPOLATION[interpolation])

    array = np.asarray(image, dtype=np.float32)
    return scale_pixels(array, scaling).astype(np.float32)


def preprocess_batch(
    images: Iterable[Image.Image | np.ndarray],
    scaling: str | None = None,
    interpolation: str | None = None,
) -> np.ndarray:
    """Обрабатывает изображения и объединяет их в массив формы (N, 224, 224, 3)."""
    return np.stack(
        [preprocess_image(img, scaling, interpolation) for img in images], axis=0
    )


# --------------------------------------------------------------------------- #
# Получение прогнозов
# --------------------------------------------------------------------------- #
def output_to_melanoma_proba(output: np.ndarray, invert: bool | None = None) -> np.ndarray:
    """
    Извлекает вероятность меланомы для каждого изображения из выхода модели.

    Поддерживаются два формата:
      * (N, 1) для sigmoid — единственное значение, указанное в карточке модели;
      * (N, 2) для softmax — столбец с индексом 1, класс "malignant".
        Keras сортирует папки по алфавиту: benign=0, malignant=1.
    """
    output = np.asarray(output, dtype=np.float32)
    if output.ndim == 2 and output.shape[1] == 2:
        proba = output[:, 1]
    else:
        proba = output.reshape(output.shape[0], -1)[:, 0]

    invert = config.INVERT_OUTPUT if invert is None else invert
    return 1.0 - proba if invert else proba


def predict_proba(batch: np.ndarray, invert: bool | None = None) -> np.ndarray:
    """Возвращает вероятность меланомы для каждого подготовленного изображения."""
    model = load_model()
    output = model.predict(batch, verbose=0)  # Отключаем вывод хода обработки.
    return output_to_melanoma_proba(output, invert)


def predict_image(
    image: Image.Image | np.ndarray,
    threshold: float = config.DEFAULT_THRESHOLD,
) -> Prediction:
    """Классифицирует одно изображение и возвращает объект `Prediction`."""
    batch = preprocess_batch([image])
    probability = float(predict_proba(batch)[0])
    return Prediction(
        probability=probability,
        label=int(probability >= threshold),
        threshold=threshold,
    )
