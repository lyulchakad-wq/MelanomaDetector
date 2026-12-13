"""
Loading the pre-trained Hugging Face model and running inference.

This module is the only place that talks to Keras/TensorFlow, so the Gradio
app, the command-line tool and the evaluation script all share exactly the
same preprocessing and prediction logic.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

import numpy as np
from PIL import Image

from src import config

# Keras 3 can run on several backends; this model was saved with TensorFlow.
# The variable must be set BEFORE keras is imported anywhere.
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
# Hide TensorFlow's verbose C++ start-up logs (0 = all, 3 = errors only).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


@dataclass
class Prediction:
    """Result of classifying a single image."""

    probability: float  # model output, P(melanoma) in [0, 1]
    label: int          # 1 = melanoma, 0 = benign, after applying threshold
    threshold: float    # threshold used to turn probability into label

    @property
    def class_name(self) -> str:
        return config.CLASS_NAMES[self.label]


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def load_model():
    """
    Download (first run only) and load the pre-trained Keras model.

    `hf_hub_download` stores the file in the local Hugging Face cache
    (~/.cache/huggingface), so later runs work offline and start fast.
    `lru_cache` makes sure the model is loaded only once per process.
    """
    import keras  # imported lazily so unit tests do not need TensorFlow
    from huggingface_hub import hf_hub_download

    model_path = hf_hub_download(
        repo_id=config.HF_REPO_ID,
        filename=config.HF_MODEL_FILENAME,
    )
    # compile=False: we only need inference, not the training optimizer.
    model = keras.saving.load_model(model_path, compile=False)
    return model


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
_INTERPOLATION = {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR}
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def scale_pixels(array: np.ndarray, mode: str) -> np.ndarray:
    """Scale a uint8-range float array according to `mode` (see config.PIXEL_SCALING)."""
    if mode == "0_1":
        return array / 255.0
    if mode == "0_255":
        return array
    if mode == "-1_1":
        return array / 127.5 - 1.0
    if mode == "imagenet":
        return (array / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    raise ValueError(f"Unknown pixel scaling mode: {mode}")


def preprocess_image(
    image: Image.Image | np.ndarray,
    scaling: str | None = None,
    interpolation: str | None = None,
) -> np.ndarray:
    """
    Convert one image into the tensor format the model was trained on.

    Steps:
      1. force 3-channel RGB (drops alpha channel, converts grayscale),
      2. resize to 224 x 224,
      3. scale pixel values (default from config: [0, 255] -> [0, 1]).

    `scaling` / `interpolation` override the config values; this is used by
    src/diagnose.py to compare preprocessing variants.
    Returns an array of shape (224, 224, 3), dtype float32.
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
    """Preprocess several images and stack them into shape (N, 224, 224, 3)."""
    return np.stack(
        [preprocess_image(img, scaling, interpolation) for img in images], axis=0
    )


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def output_to_melanoma_proba(output: np.ndarray, invert: bool | None = None) -> np.ndarray:
    """
    Turn raw model output into one P(melanoma) value per image.

    Handles both possible heads:
      * (N, 1) sigmoid  -> the single value (model card),
      * (N, 2) softmax  -> column 1 = second class = "malignant"
        (Keras sorts class folders alphabetically: benign=0, malignant=1).
    """
    output = np.asarray(output, dtype=np.float32)
    if output.ndim == 2 and output.shape[1] == 2:
        proba = output[:, 1]
    else:
        proba = output.reshape(output.shape[0], -1)[:, 0]

    invert = config.INVERT_OUTPUT if invert is None else invert
    return 1.0 - proba if invert else proba


def predict_proba(batch: np.ndarray, invert: bool | None = None) -> np.ndarray:
    """Return P(melanoma) for each image of an already-preprocessed batch."""
    model = load_model()
    output = model.predict(batch, verbose=0)  # verbose=0 keeps the console clean
    return output_to_melanoma_proba(output, invert)


def predict_image(
    image: Image.Image | np.ndarray,
    threshold: float = config.DEFAULT_THRESHOLD,
) -> Prediction:
    """Classify a single image and return a `Prediction` object."""
    batch = preprocess_batch([image])
    probability = float(predict_proba(batch)[0])
    return Prediction(
        probability=probability,
        label=int(probability >= threshold),
        threshold=threshold,
    )
