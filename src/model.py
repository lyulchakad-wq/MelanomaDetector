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
def preprocess_image(image: Image.Image | np.ndarray) -> np.ndarray:
    """
    Convert one image into the tensor format the model was trained on.

    Steps (taken from the model card):
      1. force 3-channel RGB (drops alpha channel, converts grayscale),
      2. resize to 224 x 224,
      3. scale pixel values from [0, 255] to [0, 1].

    Returns an array of shape (224, 224, 3), dtype float32.
    """
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8))

    image = image.convert("RGB")
    # keras.utils.load_img (used in the model card) resizes with "nearest"
    # interpolation by default; we use the same to match training exactly.
    image = image.resize(config.IMAGE_SIZE, Image.NEAREST)

    array = np.asarray(image, dtype=np.float32) / 255.0
    return array


def preprocess_batch(images: Iterable[Image.Image | np.ndarray]) -> np.ndarray:
    """Preprocess several images and stack them into shape (N, 224, 224, 3)."""
    return np.stack([preprocess_image(img) for img in images], axis=0)


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def predict_proba(batch: np.ndarray) -> np.ndarray:
    """Return P(melanoma) for each image of an already-preprocessed batch."""
    model = load_model()
    # verbose=0 keeps the console clean; output shape is (N, 1).
    output = model.predict(batch, verbose=0)
    return np.asarray(output, dtype=np.float32).reshape(-1)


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
