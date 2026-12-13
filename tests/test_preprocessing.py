"""
Модульные тесты, которым не нужно скачивать модель и набор данных.

Запуск: pytest -q
"""

import numpy as np
from PIL import Image

from src import config
from src.data import _label_from_parts, _split_from_parts, scan_dataset
from src.model import preprocess_batch, preprocess_image


def test_preprocess_shape_and_range():
    img = Image.new("RGB", (640, 480), color=(255, 128, 0))
    x = preprocess_image(img, scaling="0_1")
    assert x.shape == (*config.IMAGE_SIZE, 3)
    assert x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 1.0
    assert np.isclose(x[0, 0, 0], 1.0)  # 255 -> 1.0


def test_preprocess_converts_grayscale_and_rgba():
    for mode in ("L", "RGBA"):
        x = preprocess_image(Image.new(mode, (100, 100)))
        assert x.shape[-1] == 3


def test_preprocess_batch():
    batch = preprocess_batch([Image.new("RGB", (50, 50))] * 4)
    assert batch.shape == (4, *config.IMAGE_SIZE, 3)


def test_label_and_split_inference():
    assert _label_from_parts(("train", "Malignant")) == 1
    assert _label_from_parts(("test", "benign")) == 0
    assert _label_from_parts(("misc",)) is None
    assert _split_from_parts(("Test", "benign")) == "test"
    assert _split_from_parts(("benign",)) == "unknown"


def test_scan_dataset(tmp_path):
    # Создаём небольшой тестовый набор: train/benign, train/malignant, test/malignant.
    for split, cls in [("train", "benign"), ("train", "malignant"), ("test", "malignant")]:
        folder = tmp_path / split / cls
        folder.mkdir(parents=True)
        Image.new("RGB", (10, 10)).save(folder / "img.jpg")

    df = scan_dataset(tmp_path)
    assert len(df) == 3
    assert set(df["split"]) == {"train", "test"}
    assert df["label"].sum() == 2


def test_scaling_modes():
    from src.model import scale_pixels
    a = np.full((2, 2, 3), 255.0, dtype=np.float32)
    assert np.allclose(scale_pixels(a, "0_1"), 1.0)
    assert np.allclose(scale_pixels(a, "0_255"), 255.0)
    assert np.allclose(scale_pixels(a, "-1_1"), 1.0)


def test_output_handling_sigmoid_softmax_invert():
    from src.model import output_to_melanoma_proba
    assert np.allclose(output_to_melanoma_proba(np.array([[0.9], [0.2]]), invert=False), [0.9, 0.2])
    # В выходе softmax столбец с индексом 1 соответствует меланоме.
    assert np.allclose(output_to_melanoma_proba(np.array([[0.1, 0.9], [0.7, 0.3]]), invert=False), [0.9, 0.3])
    assert np.allclose(output_to_melanoma_proba(np.array([[0.9]]), invert=True), [0.1])
