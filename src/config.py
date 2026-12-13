"""
Central configuration for the Melanoma Detector project.

All "magic values" (model id, image size, threshold, dataset id, paths) live
here so that the rest of the code never hard-codes them. Change a value once
and every script (app, CLI, evaluation) picks it up.
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Pre-trained model (Hugging Face Hub)
# --------------------------------------------------------------------------- #
# Model card: https://huggingface.co/lizardwine/Melanoma-003
HF_REPO_ID = "lizardwine/Melanoma-003"
HF_MODEL_FILENAME = "Melanoma-003.keras"

# The model is a MobileNetV2-based binary classifier that expects
# 224 x 224 RGB images with pixel values scaled to the range [0, 1].
IMAGE_SIZE = (224, 224)

# The model outputs one sigmoid probability: 0 = benign, 1 = melanoma.
# 0.5 is the threshold used on the model card. In a screening context it is
# often lowered (e.g. 0.3) to miss fewer melanomas at the cost of more
# false alarms - see docs/solution.md.
DEFAULT_THRESHOLD = 0.5

CLASS_NAMES = {0: "Benign (not melanoma)", 1: "Malignant (melanoma)"}

# --------------------------------------------------------------------------- #
# Native dataset (the one the model was trained on)
# --------------------------------------------------------------------------- #
# https://www.kaggle.com/datasets/shashanks1202/skin-cancer-dataset
KAGGLE_DATASET_ID = "shashanks1202/skin-cancer-dataset"

# Folder-name keywords used to infer the label of each image.
MALIGNANT_KEYWORDS = ("malignant", "melanoma")
BENIGN_KEYWORDS = ("benign",)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# --------------------------------------------------------------------------- #
# Project paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
EXAMPLES_DIR = PROJECT_ROOT / "examples"
