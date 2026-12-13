# 🩺 Melanoma Detector

A student project that turns the pre-trained Hugging Face model
[`lizardwine/Melanoma-003`](https://huggingface.co/lizardwine/Melanoma-003)
into a working prototype. You upload a photo of a skin lesion in the browser
and get the probability that it is a melanoma. You also get a suggested next
step.

The project also measures the model's quality on the dataset it was trained
on, the Kaggle
[Skin Cancer Dataset](https://www.kaggle.com/datasets/shashanks1202/skin-cancer-dataset).

> ⚠️ **Educational prototype, not a medical device.** The output must not be
> used for diagnosis. Always consult a dermatologist.

---

## Contents

- [Business problem](#business-problem)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
  - [1. Web prototype (Gradio)](#1-web-prototype-gradio)
  - [2. Command-line prediction](#2-command-line-prediction)
  - [3. Evaluation on the native dataset](#3-evaluation-on-the-native-dataset)
  - [3b. Diagnose bad predictions](#3b-diagnose-bad-predictions-preprocessing-check)
  - [4. Google Colab notebook](#4-google-colab-notebook)
  - [5. Tests](#5-tests)
- [Dataset](#dataset)
- [Model](#model)
- [Results](#results)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [License and credits](#license-and-credits)

---

## Business problem

Melanoma can usually be cured when it is caught early, but dermatologist
appointments are scarce. People also rarely know which mole is worth a visit.
This tool gives a quick first estimate: **suspicious, see a doctor** or
**low risk, keep observing**. It can help general practitioners, clinics that
need to prioritise a waiting list, and tele-medicine services.

A missed melanoma is far more costly than a false alarm. For that reason the
prototype has an adjustable decision threshold, and the evaluation reports
**sensitivity** and a **threshold trade-off table** in addition to accuracy.

The full solution description is in [`docs/solution.md`](docs/solution.md).

## How it works

```
photo ─► RGB ─► resize 224×224 ─► ImageNet normalisation ─► MobileNetV2 (Melanoma-003) ─► P(melanoma)
                                                                          │
                                                       threshold (default 0.5)
                                                                          ▼
                                                   🔴 suspicious / 🟡 borderline / 🟢 low risk
```

1. The model file `Melanoma-003.keras` is downloaded from the Hugging Face
   Hub on the first run and cached locally.
2. Each image is preprocessed with ImageNet mean/std normalisation. The model
   card says "divide by 255", but our diagnostic (`src/diagnose.py`) showed
   that setting misses most melanomas. See [Results](#results).
3. The model returns one probability. The threshold turns it into a class.

## Project structure

```
melanoma-detector/
├── app.py                  # Gradio web prototype (browser upload → result)
├── requirements.txt        # Python dependencies (pip)
├── environment.yml         # conda environment (Python 3.11 + requirements.txt)
├── README.md               # this file
├── LICENSE
├── docs/
│   ├── solution.md         # detailed description of the solution
│   └── INSTALL.md          # step-by-step environment setup
├── notebooks/
│   └── Melanoma_Detector_Colab.ipynb   # full check of the solution in Google Colab
├── src/
│   ├── config.py           # all settings in one place
│   ├── model.py            # model loading, preprocessing, inference
│   ├── data.py             # Kaggle dataset download and scanning
│   ├── evaluate.py         # metrics + plots on the native dataset
│   ├── diagnose.py         # finds the correct preprocessing if results look wrong
│   └── predict.py          # CLI prediction for images/folders
├── tests/
│   └── test_preprocessing.py
├── examples/               # put demo images here (shown in the web app)
└── reports/                # evaluation outputs are written here
```

## Installation

Requirements: **Python 3.10–3.12** (TensorFlow does not support newer
versions yet). About 2 GB of disk space is needed for TensorFlow and the
dataset. No GPU is required.

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/melanoma-detector.git
cd melanoma-detector

# 2. Create a virtual environment with Python 3.11
py -3.11 -m venv .venv            # Windows
python3.11 -m venv .venv          # macOS / Linux

# 3. Activate it
.venv\Scripts\Activate.ps1        # Windows PowerShell
source .venv/bin/activate         # macOS / Linux

# 4. Install all packages from requirements.txt
python -m pip install --upgrade pip
pip install -r requirements.txt

# 5. Check
python --version                  # must be 3.10-3.12
pytest -q
```

Conda users can run `conda env create -f environment.yml`, then
`conda activate melanoma-detector`. This installs the same `requirements.txt`.

📘 **Full step-by-step guide:** [`docs/INSTALL.md`](docs/INSTALL.md). It covers
installing Python 3.11 on Windows, macOS and Linux, venv and conda,
verification, VS Code and PyCharm setup, and fixes for common install errors.

## Usage

All commands are run from the project root folder.

### 1. Web prototype (Gradio)

```bash
python app.py
```

Open **http://127.0.0.1:7860** in your browser, then:

1. Upload a lesion photo by dragging a file, using the webcam or pasting from
   the clipboard.
2. Optionally move the **Decision threshold** slider. A lower value catches
   more melanomas but raises more false alarms.
3. Click **Analyse**.

You will see the class probabilities and a colour-coded recommendation.

Useful options:

```bash
python app.py --share        # temporary public link, e.g. for a demo
python app.py --port 8080    # different port
```

**Tip:** copy a few images from the dataset into `examples/` (for example
`benign_1.jpg` and `malignant_1.jpg`). They will appear as clickable examples
under the upload box.

### 2. Command-line prediction

```bash
python -m src.predict path/to/lesion.jpg
python -m src.predict path/to/folder --threshold 0.3
```

Example output:

```
file                                      P(melanoma)  prediction
malignant_1.jpg                                 0.973  Malignant (melanoma)
benign_1.jpg                                    0.041  Benign (not melanoma)
```

(The numbers above only show the format. Your values will differ.)

### 3. Evaluation on the native dataset

```bash
# downloads the Kaggle dataset automatically (cached after the first run);
# the dataset has no test split, so evaluate all images
python -m src.evaluate --split all

# quick check on 200 random images
python -m src.evaluate --limit 200

# use a dataset folder you downloaded and unzipped yourself
python -m src.evaluate --data-dir data/skin-cancer-dataset

# evaluate every image, or use another threshold
python -m src.evaluate --split all --threshold 0.3
```

Results are written to `reports/`:

| File | Content |
|------|---------|
| `metrics.json` | accuracy, precision, sensitivity, specificity, F1, ROC-AUC, confusion matrix |
| `threshold_table.csv` | missed melanomas vs. false alarms for thresholds 0.1–0.9 |
| `confusion_matrix.png` | confusion matrix plot |
| `roc_curve.png` | ROC curve |
| `predictions.csv` | probability for every image (for error analysis) |

### 3b. Diagnose bad predictions (preprocessing check)

If predictions look wrong, even on training images, the input is almost
certainly prepared differently from how the model was trained. Run:

```bash
python -m src.diagnose
```

The script shows where the model file is, the model's first and last layers,
and a table that compares pixel scaling (`0_1`, `0_255`, `-1_1`, `imagenet`)
and resize method on 100 dataset images. At the end it prints the values to
set in `src/config.py` (`PIXEL_SCALING`, `RESIZE_INTERPOLATION`,
`INVERT_OUTPUT`). The app, CLI and evaluation all read these settings.

### 4. Google Colab notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/melanoma-detector/blob/main/notebooks/Melanoma_Detector_Colab.ipynb)

[`notebooks/Melanoma_Detector_Colab.ipynb`](notebooks/Melanoma_Detector_Colab.ipynb)
checks the whole solution in Colab, with nothing to install locally:

1. loads the model with `keras.saving.load_model("hf://lizardwine/Melanoma-003")`,
   the same way as the Colab button on the Hugging Face model page,
2. downloads the Kaggle dataset and predicts on sample test images,
3. lets you upload your own pictures and test them,
4. evaluates the model: metrics, confusion matrix, ROC curve, threshold
   table and misclassified examples,
5. starts the Gradio app inside Colab and creates a public `gradio.live` link.

To open it, click the badge after pushing the repo to GitHub. Replace
`<your-username>` in the link first. You can also go to
[colab.research.google.com](https://colab.research.google.com) → *File → Upload notebook*.
Then choose *Runtime → Run all*. A CPU runtime is enough.

### 5. Tests

```bash
pytest -q
```

The tests check preprocessing and dataset scanning. They do **not** download
the model or the dataset, so they run in seconds.

## Dataset

**Skin Cancer Dataset** by shashanks1202 on Kaggle:
<https://www.kaggle.com/datasets/shashanks1202/skin-cancer-dataset>.
It contains **270 images**: 30 *benign* and 240 *malignant*, with **no
train/test split**. Two consequences:

- The classes are very unbalanced. A model that always answers "melanoma"
  would already reach 89% accuracy, so judge the model by sensitivity,
  specificity and ROC-AUC.
- The model was most likely trained on these same images. Scores on this
  dataset are therefore optimistic, and the ~99% on the model card is
  probably training accuracy. Use `--split all` for evaluation.

`src/data.py` does not assume one fixed folder layout. It reads the class
from folder names containing `benign` / `malignant` and the split from
folders named `train` / `test` / `val`.

**Automatic download:** `kagglehub` downloads public datasets without setup.
If it asks for authentication:

1. Log in to Kaggle → *Settings* → *API* → **Create New Token**. This
   downloads `kaggle.json`.
2. Put the file in `~/.kaggle/kaggle.json` (Windows:
   `C:\Users\<you>\.kaggle\kaggle.json`).

**Manual download:** download the ZIP from the Kaggle page, unzip it into
`data/skin-cancer-dataset/` and pass `--data-dir data/skin-cancer-dataset`.

## Model

| Property | Value |
|----------|-------|
| Hub id | `lizardwine/Melanoma-003` |
| File | `Melanoma-003.keras` (Keras 3 / TensorFlow) |
| Base | MobileNetV2 (`google/mobilenet_v2_1.0_224`), transfer learning |
| Input | 224 × 224 × 3, ImageNet-normalised (found by `src.diagnose`; the model card's ÷255 is wrong) |
| Output | sigmoid, P(melanoma); 0 = benign, 1 = malignant |
| Training | 50 epochs on the head + 5 epochs fine-tuning, Adam, lr 1e-5 |
| Reported accuracy | ~99 % (model card; no other metrics given) |
| License | Apache-2.0 |
| Local copy | downloaded on first run to the Hugging Face cache: `~/.cache/huggingface/hub/models--lizardwine--Melanoma-003/` (Windows: `C:\Users\<you>\.cache\huggingface\hub\...`) |

## Results

### Preprocessing check (`python -m src.diagnose`, 80 images)

| Pixel scaling | ROC-AUC | Accuracy @ 0.5 | mean P(melanoma), benign | mean P(melanoma), malignant |
|---------------|---------|----------------|--------------------------|-----------------------------|
| **ImageNet mean/std (used)** | **0.987** | **0.912** | 0.147 | 0.800 |
| [-1, 1] | 0.987 | 0.762 | 0.064 | 0.613 |
| [0, 1] (model card) | 0.975 | 0.625 | 0.043 | 0.445 |
| [0, 255] | 0.640 | 0.638 | 0.434 | 0.499 |

**Finding:** the model ranks images well with any sensible scaling, but with
the model card's ÷255 most melanomas score below 0.5 and are missed.
ImageNet normalisation fixes the threshold placement.

### Full evaluation (`python -m src.evaluate --split all`)

After running `python -m src.evaluate`, copy your numbers here:

| Metric (all 270 images, threshold 0.5) | Value |
|------------------------------------|-------|
| Accuracy | … |
| Sensitivity (recall, malignant) | … |
| Specificity | … |
| ROC-AUC | … |

You can add the plots to this README:

```markdown
![Confusion matrix](reports/confusion_matrix.png)
![ROC curve](reports/roc_curve.png)
```

## Limitations

- Not clinically validated and not approved as a medical device.
- The model was trained on one public dataset. Photos from phones, under
  different lighting, or of different skin tones may give worse results.
- The model only answers melanoma vs. not melanoma. It does not detect other
  skin cancers separately.
- Blurry or low-resolution images reduce reliability.

See [`docs/solution.md`](docs/solution.md#7-possible-improvements) for ideas
on how to improve the project.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `pip install tensorflow` fails | Use Python 3.10–3.12. Check with `python --version` |
| `ValueError` when loading the `.keras` file | Update to Keras 3: `pip install -U "keras>=3" "tensorflow>=2.16"` |
| Kaggle download asks for credentials | Set up `kaggle.json` (see [Dataset](#dataset)) or download manually |
| `No labelled images found` | Point `--data-dir` to the folder that contains the `benign`/`malignant` folders |
| Port 7860 already in use | `python app.py --port 8080` |

## License and credits

- Project code: MIT License (see `LICENSE`).
- Pre-trained model: [lizardwine/Melanoma-003](https://huggingface.co/lizardwine/Melanoma-003),
  Apache-2.0.
- Dataset: [Skin Cancer Dataset](https://www.kaggle.com/datasets/shashanks1202/skin-cancer-dataset)
  by shashanks1202 on Kaggle. Check the dataset page for its license terms.
- Built with [Gradio](https://gradio.app), [Keras](https://keras.io) and
  [Hugging Face Hub](https://huggingface.co).
