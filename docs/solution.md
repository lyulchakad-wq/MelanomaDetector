# Solution description

## 1. Business problem

Melanoma is the most dangerous form of skin cancer. When it is found early it
can usually be removed with a small operation; when it is found late it
spreads and becomes much harder to treat. The problem is access: dermatologist
appointments often take weeks, and people do not know which of their moles are
worth a visit.

**Goal of this project:** a simple tool that takes a photo of a skin lesion
and gives a fast first estimate - "suspicious, see a doctor" or "low risk,
keep observing". It is meant as a **triage / awareness aid**, not a diagnosis.

Possible users:

| User | How they would use it |
|------|-----------------------|
| General practitioner | Second opinion before referring a patient to a dermatologist |
| Dermatology clinic | Prioritise the waiting list - suspicious cases first |
| Tele-medicine service | Pre-screen photos sent by patients |
| Student / researcher | Learn how a pre-trained medical image model behaves |

Key requirement from the business side: **missing a melanoma (false negative)
is much worse than a false alarm (false positive)**. A false alarm costs one
extra appointment; a missed melanoma can cost a life. That is why the
prototype lets the user change the decision threshold and why the evaluation
reports sensitivity and a threshold trade-off table, not only accuracy.

## 2. Chosen approach: reuse a pre-trained model

Training a medical image classifier from scratch needs a lot of data and GPU
time. Instead we use the existing, openly licensed (Apache-2.0) model
[`lizardwine/Melanoma-003`](https://huggingface.co/lizardwine/Melanoma-003):

* **Architecture:** MobileNetV2 (pre-trained on ImageNet) with a new
  classification head and a sigmoid output - a classic transfer-learning
  setup. MobileNetV2 is small and fast, so it runs on a normal laptop CPU.
* **Training data:** the Kaggle
  [Skin Cancer Dataset](https://www.kaggle.com/datasets/shashanks1202/skin-cancer-dataset)
  (images labelled *benign* / *malignant*).
* **Input:** 224 × 224 RGB image, pixel values scaled to [0, 1].
* **Output:** one number, P(melanoma) ∈ [0, 1].

### Using the model correctly

The most common mistake when reusing a pre-trained model is feeding it data
prepared differently from its training data. `src/model.py` reproduces the
preprocessing from the model card exactly:

1. convert to RGB (3 channels),
2. resize to 224 × 224 with nearest-neighbour interpolation (the default of
   `keras.utils.load_img`, used in the model card),
3. divide by 255.

No ImageNet mean/std normalisation is applied, because the model card does
not use it. All entry points (web app, CLI, evaluation) go through the same
function, so they always agree.

The model file is downloaded once with `huggingface_hub.hf_hub_download` and
cached locally; it is loaded with `compile=False` because we only run
inference.

## 3. Architecture of the solution

```
                ┌──────────────────────────────┐
  Browser  ───► │  app.py  (Gradio web UI)      │
                └──────────────┬───────────────┘
  Terminal ───► src/predict.py │
                               ▼
                ┌──────────────────────────────┐
                │  src/model.py                 │  preprocessing + inference
                │  (load from Hugging Face Hub) │
                └──────────────┬───────────────┘
                               ▲
  Kaggle   ───► src/data.py ──► src/evaluate.py ──► reports/ (metrics, plots)
```

| File | Responsibility |
|------|----------------|
| `src/config.py` | All constants: model id, image size, threshold, dataset id, paths |
| `src/model.py` | Load model, preprocess images, predict probabilities |
| `src/data.py` | Download the Kaggle dataset, infer labels/splits from folders |
| `src/evaluate.py` | Measure quality on the dataset, save metrics and plots |
| `src/predict.py` | Classify one image or a folder from the terminal |
| `app.py` | Gradio browser prototype |
| `tests/` | Unit tests for preprocessing and data scanning (no download needed) |

## 4. Prototype (Gradio)

The user uploads a photo (file, webcam or clipboard), presses **Analyse** and
gets:

* a bar chart with the probability of each class,
* a traffic-light message with a recommended next step
  (🔴 see a dermatologist / 🟡 monitor / 🟢 low risk),
* a threshold slider to explore the sensitivity / false-alarm trade-off.

A medical disclaimer is always shown.

## 5. Evaluation

`python -m src.evaluate` runs the model on the native dataset (test split by
default) and writes to `reports/`:

* `metrics.json` - accuracy, precision, **sensitivity (recall)**,
  specificity, F1, ROC-AUC, confusion matrix;
* `threshold_table.csv` - missed melanomas vs. false alarms for thresholds
  0.1 … 0.9;
* `confusion_matrix.png`, `roc_curve.png`;
* `predictions.csv` - per-image probabilities, useful for error analysis.

Fill in your own numbers after running the script:

| Metric (test split, threshold 0.5) | Value |
|------------------------------------|-------|
| Accuracy                           | _run evaluate_ |
| Sensitivity (recall, malignant)    | _run evaluate_ |
| Specificity                        | _run evaluate_ |
| ROC-AUC                            | _run evaluate_ |

The model card claims about 99 % accuracy but gives no other metrics and no
details of the split, so our own measurement is an important part of the
project.

## 6. Limitations and risks

* **Not clinically validated.** No regulatory approval; must not be used for
  diagnosis.
* **Single, small dataset.** Performance on photos from other cameras,
  lighting conditions or skin tones is unknown and probably lower.
* **Possible data leakage.** If the Kaggle test images were seen during
  training, the scores are optimistic. Testing on an independent dataset
  (e.g. ISIC archive) would be the next step.
* **Binary only.** The model does not recognise other skin cancers (basal
  cell carcinoma, squamous cell carcinoma) as separate classes.
* **Image quality.** Blurry, dark or non-dermoscopic photos reduce
  reliability.

## 7. Possible improvements

* Evaluate on an external dataset (ISIC 2019/2020, HAM10000).
* Calibrate probabilities and choose the threshold for a target sensitivity
  (e.g. ≥ 95 %).
* Add explainability (Grad-CAM heat map) so the user sees which region drove
  the prediction.
* Image-quality check (blur / brightness) before prediction.
* Deploy the Gradio app to Hugging Face Spaces.
