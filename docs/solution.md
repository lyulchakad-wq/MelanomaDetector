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
* **Input:** 224 × 224 RGB image. The model card says pixels are scaled to
  [0, 1], but our measurements show ImageNet normalisation is correct (see below).
* **Output:** one number, P(melanoma) ∈ [0, 1].

### Using the model correctly

The most common mistake when reusing a pre-trained model is feeding it data
prepared differently from its training data. The model card documents
preprocessing as "RGB, resize to 224 × 224, divide by 255". When we used
exactly that, the app gave poor results, even on the model's own training
images.

**Investigation (`src/diagnose.py`).** The script checks the model and then
runs 80 dataset images through 8 preprocessing variants:

* The model has **no built-in rescaling layer**: the first layer after the
  input is `Conv2D`. The output is a single sigmoid. So scaling must be done
  outside the model, and it matters.
* Results:

| Pixel scaling | ROC-AUC | Accuracy @ 0.5 | mean P, benign | mean P, malignant |
|---------------|---------|----------------|----------------|-------------------|
| **ImageNet mean/std** | **0.987** | **0.912** | 0.147 | 0.800 |
| [-1, 1] (MobileNetV2 default) | 0.987 | 0.762 | 0.064 | 0.613 |
| [0, 1] (model card) | 0.975 | 0.625 | 0.043 | 0.445 |
| [0, 255] | 0.640 | 0.638 | 0.434 | 0.499 |

**Conclusion.** With any sensible scaling the model ranks images well
(AUC ≈ 0.98). With the model card's ÷255, however, malignant images average
only P = 0.45, so most melanomas fall below the 0.5 threshold and are
missed, which is the worst error for this business case. ImageNet
normalisation, `(pixels/255 − mean) / std`, gives the best AUC and puts the
0.5 threshold in the right place. It is now the default in `src/config.py`
(`PIXEL_SCALING = "imagenet"`).

All entry points (web app, CLI, evaluation, Colab notebook) go through the
same preprocessing function, so they always agree. The model file is
downloaded once with `huggingface_hub.hf_hub_download`, cached in
`~/.cache/huggingface/hub/`, and loaded with `compile=False` because we only
run inference.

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

`python -m src.evaluate --split all` runs the model on the native dataset (it
has no separate test split) and writes to `reports/`:

* `metrics.json` - accuracy, precision, **sensitivity (recall)**,
  specificity, F1, ROC-AUC, confusion matrix;
* `threshold_table.csv` - missed melanomas vs. false alarms for thresholds
  0.1 … 0.9;
* `confusion_matrix.png`, `roc_curve.png`;
* `predictions.csv` - per-image probabilities, useful for error analysis.

Fill in your own numbers after running the script:

| Metric (all 270 images, threshold 0.5) | Value |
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
* **Small, unbalanced dataset.** 270 images (30 benign / 240 malignant), no
  test split. Accuracy alone is misleading.
* **Single dataset.** Performance on photos from other cameras,
  lighting conditions or skin tones is unknown and probably lower.
* **Data leakage.** The dataset has no held-out split, and the model was most
  likely trained on the same images, so the scores are optimistic. Testing on an independent dataset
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
