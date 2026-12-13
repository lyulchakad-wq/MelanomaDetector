"""
Gradio web prototype: upload a skin-lesion photo in the browser and get the
model's melanoma risk estimate.

Run:
    python app.py
then open http://127.0.0.1:7860 in your browser.

Use `python app.py --share` to get a temporary public link (e.g. to demo the
prototype to a teacher from another computer).
"""

from __future__ import annotations

import argparse

import gradio as gr

from src import config
from src.model import load_model, predict_image

DISCLAIMER = (
    "⚠️ **Educational prototype - not a medical device.** "
    "The result is a statistical estimate from a model trained on one public "
    "dataset. It cannot replace an examination by a dermatologist. "
    "If a mole changes in size, shape or colour, bleeds or itches, see a doctor."
)


def classify(image, threshold: float):
    """
    Gradio callback: receives the uploaded image (PIL) and the slider value,
    returns (label probabilities for gr.Label, explanatory markdown text).
    """
    if image is None:
        return None, "Please upload an image first."

    result = predict_image(image, threshold)
    p = result.probability

    # gr.Label shows a bar for each class with its confidence.
    label_output = {
        config.CLASS_NAMES[1]: p,
        config.CLASS_NAMES[0]: 1.0 - p,
    }

    # Translate the number into an action-oriented message (business value:
    # the user needs to know what to do next, not just a probability).
    if result.label == 1:
        advice = ("### 🔴 Suspicious lesion\n"
                  f"P(melanoma) = **{p:.1%}** ≥ threshold {threshold:.2f}.\n\n"
                  "Recommendation: book an appointment with a dermatologist.")
    elif p >= threshold * 0.6:
        advice = ("### 🟡 Borderline\n"
                  f"P(melanoma) = **{p:.1%}**, below threshold {threshold:.2f} but close.\n\n"
                  "Recommendation: monitor the lesion and consider a check-up.")
    else:
        advice = ("### 🟢 Low risk\n"
                  f"P(melanoma) = **{p:.1%}** < threshold {threshold:.2f}.\n\n"
                  "Recommendation: keep observing your skin regularly.")
    return label_output, advice


def example_images() -> list[list]:
    """Use images from examples/ (if any) as clickable demo inputs."""
    files = sorted(p for p in config.EXAMPLES_DIR.glob("*")
                   if p.suffix.lower() in config.IMAGE_EXTENSIONS)
    return [[str(f), config.DEFAULT_THRESHOLD] for f in files]


def build_interface() -> gr.Blocks:
    """Describe the page layout."""
    with gr.Blocks(title="Melanoma Detector") as demo:
        gr.Markdown(
            "# 🩺 Melanoma Detector\n"
            "Upload a close-up (dermoscopic) photo of a skin lesion. "
            f"The pre-trained model [`{config.HF_REPO_ID}`]"
            f"(https://huggingface.co/{config.HF_REPO_ID}) estimates the "
            "probability that it is a melanoma."
        )
        gr.Markdown(DISCLAIMER)

        with gr.Row():
            with gr.Column():
                image_in = gr.Image(type="pil", label="Skin lesion image",
                                    sources=["upload", "webcam", "clipboard"])
                threshold_in = gr.Slider(
                    0.05, 0.95, value=config.DEFAULT_THRESHOLD, step=0.05,
                    label="Decision threshold",
                    info="Lower = more sensitive (fewer missed melanomas, more false alarms).",
                )
                button = gr.Button("Analyse", variant="primary")
            with gr.Column():
                label_out = gr.Label(num_top_classes=2, label="Model output")
                advice_out = gr.Markdown()

        examples = example_images()
        if examples:
            gr.Examples(examples, inputs=[image_in, threshold_in])

        button.click(classify, inputs=[image_in, threshold_in],
                     outputs=[label_out, advice_out])
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link.")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    # Load the model before the server starts so the first click is fast.
    print("Loading model from Hugging Face Hub ...")
    load_model()

    build_interface().launch(server_port=args.port, share=args.share)
