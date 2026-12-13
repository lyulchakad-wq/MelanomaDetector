"""
Веб-прототип Gradio оценивает вероятность меланомы по фотографии
кожного образования, загруженной через браузер.

Запуск:
    python app.py
Затем откройте в браузере http://127.0.0.1:7860.

Команда `python app.py --share` создаёт временную общедоступную ссылку,
например для демонстрации прототипа преподавателю.
"""

from __future__ import annotations

import argparse

import gradio as gr

from src import config
from src.model import load_model, predict_image

DISCLAIMER = (
    "⚠️ **Учебный прототип. Не является медицинским изделием.** "
    "Результат — статистическая оценка модели, обученной на одном открытом наборе данных. "
    "Она не заменяет осмотр дерматолога. Обратитесь к врачу, если родинка меняет "
    "размер, форму или цвет, кровоточит или зудит."
)


def classify(image, threshold: float):
    """
    Обрабатывает изображение PIL и значение порога. Возвращает вероятности
    классов для gr.Label и пояснение в формате Markdown.
    """
    if image is None:
        return None, "Сначала загрузите изображение."

    result = predict_image(image, threshold)
    p = result.probability

    # gr.Label показывает вероятность каждого класса в виде полосы.
    label_output = {
        config.CLASS_NAMES[1]: p,
        config.CLASS_NAMES[0]: 1.0 - p,
    }

    # Дополняем числовую оценку рекомендацией для пользователя.
    probability_text = f"{p:.1%}".replace(".", ",").replace("%", " %")
    threshold_text = f"{threshold:.0%}".replace("%", " %")
    if result.label == 1:
        advice = ("### 🔴 Подозрительное образование\n"
                  f"Оценка вероятности меланомы — **{probability_text}**, порог — {threshold_text}.\n\n"
                  "Рекомендация: запишитесь на приём к дерматологу.")
    elif p >= threshold * 0.6:
        advice = ("### 🟡 Пограничный результат\n"
                  f"Оценка вероятности меланомы — **{probability_text}**, близко к порогу {threshold_text}.\n\n"
                  "Рекомендация: следите за изменениями образования и обсудите с врачом необходимость осмотра.")
    else:
        advice = ("### 🟢 Низкая оценка риска по модели\n"
                  f"Оценка вероятности меланомы — **{probability_text}**, ниже порога {threshold_text}.\n\n"
                  "Рекомендация: продолжайте регулярно осматривать кожу.")
    return label_output, advice


def example_images() -> list[list]:
    """Возвращает изображения из examples/ для демонстрации, если они есть."""
    files = sorted(p for p in config.EXAMPLES_DIR.glob("*")
                   if p.suffix.lower() in config.IMAGE_EXTENSIONS)
    return [[str(f), config.DEFAULT_THRESHOLD] for f in files]


def build_interface() -> gr.Blocks:
    """Создаёт страницу приложения."""
    with gr.Blocks(title="Оценка риска меланомы") as demo:
        gr.Markdown(
            "# 🩺 Оценка риска меланомы\n"
            "Загрузите дерматоскопический снимок кожного образования крупным планом. "
            f"Предобученная модель [`{config.HF_REPO_ID}`]"
            f"(https://huggingface.co/{config.HF_REPO_ID}) оценит вероятность меланомы."
        )
        gr.Markdown(DISCLAIMER)

        with gr.Row():
            with gr.Column():
                image_in = gr.Image(type="pil", label="Снимок кожного образования",
                                    sources=["upload", "webcam", "clipboard"])
                threshold_in = gr.Slider(
                    0.05, 0.95, value=config.DEFAULT_THRESHOLD, step=0.05,
                    label="Порог классификации",
                    info="При меньшем пороге модель пропускает меньше меланом и чаще выдаёт ложную тревогу.",
                )
                button = gr.Button("Проанализировать", variant="primary")
            with gr.Column():
                label_out = gr.Label(num_top_classes=2, label="Результат модели")
                advice_out = gr.Markdown()

        examples = example_images()
        if examples:
            gr.Examples(examples, inputs=[image_in, threshold_in], label="Примеры снимков")

        button.click(classify, inputs=[image_in, threshold_in],
                     outputs=[label_out, advice_out])
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Запуск веб-прототипа для оценки риска меланомы.")
    parser.add_argument("--share", action="store_true", help="Создать общедоступную ссылку Gradio.")
    parser.add_argument("--port", type=int, default=7860, help="Порт приложения (по умолчанию 7860).")
    args = parser.parse_args()

    # Загружаем модель до запуска сервера, чтобы первый запрос обработался быстрее.
    print("Загружаем модель из Hugging Face Hub…")
    load_model()

    build_interface().launch(server_port=args.port, share=args.share)
