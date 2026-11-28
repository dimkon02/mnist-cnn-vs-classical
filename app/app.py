"""Live demo (Gradio): draw a digit and compare predictions from a CNN and classical models.

On a Hugging Face ZeroGPU Space the CNN runs on the GPU through @spaces.GPU;
locally everything runs on the CPU.
Run from the project root: python app/app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so `src` can be imported

import gradio as gr
import joblib
import numpy as np
import spaces
import torch

from src.evaluate import CLASSICAL, MODELS_DIR, load_cnn, to_cnn_input
from src.preprocess import to_mnist

CANVAS_SIZE = 400
BRUSH_SIZE = CANVAS_SIZE // 15   # thick strokes, so the digit survives shrinking to 28x28
GITHUB_URL = "https://github.com/dimkon02/mnist-cnn-vs-classical"

MODELS = {"cnn": load_cnn(MODELS_DIR / "cnn.pt")}
for name in CLASSICAL:
    MODELS[name] = joblib.load(MODELS_DIR / f"{name}.joblib")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS["cnn"].to(DEVICE)

DISPLAY_NAMES = {
    "cnn": "CNN",
    "logreg": "Logistic regression",
    "random_forest": "Random forest",
    "knn": "k-NN (PCA)",
    "svm": "SVM RBF (PCA)",
}
BLANK_ROWS = [[DISPLAY_NAMES[name], "-"] for name in MODELS]
BLANK_MESSAGE = "✏️ **Draw a digit (0–9) on the canvas** to see what each model predicts."

INTRO = f"""
# Handwritten Digit Recognition: CNN vs Classical ML

Draw a digit and see how a convolutional neural network compares with four classical
models (logistic regression, random forest, k-NN, SVM), all trained on MNIST.
The middle image is your drawing after preprocessing: the 28×28 input every model receives.

[Code on GitHub]({GITHUB_URL})
"""


def drawing_to_gray(value):
    """Sketchpad value -> grayscale array, dark digit on white (what to_mnist expects).

    The composite is RGBA. Placing it on a white background handles both an opaque
    white canvas (ink is in RGB) and a transparent one (ink is in alpha).
    """
    if value is None or value.get("composite") is None:
        return None
    rgba = value["composite"].astype(np.float64)
    gray = rgba[:, :, :3].mean(axis=2)
    alpha = rgba[:, :, 3] / 255
    return gray * alpha + 255 * (1 - alpha)


def enlarge(img, factor=10):
    """28x28 -> 280x280 with blocky pixels, so the preview is big enough to see."""
    return np.kron(img, np.ones((factor, factor)))


@spaces.GPU
def cnn_predict(x):
    """The CNN's predicted digit for one (1, 784) image."""
    with torch.no_grad():
        logits = MODELS["cnn"](to_cnn_input(x).to(DEVICE))
    return int(logits.argmax(1)[0])


def preprocess(value):
    """Called on every stroke: status message, enlarged 28x28 preview, one row per model."""
    gray = drawing_to_gray(value)
    img = None if gray is None else to_mnist(gray)
    if img is None:
        return BLANK_MESSAGE, None, BLANK_ROWS

    x = img.reshape(1, 784).astype(np.float32)
    preds = {name: cnn_predict(x) if name == "cnn" else int(model.predict(x)[0])
             for name, model in MODELS.items()}
    rows = [[DISPLAY_NAMES[name], digit] for name, digit in preds.items()]

    if len(set(preds.values())) == 1:
        message = f"All models agree: **{preds['cnn']}**"
    else:
        message = f"The CNN says **{preds['cnn']}**, but the models disagree. See the table."
    return message, enlarge(img), rows


with gr.Blocks(title="Digit Recognition: CNN vs Classical ML") as demo:
    gr.Markdown(INTRO)

    with gr.Row():
        with gr.Column():
            sketchpad = gr.Sketchpad(
                type="numpy",
                image_mode="RGBA",
                canvas_size=(CANVAS_SIZE, CANVAS_SIZE),
                fixed_canvas=True,
                layers=False,
                brush=gr.Brush(default_size=BRUSH_SIZE, colors=["#000000"], color_mode="fixed"),
                label="Draw a digit",
            )
            clear = gr.Button("Clear")

        with gr.Column():
            status = gr.Markdown(BLANK_MESSAGE)
            mnist_view = gr.Image(label="What the models see (28x28)", image_mode="L")
            predictions = gr.Dataframe(
                headers=["Model", "Prediction"],
                value=BLANK_ROWS,
                label="Predictions",
                interactive=False,
            )

    sketchpad.change(preprocess, inputs=sketchpad, outputs=[status, mnist_view, predictions])

    clear.click(
        lambda: (None, BLANK_MESSAGE, None, BLANK_ROWS),
        outputs=[sketchpad, status, mnist_view, predictions],
    )


if __name__ == "__main__":
    demo.launch()