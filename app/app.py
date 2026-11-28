"""Live demo (Gradio): draw a digit and compare predictions from every model.

Step 1: canvas + the preprocessed 28x28 image the models will receive.
Step 2: table with every model's predicted digit (models are loaded once, at startup).
Runs on a Hugging Face ZeroGPU Space: the CNN gets a GPU through @spaces.GPU,
the classical models run on the CPU. Locally everything runs on the CPU.
Run from the project root: python app/app.py

TODO:
- Step 3: CNN probability bar chart.
- Step 4: title, layout, clear button, message for a blank canvas.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `src` can be imported

import gradio as gr
import joblib
import numpy as np
import spaces
import torch

from src.evaluate import CLASSICAL, MODELS_DIR, load_cnn, to_cnn_input
from src.preprocess import to_mnist

CANVAS_SIZE = 400
BRUSH_SIZE = CANVAS_SIZE // 15   # thick strokes, so the digit survives shrinking to 28x28

# Loaded once when starting
MODELS = {"cnn": load_cnn(MODELS_DIR / "cnn.pt")}
for name in CLASSICAL:
    MODELS[name] = joblib.load(MODELS_DIR / f"{name}.joblib")
print("Loaded:", list(MODELS))

# On ZeroGPU the CNN runs on the GPU. Locally there's no CUDA, so it stays on the CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS["cnn"].to(DEVICE)

DISPLAY_NAMES = {
    "cnn": "CNN",
    "logreg": "Logistic regression",
    "random_forest": "Random forest",
    "knn": "k-NN (PCA)",
    "svm": "SVM RBF (PCA)",
}


def drawing_to_gray(value):
    """Sketchpad value -> grayscale array, dark digit on white (what to_mnist expects).

    The composite is RGBA. Placing it on a white background handles both an opaque
    white canvas (ink is in RGB) and a transparent one (ink is in alpha).
    """
    if value is None or value.get("composite") is None:
        return None
    rgba = value["composite"].astype(np.float64)
    gray = rgba[:, :, :3].mean(axis=2)          # 0 = black ink, 255 = white
    alpha = rgba[:, :, 3] / 255                 # 1 = opaque, 0 = transparent
    return gray * alpha + 255 * (1 - alpha)     # transparent pixels become white


def enlarge(img, factor=10):
    """28x28 -> 280x280 with blocky pixels, so the preview is big enough to see."""
    return np.kron(img, np.ones((factor, factor)))


@spaces.GPU
def cnn_predict(x):
    """The CNN's predicted digit for one (1, 784) image. Gets a GPU on ZeroGPU."""
    with torch.no_grad():
        logits = MODELS["cnn"](to_cnn_input(x).to(DEVICE))
    return int(logits.argmax(1)[0])


def preprocess(value):
    """Called on every stroke: the enlarged 28x28 preview and one row per model."""
    blank_rows = [[DISPLAY_NAMES[name], "-"] for name in MODELS]

    gray = drawing_to_gray(value)
    if gray is None:
        return None, blank_rows
    img = to_mnist(gray)
    if img is None:
        return None, blank_rows

    x = img.reshape(1, 784).astype(np.float32)
    rows = []
    for name, model in MODELS.items():
        pred = cnn_predict(x) if name == "cnn" else int(model.predict(x)[0])
        rows.append([DISPLAY_NAMES[name], pred])

    return enlarge(img), rows


with gr.Blocks() as demo:
    with gr.Row():
        sketchpad = gr.Sketchpad(
            type="numpy",
            image_mode="RGBA",
            canvas_size=(CANVAS_SIZE, CANVAS_SIZE),
            fixed_canvas=True,
            layers=False,
            brush=gr.Brush(default_size=BRUSH_SIZE, colors=["#000000"], color_mode="fixed"),
            label="Draw a digit",
        )
        mnist_view = gr.Image(label="What the models see (28x28)", image_mode="L")

        predictions = gr.Dataframe(
            headers=["Model", "Prediction"],
            value=[[DISPLAY_NAMES[name], "-"] for name in MODELS],
            label="Predictions",
            interactive=False,
        )

    sketchpad.change(preprocess, inputs=sketchpad, outputs=[mnist_view, predictions])


if __name__ == "__main__":
    demo.launch()