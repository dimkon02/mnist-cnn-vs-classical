# Handwritten Digit Recognition: CNN vs Classical ML

> **Live demo:** [huggingface.co/spaces/dimkon02/mnist-cnn-vs-classical](https://huggingface.co/spaces/dimkon02/mnist-cnn-vs-classical)

![Demo](reports/figures/demo.gif)

Draw a digit and see how a CNN and four classical ML models classify it. The project
compares deep learning with classical methods on MNIST and asks: *do we even need deep learning here?*

## Results

All models were trained on the same 55k images, tuned on a 5k validation split, and
evaluated once on the 10k MNIST test set (`reports/results.csv`).

| Model | Test accuracy | Errors (of 10k) | Training time | Prediction time (per image) | Size |
|---|---|---|---|---|---|
| CNN | **98.84%** | 116 | 50.1 s (GPU) | 0.020 ms | 0.83 MB |
| SVM RBF (PCA) | 98.59% | 141 | 9.7 s | 0.436 ms | 5.04 MB |
| k-NN (PCA) | 97.50% | 250 | 0.5 s | 0.022 ms | 11.6 MB |
| Random forest | 96.50% | 350 | 10.5 s | 0.009 ms | 67.2 MB |
| Logistic regression | 92.60% | 740 | 5.0 s | 0.002 ms | 0.05 MB |

Prediction times are for the full test set on CPU, divided by 10,000.

<p float="left">
  <img src="reports/figures/cm_cnn.png" width="45%" />
  <img src="reports/figures/cm_logreg.png" width="45%" />
</p>

## Key findings

- **The CNN wins, but not by much.** 98.84% against the SVM's 98.59% is 25 fewer
  mistakes out of 10,000. On clean, centred digits a well-tuned classical model gets very close.
- **Model quality isn't just accuracy.** The CNN is also the smallest of the accurate
  models (0.83 MB) and predicts 20× faster than the SVM. The random forest needs 67 MB,
  and k-NN has to keep the training data around to make predictions.
- **The CNN's mistakes are digits a person might also misread.** Its biggest confusions are
  9 → 7 (15 times) and 2 → 7 (13 times), and 8 is its weakest digit. Logistic regression
  confuses shapes that only overlap in pixel space: 2 → 8 (36), 5 → 3 (33), 7 → 9 (33), 4 → 9 (31).
  A linear model on raw pixels can't separate those; convolutions learn strokes and shapes.
- **Real drawings are harder than the test set, and the gap between models grows.** On the
  live demo I drew each digit three times (30 drawings). The CNN got 29/30 and the SVM 28/30,
  close to their test accuracy. Logistic regression, the random forest and k-NN each dropped
  to 23/30 (77%), far below their 92–97% on the test set. Their mistakes clustered on
  **5 and 8**, which all three got wrong repeatedly. On top of that, k-NN struggled with 2s,
  the random forest with 4s, and logistic regression with 3s.
- **So, do we need deep learning?** On MNIST alone, not really: the SVM gets within 0.25 points.
  On real drawings the answer changes. The CNN (29/30) and SVM (28/30) held up, while the
  other classical models fell to 23/30. The CNN is also the smallest and fastest of the
  accurate models, so it's the one I'd deploy.

### On my own drawings (live demo, 30 digits)

| Model | Correct | Test accuracy |
|---|---|---|
| CNN | 29/30 (97%) | 98.84% |
| SVM RBF (PCA) | 28/30 (93%) | 98.59% |
| k-NN (PCA) | 23/30 (77%) | 97.50% |
| Random forest | 23/30 (77%) | 96.50% |
| Logistic regression | 23/30 (77%) | 92.60% |

## Project structure

```
├── app/
│   └── app.py           Gradio live demo
├── space/               Hugging Face Space config (README header, requirements)
├── models/              Saved trained models (not in git: cnn.pt, *.joblib)
├── notebooks/
│   ├── 01_cnn.ipynb
│   ├── 02_classical_ML.ipynb
│   └── 03_preprocess.ipynb
├── docs/                Planning notes
├── reports/             results.csv, train_times.csv, figures/
├── src/
│   ├── data.py          Loading, train/validation split
│   ├── preprocess.py    Drawn digit -> MNIST format
│   ├── models/          cnn.py, classical.py
│   ├── train_cnn.py
│   ├── train_classical.py
│   ├── evaluate.py      Compares all models on the test set
│   └── reports.py       Saves training times
└── tests/
```

## How to run

```bash
pip install -r requirements-dev.txt
python -m src.train_cnn
python -m src.train_classical
python -m src.evaluate
python app/app.py
pytest
```

### Deploy to Hugging Face Spaces

The demo runs on a free ZeroGPU Space. Upload the app, code, models and the Space config:

```bash
hf upload dimkon02/mnist-cnn-vs-classical space/README.md README.md --repo-type space
hf upload dimkon02/mnist-cnn-vs-classical space/requirements.txt requirements.txt --repo-type space
hf upload dimkon02/mnist-cnn-vs-classical app/app.py app/app.py --repo-type space
hf upload dimkon02/mnist-cnn-vs-classical src src --repo-type space --exclude "**/__pycache__/**"
hf upload dimkon02/mnist-cnn-vs-classical models models --repo-type space
```

## What I learned

- **Preprocessing decides whether a demo works.** A 99% test accuracy means nothing if the
  input doesn't look like the training data. Cropping, resizing to a 20×20 box and centring
  by centre of mass were needed before drawn digits were recognised at all.
- **Compare models on more than accuracy.** Size, prediction speed and training cost changed
  which model I'd actually deploy.
- **Deployment has its own problems.** Free Hugging Face Spaces now run on ZeroGPU, which needs
  GPU code to be marked with `@spaces.GPU`. The Space's default Python version installed an older
  scikit-learn than the one the models were saved with, so I pinned both.
