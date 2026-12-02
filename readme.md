---
title: Brain MRI Tumor Classifier
emoji: 🧠
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 8501
pinned: false
license: mit
short_description: PyTorch CNN + Grad-CAM for brain-tumor MRI classification.
---

# 🧠 Brain MRI Tumor Classifier

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/python-3.10--3.12-blue)](pyproject.toml)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.41-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![uv](https://img.shields.io/badge/managed%20with-uv-261230?logo=python&logoColor=white)](https://docs.astral.sh/uv/)
![GitHub issues](https://img.shields.io/github/issues/HalemoGPA/BrainMRI-Tumor-Classifier-Pytorch)
![GitHub pull requests](https://img.shields.io/github/issues-pr/HalemoGPA/BrainMRI-Tumor-Classifier-Pytorch)
![visitors](https://visitor-badge.laobi.icu/badge?page_id=HalemoGPA/BrainMRI-Tumor-Classifier-Pytorch)

A polished, portfolio-grade Streamlit **multi-page research dashboard** that
classifies brain MRI scans into **No Tumor**, **Pituitary**, **Glioma**, or
**Meningioma** using a custom PyTorch CNN, and explains every prediction with a
**Grad-CAM** heatmap.

> ⚠️ **For educational and research use only.** This app is not a medical
> device. Do not use these predictions for diagnosis or treatment decisions.

---

## 🗺️ Pages

| Page | What it shows |
|------|---------------|
| 🏠 **Dashboard** | Project introduction, objectives, supported classes, model and explainability overview, feature cards |
| 🔬 **Tumor Detection** | The original workflow: upload/sample → prediction → probabilities → Grad-CAM → PDF report |
| 🧠 **Explainable AI** | Original scan, Grad-CAM heatmap and overlay side by side; Score-CAM and SHAP explicitly marked **Pending** |
| ⚖️ **Model Comparison** | Custom CNN vs. VGG16 vs. AlexNet — transfer-model metrics appear only after held-out evaluation |
| 📊 **Model Performance** | Custom CNN measurements plus completed baseline accuracy, precision/recall/F1, confusion matrices and training curves |
| 🗂️ **Dataset Explorer** | Classes, preprocessing pipeline, bundled samples, recorded evaluation statistics |
| ℹ️ **About Project** | Problem statement, objectives, methodology, stack, limitations, future scope, disclaimer |

Measured results come from the executed training notebook (`notebooks/`); its
confusion matrix and training curves are stored in `docs/` as real artefacts.

## ✨ Features

- 🗂️ **Multi-page research dashboard** - `st.navigation` sidebar with icon-labelled pages
- 🎯 **4-class tumor classification** - No Tumor, Pituitary, Glioma, Meningioma
- 🔥 **Grad-CAM heatmap overlay** - see which MRI regions the model focused on
- 📊 **Per-class probability bar chart** - full confidence breakdown, not just the top label
- 🖼️ **One-click sample images** - try the app instantly without finding your own MRI
- 📄 **PDF report download** - original image, heatmap, prediction, probabilities, disclaimer
- 🌙 **Dark theme** out of the box
- 🐳 **Dockerized** for reproducible deploys
- 📦 **uv + `pyproject.toml`** - modern Python packaging, locked deps

## 🚀 Live demo

| Platform | Link |
|----------|------|
| Hugging Face Spaces | [huggingface.co/spaces/Halemo/brain-mri-tumor-classifier](https://huggingface.co/spaces/Halemo/brain-mri-tumor-classifier) |
| Streamlit Community Cloud | [brain-tumor-classification.streamlit.app](https://brain-tumor-classification.streamlit.app/) |

## 🖼️ Screenshots

> Capture these after your first run and commit them under `docs/`.
> See [docs/SCREENSHOTS.md](docs/SCREENSHOTS.md) for the shot list.

| Main view | Grad-CAM result |
|-----------|-----------------|
| ![main](docs/screenshot.png) | ![heatmap](docs/heatmap.png) |

## 🏃 Quickstart

Requires [`uv`](https://docs.astral.sh/uv/getting-started/installation/)
(`brew install uv` on macOS).

```bash
git clone https://github.com/HalemoGPA/BrainMRI-Tumor-Classifier-Pytorch.git
cd BrainMRI-Tumor-Classifier-Pytorch
uv sync
uv run streamlit run app.py
```

With an existing virtual environment (Windows):

```bat
venv\Scripts\activate
streamlit run app.py
```

Open <http://localhost:8501>, pick a page in the sidebar, and either upload an
MRI or click a sample on **Tumor Detection**.

### Run with Docker

```bash
docker build -t brain-mri .
docker run -p 8501:8501 brain-mri
```

## 🧠 Models

A compact CNN trained on the
[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset).

| Component | Spec |
|-----------|------|
| Input | 224×224 RGB, ImageNet normalization |
| Backbone | 4 × (Conv → BatchNorm → ReLU → MaxPool) |
| Head | Flatten → FC(512) → Dropout(0.5) → FC(num_classes) |
| Parameters | ~2.7 M |
| Weights file | [`models/model_38`](models/model_38) (11 MB) |

Training notebook: [`notebooks/`](notebooks/).

VGG16 and AlexNet transfer-learning runs are also supported. Their ImageNet
feature extractors are frozen while a new four-class head is trained on
`Dataset/Training`; each completed run is evaluated on `Dataset/Testing`.
Training commands and artifact paths are documented in
[`training/README.md`](training/README.md). Metrics stay in a training/evaluation
status until that model's held-out evaluation finishes.

```powershell
python -m training.main vgg16 --epochs 12 --batch-size 16 --patience 4
python -m training.main alexnet --epochs 12 --batch-size 16 --patience 4
python -m streamlit run app.py
```

## 📂 Project layout

```
.
├── app.py                       # entry point: page config, CSS, st.navigation
├── views/                       # one module per dashboard page
│   ├── dashboard.py
│   ├── tumor_detection.py
│   ├── explainable_ai.py
│   ├── model_comparison.py
│   ├── model_performance.py
│   ├── dataset_explorer.py
│   └── about.py
├── components/                  # reusable UI: styles, cards, sidebar, MRI input
│   ├── styles.py
│   ├── ui.py
│   └── inputs.py
├── src/
│   ├── model.py                 # CNN definition + checkpoint loader (unchanged)
│   ├── utils.py                 # predict, Grad-CAM, PDF report helpers
│   ├── inference.py             # cached model/inference/Grad-CAM/PDF pipeline
│   ├── config.py                # paths, labels, links, disclaimer
│   └── metrics.py               # measured results recorded by the training notebook
├── models/model_38              # trained weights (committed, unchanged)
├── sample/                      # 3 sample MRIs for the "Try a sample" buttons
├── docs/                        # screenshots + measured confusion matrix / curves
├── notebooks/                   # training + evaluation notebooks
├── .streamlit/config.toml       # dark theme + server config
├── pyproject.toml               # canonical dependency spec (uv)
├── requirements.txt             # auto-generated via `uv export` (Streamlit Cloud)
├── runtime.txt                  # Python pin for Streamlit Cloud
├── Dockerfile                   # for HF Spaces / any container host
└── huggingface-space.md         # HF Spaces deploy guide
```

## ☁️ Deployment

### Hugging Face Spaces

See [huggingface-space.md](huggingface-space.md) for the full step-by-step
using the modern `hf` CLI.

### Streamlit Community Cloud

1. Push the repo to GitHub.
2. Go to <https://share.streamlit.io>, **New app**, point at `app.py`.
3. The app reads `requirements.txt` (auto-generated from `pyproject.toml`)
   and `.streamlit/config.toml` automatically.

To regenerate `requirements.txt` after editing `pyproject.toml`:

```bash
uv export --no-hashes --no-dev --no-emit-project -o requirements.txt
```

## 📜 License

[MIT](LICENSE)

## 🙏 Acknowledgments

- Dataset by [Masoud Nickparvar](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- Grad-CAM via [`pytorch-grad-cam`](https://github.com/jacobgil/pytorch-grad-cam)
