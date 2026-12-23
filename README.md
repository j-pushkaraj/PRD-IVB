<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=soft&color=0:090a0f,55:111827,100:1e293b&height=175&section=header&text=PRD-IVB&fontSize=38&fontColor=f8fafc&fontAlignY=42&desc=One-Class%20Visual%20Anomaly%20Detector%20for%20Quality%20Inspection&descColor=94a3b8&descAlignY=66&descSize=15&animation=fadeIn" width="100%" alt="PRD-IVB Banner" />

  <br />

  <!-- Tech Stack Badges -->
  <p>
    <img src="https://img.shields.io/badge/Python-3.10%2B-1E293B?logo=python&style=flat-square&labelColor=090A0F&logoColor=E2E8F0" alt="Python" />
    <img src="https://img.shields.io/badge/PyTorch-2.0%2B-1E293B?logo=pytorch&style=flat-square&labelColor=090A0F&logoColor=E2E8F0" alt="PyTorch" />
    <img src="https://img.shields.io/badge/Torchvision-ResNet50-1E293B?logo=pytorch&style=flat-square&labelColor=090A0F&logoColor=E2E8F0" alt="Torchvision ResNet50" />
    <img src="https://img.shields.io/badge/Flask-Web%20Console-1E293B?logo=flask&style=flat-square&labelColor=090A0F&logoColor=E2E8F0" alt="Flask" />
    <img src="https://img.shields.io/badge/Gradio-Quick%20UI-1E293B?logo=gradio&style=flat-square&labelColor=090A0F&logoColor=E2E8F0" alt="Gradio" />
    <img src="https://img.shields.io/badge/Tailwind%20CSS-Inspection%20UI-1E293B?logo=tailwindcss&style=flat-square&labelColor=090A0F&logoColor=E2E8F0" alt="Tailwind CSS" />
  </p>

  <!-- GitHub Dynamic Badges -->
  <p>
    <img src="https://img.shields.io/github/stars/j-pushkaraj/PRD-IVB?logo=github&style=flat-square&labelColor=090A0F&logoColor=E2E8F0&color=1E293B" alt="GitHub Stars" />
    <img src="https://img.shields.io/github/forks/j-pushkaraj/PRD-IVB?logo=github&style=flat-square&labelColor=090A0F&logoColor=E2E8F0&color=1E293B" alt="GitHub Forks" />
    <img src="https://img.shields.io/github/repo-size/j-pushkaraj/PRD-IVB?style=flat-square&labelColor=090A0F&color=1E293B" alt="Repo Size" />
    <img src="https://img.shields.io/github/last-commit/j-pushkaraj/PRD-IVB?style=flat-square&labelColor=090A0F&color=1E293B" alt="Last Commit" />
  </p>

  <!-- Quick Anchor Nav Bar -->
  <p>
    <a href="#overview"><strong>Overview</strong></a> •
    <a href="#features"><strong>Features</strong></a> •
    <a href="#architecture"><strong>Architecture</strong></a> •
    <a href="#tech-stack"><strong>Tech Stack</strong></a> •
    <a href="#getting-started"><strong>Getting Started</strong></a> •
    <a href="#structure"><strong>Structure</strong></a> •
    <a href="#modules"><strong>Modules</strong></a>
  </p>
</div>

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg" width="100%" alt="" />
</div>

<a id="overview"></a>
## Overview

**PRD-IVB** is a **one-class visual anomaly detection system** engineered for manufacturing and industrial quality inspection where defect samples are rare or unknown. Trained **exclusively on `GOOD` ("golden run") reference images**, it fuses **deep ResNet50 feature-space distance modeling** (robust Median + MAD thresholding) with **CNN semantic verification** to classify incoming items as **`GOOD`** or **`NOT_GOOD`** — accompanied by quantitative distance metrics and human-readable CNN explanations.

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg" width="100%" alt="" />
</div>

<a id="features"></a>
## Key Features

| Feature | Description |
| :--- | :--- |
| 🎯 **Zero-Defect One-Class Training** | Learns solely from normal samples placed in `data/golden_run/` (includes 133 reference images out of the box) — no labeled defect dataset required. |
| 🔁 **Automated Golden-Run Augmentation** | Expands each `GOOD` sample with 5 robust augmentations (`RandomResizedCrop`, `ColorJitter`, `RandomHorizontalFlip`) saved to `data/augmented/good/` before fitting the feature distribution. |
| 📏 **Robust Median + MAD Thresholding** | Computes 2048-D `ResNet50` embeddings, fits a centroid in feature space, and derives an outlier-resistant boundary: `threshold = median_dist + 2.5 × MAD`. |
| 🧠 **Hybrid Semantic Verification** | Cross-checks the pretrained `ResNet50` classifier's top predicted ImageNet categories against the top-5 learned `GOOD` reference semantics (`good_labels`) to catch out-of-domain objects that happen to sit near the centroid. |
| 🖥️ **Dual Inspection Interfaces** | Ships with both a polished **Flask + Tailwind CSS Inspection Console** (`web_app.py`) with inline base64 image preview and a standalone **Gradio Web UI** (`predict.py`). |
| ⚡ **GPU / CPU Auto-Acceleration** | Automatically leverages CUDA when available (`cuda` / `cpu`) and runs inference under `@torch.no_grad()` for low-latency inspection. |

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg" width="100%" alt="" />
</div>

<a id="architecture"></a>
## System Architecture

```mermaid
flowchart TD
    subgraph Training["One-Class Training Pipeline (main.py)"]
        Golden["data/golden_run/\n(133 GOOD Reference Images)"]
        Aug["Augmentation Pipeline\n(5x Crop, ColorJitter, Flip)"]
        ResFeat["ResNet50 Feature Extractor\n(fc = Identity, 2048-D)"]
        ResCls["ResNet50 Classifier\n(Top-5 Semantic Labels)"]
        Fit["Fit Centroid, Median & MAD\nThreshold = Median + 2.5 * MAD"]
        Ckpt[("models/one_class_good_detector.pth")]
    end

    subgraph Inference["Hybrid Inspection Engine (web_app.py / predict.py)"]
        Upload["Uploaded Inspection Image"]
        DistCheck["Euclidean Distance Check\ndist <= threshold"]
        SemCheck["Semantic Check\nCNN Label in GOOD_LABELS"]
        Gate{"dist_good AND sem_good?"}
        Good["GOOD\n(Matches Golden Run)"]
        NotGood["NOT_GOOD\n(Anomalous + Top-3 CNN Labels)"]
    end

    Golden --> Aug
    Golden --> ResFeat
    Aug --> ResFeat
    Golden --> ResCls
    ResFeat --> Fit
    Fit --> Ckpt
    ResCls --> Ckpt

    Upload --> DistCheck
    Upload --> SemCheck
    Ckpt --> DistCheck
    Ckpt --> SemCheck
    DistCheck --> Gate
    SemCheck --> Gate
    Gate -->|Yes| Good
    Gate -->|No| NotGood

    style Training fill:#0f172a,stroke:#64748b,stroke-width:1.5px,color:#f8fafc
    style Inference fill:#111827,stroke:#818cf8,stroke-width:1.5px,color:#f8fafc
    style Ckpt fill:#1e293b,stroke:#94a3b8,stroke-width:1.5px,color:#f8fafc
    style Good fill:#0b1120,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc
    style NotGood fill:#171c2b,stroke:#a5b4fc,stroke-width:1.5px,color:#f8fafc
    style Gate fill:#0f172a,stroke:#64748b,stroke-width:1.5px,color:#f8fafc
```

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg" width="100%" alt="" />
</div>

<a id="tech-stack"></a>
## Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Deep Learning Backbone** | ![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-1E293B?logo=pytorch&style=flat-square&labelColor=090A0F&logoColor=E2E8F0) ![Torchvision](https://img.shields.io/badge/Torchvision-ResNet50%20DEFAULT-1E293B?logo=pytorch&style=flat-square&labelColor=090A0F&logoColor=E2E8F0) | 2048-D feature embeddings, ImageNet semantic probabilities & image transforms |
| **Image Processing** | ![Pillow](https://img.shields.io/badge/Pillow-9.0%2B-1E293B?logo=python&style=flat-square&labelColor=090A0F&logoColor=E2E8F0) | RGB image loading, augmentation export & in-memory upload decoding |
| **Web Inspection Console** | ![Flask](https://img.shields.io/badge/Flask-2.2%2B-1E293B?logo=flask&style=flat-square&labelColor=090A0F&logoColor=E2E8F0) ![Tailwind CSS](https://img.shields.io/badge/Tailwind%20CSS-CDN-1E293B?logo=tailwindcss&style=flat-square&labelColor=090A0F&logoColor=E2E8F0) | Multipart image upload, base64 preview, stats & CNN explanation panel |
| **Interactive Prototyping UI** | ![Gradio](https://img.shields.io/badge/Gradio-3.0%2B-1E293B?logo=gradio&style=flat-square&labelColor=090A0F&logoColor=E2E8F0) | One-command alternative drag-and-drop inspection interface |

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg" width="100%" alt="" />
</div>

<a id="getting-started"></a>
## Getting Started

### Prerequisites
- **Python 3.10+**
- Internet access on first run so `torchvision` can download pretrained `ResNet50_Weights.DEFAULT`

### 1. Clone the Repository
```bash
git clone https://github.com/j-pushkaraj/PRD-IVB.git
cd PRD-IVB
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python3 -m venv venv
source venv/bin/activate      # macOS / Linux
# venv\Scripts\activate       # Windows

pip install -r requirements.txt
```

### 3. Train the One-Class Golden-Run Model
*(Required before running either web UI — generates `models/one_class_good_detector.pth` and `data/augmented/good/`.)*
```bash
python main.py
```
> [!TIP]
> To adapt PRD-IVB to your own product line, replace the images in `data/golden_run/` with your own `GOOD` reference samples and re-run `python main.py`.

### 4. Launch an Inspection Interface

**Option A — Flask + Tailwind Inspection Console (Recommended):**
```bash
python web_app.py
```
Open **`http://127.0.0.1:5000`** in your browser.

**Option B — Gradio Quick Demo UI:**
```bash
python predict.py
```
Open the local Gradio URL printed in the terminal (default **`http://127.0.0.1:7860`**).

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg" width="100%" alt="" />
</div>

<a id="structure"></a>
## Project Structure

```text
PRD-IVB/
├── main.py                             # One-class trainer: 5x augmentation, ResNet50 embeddings, MAD & semantic fit
├── web_app.py                          # Flask inspection web app (GET/POST /) with base64 preview
├── predict.py                          # Standalone Gradio visual inspection interface
├── requirements.txt                    # PyTorch, Torchvision, Pillow, Flask, Gradio
├── .gitignore                          # Excludes generated checkpoints & augmented cache
├── templates/
│   └── index.html                      # Dark Tailwind CSS upload, preview, stats & CNN explanation UI
├── data/
│   ├── golden_run/                     # 133 reference GOOD images (preloaded golden-run set)
│   └── augmented/good/                 # Generated at training time by main.py
└── models/
    └── one_class_good_detector.pth     # Generated at training time by main.py
```

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg" width="100%" alt="" />
</div>

<a id="modules"></a>
## Decision Rules & Module Breakdown

<details>
<summary><strong>Click to expand Hybrid Thresholding & Script Details</strong></summary>

### Checkpoint Contents (`models/one_class_good_detector.pth`)
Saved by `main.py` via `torch.save(state, MODEL_PATH)`:
- `center`: Mean 2048-D ResNet50 feature vector across all original + augmented `GOOD` images
- `median_dist` & `mad_dist`: Median and Median Absolute Deviation of Euclidean distances to `center`
- `k`: Scale multiplier (`2.5`) and `threshold` (`median_dist + 2.5 * mad_dist`)
- `backbone`: `"resnet50"`
- `good_labels`: Top-5 highest-weighted ImageNet semantic categories observed across `data/golden_run/`

### Inference Comparison (`web_app.py` vs. `predict.py`)

| Module | Interface | Route / Port | Distance Rule | Semantic Rule |
| :--- | :--- | :--- | :--- | :--- |
| `web_app.py` | Flask + Tailwind CSS | `GET/POST /` (`:5000`) | `dist <= THRESH` | Top-1 label in `GOOD_LABELS` with `prob >= 0.25` |
| `predict.py` | Gradio `gr.Interface` | Local Gradio (`:7860`) | `dist <= THRESH` | Any of Top-3 labels in `GOOD_LABELS` with `prob >= 0.30` |

### Output Telemetry
Every inspection reports:
- **Prediction:** `GOOD` or `NOT_GOOD`
- **Model Stats:** `Distance`, `Threshold`, `Anomaly score (z-like) = (dist - median) / max(MAD, 1e-3)`, `Distance-OK`, `Semantic-OK`, and `GOOD labels (train)`
- **CNN Explanation:** Top-3 ImageNet semantic classes with softmax confidence scores

</details>

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg" width="100%" alt="" />
</div>

## Author

<div align="center">
  <strong>Pushkaraj Joshi</strong><br />
  <a href="https://github.com/j-pushkaraj">
    <img src="https://img.shields.io/badge/GitHub-j--pushkaraj-1E293B?logo=github&style=flat-square&labelColor=090A0F&logoColor=E2E8F0" alt="Pushkaraj Joshi GitHub" />
  </a>

  <br /><br />
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/footer.svg" width="100%" alt="PRD-IVB Footer" />
</div>
