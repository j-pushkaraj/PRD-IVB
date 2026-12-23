<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f172a,50:0d9488,100:10b981&height=210&section=header&text=PRD-IVB&fontSize=46&fontColor=ffffff&fontAlignY=38&desc=One-Class%20Visual%20Anomaly%20Detector%20for%20Quality%20Inspection&descAlignY=60&descSize=17&animation=fadeIn" width="100%" alt="PRD-IVB Banner" />
  <p>
    <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=16&duration=3000&pause=1000&color=2DD4BF&center=true&vCenter=true&width=760&height=34&lines=One-Class+Manufacturing+QA+Trained+Exclusively+on+Good+Samples;2048-D+ResNet50+Median+%2B+MAD+Feature+Distance+Thresholding;Dual+Inspection+Consoles+Built+with+Flask+and+Gradio" alt="Animated Highlights" />
  </p>


  <br />

  <!-- Tech Stack Badges -->
  <p>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
    <img src="https://img.shields.io/badge/Torchvision-ResNet50-0D9488?style=for-the-badge&logo=pytorch&logoColor=white" alt="Torchvision ResNet50" />
    <img src="https://img.shields.io/badge/Flask-Web%20Console-0F172A?style=for-the-badge&logo=flask&logoColor=white" alt="Flask" />
    <img src="https://img.shields.io/badge/Gradio-Quick%20UI-F97316?style=for-the-badge&logo=gradio&logoColor=white" alt="Gradio" />
    <img src="https://img.shields.io/badge/Tailwind%20CSS-Inspection%20UI-10B981?style=for-the-badge&logo=tailwindcss&logoColor=white" alt="Tailwind CSS" />
  </p>

  <!-- GitHub Dynamic Badges -->
  <p>
    <img src="https://img.shields.io/github/stars/j-pushkaraj/PRD-IVB?style=for-the-badge&color=0f172a&logo=github" alt="GitHub Stars" />
    <img src="https://img.shields.io/github/forks/j-pushkaraj/PRD-IVB?style=for-the-badge&color=0d9488&logo=github" alt="GitHub Forks" />
    <img src="https://img.shields.io/github/repo-size/j-pushkaraj/PRD-IVB?style=for-the-badge&color=059669" alt="Repo Size" />
    <img src="https://img.shields.io/github/last-commit/j-pushkaraj/PRD-IVB?style=for-the-badge&color=10b981" alt="Last Commit" />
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
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg?v=3" width="100%" alt="" />
</div>

<a id="overview"></a>
## 🌟 Overview

**PRD-IVB** is a **one-class visual anomaly detection system** engineered for manufacturing and industrial quality inspection where defect samples are rare or unknown. Trained **exclusively on `GOOD` ("golden run") reference images**, it fuses **deep ResNet50 feature-space distance modeling** (robust Median + MAD thresholding) with **CNN semantic verification** to classify incoming items as **`GOOD`** or **`NOT_GOOD`** — accompanied by quantitative distance metrics and human-readable CNN explanations.

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg?v=3" width="100%" alt="" />
</div>

<a id="features"></a>
## ✨ Key Features

| Feature | Description |
| :--- | :--- |
| 🎯 **Zero-Defect One-Class Training** | Learns solely from normal samples placed in `data/golden_run/` (includes 133 reference images out of the box) — no labeled defect dataset required. |
| 🔁 **Automated Golden-Run Augmentation** | Expands each `GOOD` sample with 5 robust augmentations (`RandomResizedCrop`, `ColorJitter`, `RandomHorizontalFlip`) saved to `data/augmented/good/` before fitting the feature distribution. |
| 📏 **Robust Median + MAD Thresholding** | Computes 2048-D `ResNet50` embeddings, fits a centroid in feature space, and derives an outlier-resistant boundary: `threshold = median_dist + 2.5 × MAD`. |
| 🧠 **Hybrid Semantic Verification** | Cross-checks the pretrained `ResNet50` classifier's top predicted ImageNet categories against the top-5 learned `GOOD` reference semantics (`good_labels`) to catch out-of-domain objects that happen to sit near the centroid. |
| 🖥️ **Dual Inspection Interfaces** | Ships with both a polished **Flask + Tailwind CSS Inspection Console** (`web_app.py`) with inline base64 image preview and a standalone **Gradio Web UI** (`predict.py`). |
| ⚡ **GPU / CPU Auto-Acceleration** | Automatically leverages CUDA when available (`cuda` / `cpu`) and runs inference under `@torch.no_grad()` for low-latency inspection. |

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg?v=3" width="100%" alt="" />
</div>

<a id="architecture"></a>
## 🏗️ System Architecture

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

    style Training fill:#f0fdfa,stroke:#0d9488,stroke-width:2px,color:#134e4a
    style Inference fill:#f8fafc,stroke:#0f172a,stroke-width:2px,color:#0f172a
    style Ckpt fill:#ccfbf1,stroke:#0f766e,stroke-width:2px,color:#134e4a
    style Good fill:#d1fae5,stroke:#10b981,stroke-width:2px,color:#065f46
    style NotGood fill:#ffe4e6,stroke:#e11d48,stroke-width:2px,color:#881337
    style Gate fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
```

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg?v=3" width="100%" alt="" />
</div>

<a id="tech-stack"></a>
## 🛠️ Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Deep Learning Backbone** | ![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![Torchvision](https://img.shields.io/badge/Torchvision-ResNet50%20DEFAULT-0D9488?style=flat-square&logo=pytorch&logoColor=white) | 2048-D feature embeddings, ImageNet semantic probabilities & image transforms |
| **Image Processing** | ![Pillow](https://img.shields.io/badge/Pillow-9.0%2B-10B981?style=flat-square&logo=python&logoColor=white) | RGB image loading, augmentation export & in-memory upload decoding |
| **Web Inspection Console** | ![Flask](https://img.shields.io/badge/Flask-2.2%2B-0F172A?style=flat-square&logo=flask&logoColor=white) ![Tailwind CSS](https://img.shields.io/badge/Tailwind%20CSS-CDN-06B6D4?style=flat-square&logo=tailwindcss&logoColor=white) | Multipart image upload, base64 preview, stats & CNN explanation panel |
| **Interactive Prototyping UI** | ![Gradio](https://img.shields.io/badge/Gradio-3.0%2B-F97316?style=flat-square&logo=gradio&logoColor=white) | One-command alternative drag-and-drop inspection interface |

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg?v=3" width="100%" alt="" />
</div>

<a id="getting-started"></a>
## 🚀 Getting Started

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
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg?v=3" width="100%" alt="" />
</div>

<a id="structure"></a>
## 📂 Project Structure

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
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg?v=3" width="100%" alt="" />
</div>

<a id="modules"></a>
## ⚙️ Decision Rules & Module Breakdown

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
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg?v=3" width="100%" alt="" />
</div>

## 👤 Author

<div align="center">
  <strong>Pushkaraj Joshi</strong><br />
  <a href="https://github.com/j-pushkaraj">
    <img src="https://img.shields.io/badge/GitHub-j--pushkaraj-0d9488?style=for-the-badge&logo=github&logoColor=white" alt="Pushkaraj Joshi GitHub" />
  </a>

  <br /><br />
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f172a,50:0d9488,100:10b981&height=110&section=footer" width="100%" alt="PRD-IVB Footer" />
</div>
