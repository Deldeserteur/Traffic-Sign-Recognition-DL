# Traffic Sign Recognition and Classification Using Deep Learning Architectures

An academically rigorous, reproducible PyTorch deep learning project investigating and comparing three convolutional neural network architectures on the **German Traffic Sign Recognition Benchmark (GTSRB)**.

> **Safety Notice:** This project is an academic research prototype developed for educational and experimental evaluation. It is **not** certified, validated, or intended for deployment in real-world autonomous driving or vehicle safety systems.

---

## 1. Project Overview

Accurate recognition of traffic signs is a core perception task in Advanced Driver-Assistance Systems (ADAS) and autonomous vehicles. Real-world traffic sign images exhibit challenging variations in illumination, viewing angle, occlusion, motion blur, weather conditions, and class imbalance.

This project designs, implements, trains, and compares three distinct Deep Learning architectures under a consistent experimental protocol:

1. **Custom CNN (from scratch):** Baseline convolutional architecture with Convolution, Batch Normalization, ReLU, MaxPooling, Dropout, and Fully Connected layers.
2. **ResNet18 (Transfer Learning):** Pretrained residual network exploring feature extraction (frozen backbone) vs. fine-tuning.
3. **MobileNetV2 (Transfer Learning):** Lightweight architecture using depthwise separable convolutions and inverted residual blocks, evaluated for accuracy, inference latency, and model size.

---

## 2. Dataset Information

- **Dataset:** German Traffic Sign Recognition Benchmark (GTSRB)
- **Kaggle Source:** `meowmeowmeowmeowmeow/gtsrb-german-traffic-sign`
  ([Kaggle Dataset Link](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign))
- **Expected Characteristics (verified programmatically in Phase 2):**
  - 43 traffic sign classes
  - Approximately 51,839 RGB images (39,209 training + 12,630 test)
  - Variable original image dimensions

> **Note:** Raw dataset files and API credentials are excluded from version control via `.gitignore`.

---

## 3. Repository Structure

```text
traffic-sign-recognition/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   ├── 01_environment_setup.ipynb       # Phase 1: Environment, GPU, seeds, Kaggle setup
│   ├── 02_dataset_exploration.ipynb     # Phase 2: Dataset download, verification & EDA
│   ├── 03_data_preprocessing.ipynb      # Phase 3: Splits, transforms & augmentation
│   ├── 04_custom_cnn_training.ipynb     # Phase 4: Custom CNN training & evaluation
│   ├── 05_resnet18_training.ipynb       # Phase 4: ResNet18 transfer learning & fine-tuning
│   ├── 06_mobilenetv2_training.ipynb    # Phase 4: MobileNetV2 training & efficiency analysis
│   └── 07_model_comparison.ipynb        # Phase 6: Unified comparative analysis
│
├── src/
│   ├── __init__.py
│   ├── config.py                        # Paths, hyperparameters, seeds, 43 GTSRB class names
│   ├── utils.py                         # Reproducibility, device detection, diagnostics, I/O
│   ├── dataset.py                       # (Phase 3) PyTorch Dataset & stratified splitting
│   ├── preprocessing.py                 # (Phase 3) Resize, tensor conversion, normalization
│   ├── augmentation.py                  # (Phase 3) Domain-safe traffic sign augmentations
│   ├── models/
│   │   ├── __init__.py
│   │   ├── custom_cnn.py                # (Phase 4) Custom CNN architecture
│   │   ├── resnet18.py                  # (Phase 4) Pretrained ResNet18 wrapper
│   │   └── mobilenetv2.py               # (Phase 4) Pretrained MobileNetV2 wrapper
│   ├── train.py                         # (Phase 4) Reusable training & validation engine
│   ├── evaluate.py                      # (Phase 5) Test metrics, confusion matrix, error analysis
│   ├── predict.py                       # (Phase 7) Inference pipeline & Gradio demo
│
├── outputs/
│   ├── figures/
│   ├── metrics/
│   ├── predictions/
│   └── confusion_matrices/
│
├── checkpoints/
│
└── reports/
    ├── project_report.md                # (Phase 8) Full academic report
    └── results.md                       # (Phase 6/8) Consolidated experimental results
```

---

## 4. Environment Setup

### Option A: Google Colab (Recommended Primary Training Environment)

1. Open [Google Colab](https://colab.research.google.com/) and upload or sync this repository (e.g., via Google Drive or GitHub).
2. Enable GPU acceleration: **Runtime -> Change runtime type -> Hardware accelerator -> T4 GPU** (or A100/L4 if available).
3. Open `notebooks/01_environment_setup.ipynb` and run all cells top-to-bottom.

### Option B: Local Development (VS Code + Python Virtual Environment)

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install PyTorch with CUDA support matching your NVIDIA GPU (or CPU-only if no GPU):
   ```powershell
   # Example for CUDA 12.4:
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   ```
3. Install the remaining project dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
4. Open `notebooks/01_environment_setup.ipynb` in VS Code and select the `.venv` Python kernel.

---

## 5. Secure Kaggle API Configuration

Never hardcode your Kaggle username/key in notebooks or commit `kaggle.json` to Git.

1. Log in to [Kaggle](https://www.kaggle.com/) -> click your profile picture -> **Settings** -> **API** -> **Create New Token**. This downloads `kaggle.json`.
2. **In Google Colab:** Upload `kaggle.json` inside a runtime session into `/root/.kaggle/kaggle.json` (with `chmod 600`) or load `KAGGLE_USERNAME` / `KAGGLE_KEY` via Colab Secrets. Detailed runnable cells are provided in `notebooks/01_environment_setup.ipynb`.
3. **Locally (Windows):** Place `kaggle.json` in `C:\Users\<YourUsername>\.kaggle\kaggle.json`.

---

## 6. Project Roadmap & Progress

- [x] **Phase 1:** Project structure, configuration, environment verification & Kaggle setup
- [ ] **Phase 2:** Dataset download, integrity check & Exploratory Data Analysis (EDA)
- [ ] **Phase 3:** Data preprocessing, domain-safe augmentation & stratified splitting
- [ ] **Phase 4:** Model implementations & training (Custom CNN, ResNet18, MobileNetV2)
- [ ] **Phase 5:** Evaluation on untouched official test set & error analysis
- [ ] **Phase 6:** Comparative performance & efficiency benchmarking
- [ ] **Phase 7:** Prediction module & interactive Gradio demo
- [ ] **Phase 8:** Final academic report (`reports/project_report.md` & `reports/results.md`)
