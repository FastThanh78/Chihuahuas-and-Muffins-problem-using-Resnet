# Chihuahua vs. Muffin Image Classification with ResNet

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![ONNX](https://img.shields.io/badge/ONNX-Exported%20Models-005CED?logo=onnx&logoColor=white)](https://onnx.ai/)
[![Gradio](https://img.shields.io/badge/Gradio-Grad--CAM%20Demo-FF7C00?logo=gradio&logoColor=white)](https://www.gradio.app/)
[![Course](https://img.shields.io/badge/VNUHCM--UIT-CS114.R11%20Machine%20Learning-1E3A8A)](#9-contributors--course-info)

A comprehensive study and end-to-end machine learning project tackling the classic **Chihuahua vs. Muffin** binary image classification challenge. We systematically benchmark **six models across three paradigms** — handcrafted classical ML (**Random Forest**), CNNs trained from scratch (**AlexNet**, **ResNet-18**), and ImageNet-pretrained transfer learning (**ResNet-18**, **ResNet-34**, **ResNet-50**) — under a unified data split and evaluation protocol, accompanied by **ONNX exports** and an interactive **Grad-CAM** explainability web app built with Gradio.

> **Highlight Results (Independent Test Set — 1,184 images):**
> - **ResNet-50 (Fine-tune)** achieves the highest accuracy (**99.92%**, only **1** error / 1,184 images) and Macro F1-Score (**99.91%**).
> - **ResNet-18 (Fine-tune)** achieves **99.75%** accuracy (3 errors) with the **lowest Log Cross-Entropy Loss (`0.0043`)** — 3× lower than ResNet-50 (`0.0129`) — while using less than half the parameters (**11.18M** vs. **23.51M**), making it the best overall model in accuracy, calibration, and efficiency.

---

## Table of Contents

- [1. Overview & Problem Statement](#1-overview--problem-statement)
- [2. Dataset & Preprocessing Pipeline](#2-dataset--preprocessing-pipeline)
- [3. Models & Methodology](#3-models--methodology)
- [4. Experimental Results](#4-experimental-results)
- [5. Visual Explainability & Interactive Grad-CAM Demo](#5-visual-explainability--interactive-grad-cam-demo)
- [6. Repository Structure](#6-repository-structure)
- [7. Getting Started](#7-getting-started)
- [8. Key Takeaways & Future Work](#8-key-takeaways--future-work)
- [9. Contributors & Course Info](#9-contributors--course-info)
- [10. References](#10-references)

---

## 1. Overview & Problem Statement

Originating as a viral 2016 meme, **Chihuahua vs. Muffin** has become a classic benchmark for fine-grained visual ambiguity in computer vision. Although the two classes belong to completely unrelated semantic categories, they share strong low-level visual similarities:

- **Overlapping color distributions:** warm golden, brown, and beige hues dominate both Chihuahua fur and baked muffin crusts.
- **Confusing local spot patterns:** a Chihuahua's dark eyes and nose closely mimic blueberries or chocolate chips embedded in a muffin.
- **High intra-class variability:** real-world images include diverse lighting, camera angles, cropped views, illustrations, and cluttered backgrounds.

As a result, classifiers relying purely on low-level color/texture statistics or shallow features are easily misled. Solving the task reliably requires learning **global geometric and structural representations** (facial symmetry, ears, snout vs. muffin dome, baking paper liner, and crumb texture).

| Chihuahua Samples | Muffin Samples |
| :---: | :---: |
| <img src="slide_assets/chihuahua_grid.png" alt="Chihuahua sample grid" width="380"/> | <img src="slide_assets/muffin_grid.png" alt="Muffin sample grid" width="380"/> |

---

## 2. Dataset & Preprocessing Pipeline

### Dataset Split

We use the [Muffin vs Chihuahua — Image Classification](https://www.kaggle.com/datasets/samuelcortinhas/muffin-vs-chihuahua-image-classification) dataset from Kaggle (**5,917 images** total; 99.93% RGB and 4 grayscale images converted to RGB). To ensure a strictly fair comparison, **all 6 models share the exact same deterministic Train / Validation / Test split** (`torch.randperm` with `SEED = 10`, reserving 10% of the training folder for validation):

| Split | Chihuahua | Muffin | Total | Share |
| :--- | :---: | :---: | :---: | :---: |
| **Train** (90% of train set) | 2,283 | 1,977 | **4,260** | 72.00% |
| **Validation** (10% of train set, `seed=10`) | 276 | 197 | **473** | 7.99% |
| **Test** (strictly held-out) | 640 | 544 | **1,184** | 20.01% |
| **Total** | **3,199** (54.06%) | **2,718** (45.94%) | **5,917** | **100.00%** |

### Preprocessing & Anti-Leakage Normalization

1. **One-time offline preprocessing ([`data_process.py`](data_process.py)):** Convert every raw image to 3-channel `RGB`, resize the shorter edge to `256 px` while preserving aspect ratio (`transforms.Resize(256)`), and save to `Data/Processed/` as JPEG (`quality=95`).
2. **Spatial transforms (`224×224`):**
   - *ResNet training:* `RandomResizedCrop(224, scale=(0.7, 1.0))` + `RandomHorizontalFlip()`.
   - *Validation, Test, AlexNet, and Random Forest:* deterministic `CenterCrop(224)` (no augmentation).
3. **Dual normalization strategy (zero data leakage):**
   - **From-scratch CNNs** (`ResNet-18 Scratch`, `AlexNet Scratch`): normalized using mean/std computed strictly on the 4,260 training images ([`Data/Processed/stats.json`](Data/Processed/stats.json)): `mean = [0.6420, 0.5714, 0.5082]`, `std = [0.2886, 0.2928, 0.3088]`.
   - **Fine-tuned ResNets** (`ResNet-18/34/50 Fine-tune`): normalized using standard ImageNet-1K statistics: `mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`.

<p align="center">
  <img src="slide_assets/full_pipeline_illustration.png" alt="Full Data Preprocessing Pipeline" width="100%"/>
</p>

---

## 3. Models & Methodology

We evaluate six models spanning three progressive modeling paradigms:

### 3.1. Classical Machine Learning — Random Forest (HSV)
- **Implementation:** [`random forest/random_forest.py`](random%20forest/random_forest.py), [`random forest/train.py`](random%20forest/train.py), [`random forest/compare_feature_sets.py`](random%20forest/compare_feature_sets.py)
- **Feature extraction:** `CenterCrop(224) → Resize(128×128) →` normalized 3D HSV color histogram with `16 Hue × 4 Saturation × 4 Value = 256` bins (position-invariant pixel proportions summing to 1; ~0.07 ms/image).
- **Classifier:** `RandomForestClassifier(n_estimators=300, criterion="gini", max_features="sqrt", random_state=42)` (fits in ~0.9 s on CPU).
- **Feature ablation:** We also benchmark **HOG** (Dalal & Triggs, `16×16` cells, 9 bins, `2×2` L2-Hys blocks → 1,764 features) and **HSV + HOG** (2,020 features) under the exact same split and forest configuration (details in [`random forest/Bao_cao_Random_Forest.docx`](random%20forest/Bao_cao_Random_Forest.docx)).

### 3.2. Convolutional Neural Networks Trained from Scratch
- **Simplified AlexNet (`2.73M` params — [`alexnet/alexnet_scratch.py`](alexnet/alexnet_scratch.py)):** Preserves the classic 5 convolutional layers (`11-5-3-3-3`, channels `64→192→384→256→256`) with two modern adaptations for a 4,260-image dataset:
  - `BatchNorm2d` after every convolution (replacing Local Response Normalization).
  - `AdaptiveAvgPool2d(1)` + compact MLP head (`256 → 512 → 256 → 2`, Dropout `0.5`) replacing the 58.6M-parameter FC block, reducing total parameters from **61.1M → 2.73M**.
  - Detailed analysis available in [`alexnet/Bao_cao_AlexNet.docx`](alexnet/Bao_cao_AlexNet.docx).
- **Custom ResNet-18 (`11.18M` params — [`resnet18_scratch.py`](resnet18_scratch.py)):** Built from scratch in PyTorch with `BasicBlock` residual skip connections (`F(x) + x`, with `1×1` projection shortcuts for downsampling), `7×7` conv stem + MaxPool, 4 residual stages (`64 → 128 → 256 → 512`), Global Average Pooling, and a 2-class linear head. Residual identity paths mitigate vanishing gradients by turning deep chain-rule products into additive gradient highways.

### 3.3. Transfer Learning — Fine-Tuned ResNet Family
- **Implementation:** [`resnet_built_in.py`](resnet_built_in.py), [`train.py`](train.py)
- Pre-trained `torchvision` backbones initialized from **ImageNet-1K** (`IMAGENET1K_V1` for **ResNet-18** and **ResNet-34**; `IMAGENET1K_V2` for **ResNet-50**), with the final `fc` layer replaced by `nn.Linear(in_features, 2)` and fine-tuned end-to-end.

### Hyperparameter Summary

| Hyperparameter | Random Forest (HSV) | AlexNet (Scratch) | ResNet-18 (Scratch) | ResNet-18 / 34 / 50 (Fine-tune) |
| :--- | :---: | :---: | :---: | :---: |
| **Input & Preprocessing** | CenterCrop 224 → Resize 128 → HSV (256-d) | CenterCrop 224, Train Stats | RandomResizedCrop 224 + HFlip, Train Stats | RandomResizedCrop 224 + HFlip, ImageNet Stats |
| **Parameters** | 300 trees (`max_features=16`) | 2,734,274 (2.73M) | 11,177,538 (11.18M) | 11.18M / 21.29M / 23.51M |
| **Pre-trained Weights** | None | None | None | ImageNet-1K (`V1` / `V1` / `V2`) |
| **Optimizer / Learner** | CART (`gini`, `bootstrap=True`) | Adam (`β₁=0.9, β₂=0.999`) | Adam (`β₁=0.9, β₂=0.999`) | Adam (`β₁=0.9, β₂=0.999`) |
| **Learning Rate** | — | `1e-3` | `1e-3` | `1e-4` |
| **Weight Decay (L2)** | — | `1e-4` | `1e-4` | `1e-4` |
| **LR Scheduler** | — | `CosineAnnealingLR (T_max=30)` | `CosineAnnealingLR (T_max=30)` | `CosineAnnealingLR (T_max=10)` |
| **Epochs** | — | 30 | 30 | 10 |
| **Batch Size (Train / Eval)** | Full matrix (4,260) | 32 / 64 | 32 / 64 | 32 / 64 |
| **Loss / Model Selection** | Gini impurity | CrossEntropy / Best `val_acc` | CrossEntropy / Best `val_acc` | CrossEntropy / Best `val_acc` |

---

## 4. Experimental Results

### Overall Model Comparison (Test Set — 1,184 Images)

All models are evaluated on three complementary metrics: **Accuracy (↑)** for overall correctness, **Macro F1-Score (↑)** for class-balanced precision/recall across Chihuahua (54%) and Muffin (46%), and **Log Cross-Entropy Loss (↓)** to measure probability calibration and penalize overconfident mistakes.

| Model | Paradigm | Params | Best Val Acc (Epoch) | Test Accuracy (↑) | Macro F1-Score (↑) | Log Loss (↓) | Test Errors (`/1,184`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (HSV)** | Classical ML | 300 trees | 90.49% | 87.67% | 87.57% | 0.3452 | 146 |
| **ResNet-18 (Scratch)** | Deep CNN (Scratch) | 11.18M | 95.77% (ep 26) | 94.09% | 94.02% | 0.1374 | 70 |
| **AlexNet (Scratch)** | Plain CNN (Scratch) | 2.73M | 95.98% (ep 23) | 94.59% | 94.53% | 0.1717 | 64 |
| **ResNet-34 (Fine-tune)** | Transfer Learning | 21.29M | 99.79% (ep 6) | 99.66% | 99.66% | 0.0094 | 4 |
| **ResNet-18 (Fine-tune)** | Transfer Learning | **11.18M** | 100.00% (ep 6) | 99.75% | 99.74% | **0.0043** | 3 |
| **ResNet-50 (Fine-tune)** | Transfer Learning | 23.51M | 100.00% (ep 1) | **99.92%** | **99.91%** | 0.0129 | **1** |

<p align="center">
  <img src="slide_assets/model_metrics_combined.png" alt="Model Accuracy, Macro F1-Score, and Log Cross-Entropy Loss Comparison" width="100%"/>
</p>

### Random Forest Feature Set Ablation (`compare_feature_sets.py`)

| Feature Set | Dimensions | Extract Time | Fit Time | Val Acc | Test Acc (95% CI) | Test ROC-AUC | Test Errors | McNemar *p* vs. HSV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HSV** (selected) | 256 | 0.07 ms/img | 0.9 s | **90.49%** | **87.67%** (85.73–89.53%) | 0.9474 | **146** | — |
| **HOG** | 1,764 | 0.95 ms/img | 6.5 s | 78.22% | 77.28% (74.83–79.65%) | 0.8610 | 269 | `5.4 × 10⁻¹²` |
| **HSV + HOG** | 2,020 | 1.02 ms/img | 6.0 s | 89.22% | 87.58% (85.64–89.36%) | **0.9502** | 147 | `1.0000` |

> **Finding:** Warm color bins (red–orange–yellow hues) account for 71.8% of total Gini importance in Random Forest. Pure gradient edges (HOG) trail HSV by 10.4 percentage points (`p = 5.4e-12`), and concatenating 1,764 HOG features brings no accuracy gain over HSV alone (`p = 1.0`). Even the best handcrafted Random Forest trails our simplified AlexNet by 6.9 percentage points (`p = 7.8e-12`, AlexNet ROC-AUC = `0.9884`).

### Training & Convergence Curves

Fine-tuned ResNet models start above **98% validation accuracy from Epoch 1** and converge smoothly within 6 epochs, whereas models trained from scratch exhibit higher validation variance and plateau around ~94–95% test accuracy after 30 epochs.

<p align="center">
  <img src="slide_assets/all_models_training_curves.png" alt="Validation Accuracy and Loss Convergence Across All CNN Models" width="100%"/>
</p>

<details>
<summary><b>Click to expand detailed Train vs. Validation curves across all 6 models</b></summary>

<p align="center">
  <img src="slide_assets/training_curves_grid.png" alt="Train vs Validation Accuracy Curves for All 6 Models" width="100%"/>
</p>

<p align="center">
  <img src="slide_assets/train_val_loss_all_models.png" alt="Train vs Validation Loss for All 4 ResNet Models" width="100%"/>
</p>

</details>

---

## 5. Visual Explainability & Interactive Grad-CAM Demo

To verify *what* each model actually looks at rather than treating CNNs as black boxes, we implemented **Grad-CAM** on the final convolutional block (`layer4`, `7×7` feature map) in [`demo_gradcam.py`](demo_gradcam.py).

<p align="center">
  <img src="slide_assets/gradcam_comparison.png" alt="Grad-CAM Comparison Across Four ResNet Models" width="100%"/>
</p>

- **Case 1 — Chihuahua Puppy (top row):** `ResNet-18 (Scratch)` attends to the textured brown plush toy beneath the dog and misclassifies it as **Muffin (86.2%)**. All three fine-tuned ResNets focus squarely on the Chihuahua's face, eyes, and nose (**100.0% correct**).
- **Case 2 — Blueberry Muffin (bottom row):** `ResNet-18 (Fine-tune)` and `ResNet-34 (Fine-tune)` attend to the muffin crust and paper cup (**100.0% / 99.9% correct**), while `ResNet-50 (Fine-tune)` fixates narrowly on a dark blueberry cluster resembling eyes/nose — producing its **only error across all 1,184 test images** (`chihuahua 61.5%`).

### Interactive Gradio Web App

Run [`demo_gradcam.py`](demo_gradcam.py) to launch a local web interface that runs all four ResNet models in parallel on any uploaded image or 5 curated hard test examples, featuring:
- Side-by-side class probability bars for all 4 ResNet models
- Real-time `224×224` Grad-CAM heatmap overlays with adjustable opacity (`Alpha` slider)
- Target class selector (`Auto`, `chihuahua`, or `muffin`)
- Per-model inference latency readout (`ms`) on GPU/CPU

```bash
python demo_gradcam.py
```

---

## 6. Repository Structure

```text
.
├── Data/
│   ├── Raw/                              # Original Kaggle images (train/ & test/)
│   └── Processed/                        # RGB resized (short edge = 256px) + stats.json
├── alexnet/
│   ├── alexnet_scratch.py                # Simplified AlexNet (BN + GAP, 2.73M params)
│   ├── data_process.py                   # Shared deterministic split loader (seed=10)
│   ├── train.py                          # AlexNet from-scratch training script
│   ├── export_onnx.py                    # ONNX export & numerical parity verification
│   ├── alexnet_simple_kaggle.ipynb       # Kaggle Tesla T4 training notebook
│   ├── Bao_cao_AlexNet.docx              # Detailed AlexNet technical report (Vietnamese)
│   └── outputs/                          # .pth, .onnx, history CSV, predictions, plots, logs
├── random forest/
│   ├── random_forest.py                  # 256-dim HSV histogram extractor + 300-tree RF
│   ├── data_process.py                   # Shared deterministic split loader (seed=10)
│   ├── train.py                          # Random Forest training & evaluation script
│   ├── compare_feature_sets.py           # HSV vs. HOG vs. HSV+HOG ablation & McNemar test
│   ├── Bao_cao_Random_Forest.docx        # Detailed Random Forest technical report (Vietnamese)
│   └── outputs/                          # random_forest.joblib, feature_sets.csv, predictions, log
├── models_weight/
│   ├── resnet18_scratch_best.pth / .onnx # Custom ResNet-18 trained from scratch
│   ├── resnet18_finetune_best.pth / .onnx# Fine-tuned ResNet-18 (ImageNet1K_V1)
│   ├── resnet34_finetune_best.pth / .onnx# Fine-tuned ResNet-34 (ImageNet1K_V1)
│   ├── resnet50_finetune_best.pth / .onnx# Fine-tuned ResNet-50 (ImageNet1K_V2)
│   └── train.log                         # Complete ResNet training & test logs
├── demo_img/                             # Extra out-of-dataset images for live demo testing
├── slide_assets/                         # Publication-grade charts, pipelines, Grad-CAM visuals
├── explore.py                            # Exploratory data analysis (counts, RGB modes, samples)
├── data_process.py                       # Image preprocessing (Resize 256) & stats.json generation
├── resnet18_scratch.py                   # ResNet-18 implemented from scratch in PyTorch
├── resnet_built_in.py                    # Pre-trained ResNet-18 / 34 / 50 loader
├── train.py                              # Unified ResNet training, evaluation & ONNX export CLI
├── demo_gradcam.py                       # Interactive Gradio app comparing 4 ResNets + Grad-CAM
└── Final_updated_v3.pptx                 # Project presentation slides (VNUHCM-UIT CS114.R11)
```

### Pre-trained Weights & Exported Artifacts

All trained checkpoints and deployment-ready **ONNX** models (supporting dynamic batch sizes up to 1,024) are included in the repository:

| Model | PyTorch / Joblib Checkpoint | ONNX Model |
| :--- | :--- | :--- |
| Random Forest (HSV) | `random forest/outputs/random_forest.joblib` (3.7 MB) | — |
| AlexNet (Scratch) | `alexnet/outputs/alexnet_scratch_best.pth` (10.5 MB) | `alexnet/outputs/alexnet_scratch.onnx` (10.5 MB) |
| ResNet-18 (Scratch) | `models_weight/resnet18_scratch_best.pth` (42.7 MB) | `models_weight/resnet18_scratch.onnx` (+ `.onnx.data`) |
| ResNet-18 (Fine-tune) | `models_weight/resnet18_finetune_best.pth` (42.7 MB) | `models_weight/resnet18_finetune.onnx` (+ `.onnx.data`) |
| ResNet-34 (Fine-tune) | `models_weight/resnet34_finetune_best.pth` (81.3 MB) | `models_weight/resnet34_finetune.onnx` (+ `.onnx.data`) |
| ResNet-50 (Fine-tune) | `models_weight/resnet50_finetune_best.pth` (90.0 MB) | `models_weight/resnet50_finetune.onnx` (+ `.onnx.data`) |

---

## 7. Getting Started

### Prerequisites

- Python **3.10+** (tested on Python 3.12 & 3.13)
- PyTorch with CUDA support recommended for training (CPU works for inference, Random Forest, and the Grad-CAM demo)

### Installation

```bash
git clone https://github.com/FastThanh78/Chihuahuas-and-Muffins-problem-using-Resnet.git
cd Chihuahuas-and-Muffins-problem-using-Resnet

pip install torch torchvision pillow numpy matplotlib gradio scikit-learn opencv-python joblib pandas scipy onnxruntime onnxscript
```

> **Path Configuration Note:** `data_process.py` currently sets `RAW_FOLDER` and `PROCESSED_FOLDER` to local Windows paths (`D:/Code/CS114 - ML/Project/Data/...`). Before running `data_process.py`, `train.py`, or `demo_gradcam.py` on a different machine, update those two constants to match your local clone path (for example, `"Data/Raw"` and `"Data/Processed"`). The `alexnet/` and `random forest/` subprojects automatically discover `Data/Processed/stats.json` relative to the repository root.

### Usage

#### 1. Exploratory Data Analysis & Preprocessing
*(Pre-processed data and `stats.json` are already included in `Data/Processed/`, so you can skip directly to training or demo.)*

```bash
python explore.py
python data_process.py
```

#### 2. Train & Export ResNet Models (`train.py`)

```bash
# Fine-tune all three pre-trained ResNets (ResNet-18, ResNet-34, ResNet-50)
python train.py

# Train ResNet-18 from scratch and fine-tune all three variants
python train.py scratch resnet18 resnet34 resnet50

# Train a single specific model
python train.py scratch
python train.py resnet18
```

Best `.pth` weights and dynamic-batch `.onnx` graphs are automatically saved to `models_weight/`.

#### 3. Train AlexNet from Scratch & Export ONNX

```bash
cd alexnet
python train.py
python export_onnx.py
```

#### 4. Train Random Forest & Run Feature Ablation (HSV vs. HOG)

```bash
cd "random forest"
python train.py
python compare_feature_sets.py
```

#### 5. Launch the Interactive Grad-CAM Demo

```bash
python demo_gradcam.py
```

The Gradio interface will open automatically in your default browser.

---

## 8. Key Takeaways & Future Work

### Key Takeaways

1. **Surface features are easily fooled:** When distinct classes share similar colors and spotted textures, handcrafted color/edge histograms (Random Forest HSV: `87.67%`, HOG: `77.28%`) hit a hard performance ceiling. Global spatial representation learning via CNNs is essential.
2. **Transfer learning dominates on medium-sized datasets:** Initializing from ImageNet-1K boosts test accuracy by **+5.3 to +5.8 percentage points** over from-scratch CNNs while cutting training length by **3×** (10 epochs vs. 30 epochs).
3. **Bigger is not always better:** Once accuracy saturates above 99.6%, **Log Cross-Entropy Loss** reveals crucial differences in probability calibration. **ResNet-18 (Fine-tune)** delivers **3× lower Log Loss (`0.0043`)** than **ResNet-50 (`0.0129`)** with less than half the parameters, avoiding overconfident failure modes on ambiguous inputs.
4. **Evaluate beyond Accuracy:** Combining Accuracy, Macro F1-Score, Log Loss, statistical tests (McNemar), and visual explainability (Grad-CAM) gives a much more trustworthy picture of model generalization than Accuracy alone.

### Future Work

- **Modern Vision Architectures:** Benchmark lightweight and foundation architectures such as **Vision Transformer (ViT)** and **ConvNeXt** against ResNet-18 in terms of accuracy, calibration, and inference latency.
- **High-Stakes Fine-Grained Domains:** Extend this training, calibration, and Grad-CAM verification pipeline to real-world visually ambiguous domains such as medical image diagnostics, industrial defect inspection, and autonomous driving perception.

---

## 9. Contributors & Course Info

- **Course:** Machine Learning (`CS114.R11`)
- **Institution:** University of Information Technology, Vietnam National University Ho Chi Minh City (**VNUHCM-UIT**)
- **Team:** Group 32

| Student Name | Student ID |
| :--- | :---: |
| **Hoàng Đức Bảo** | `24520153` |
| **Nguyễn Công Thành** | `24521624` |

---

## 10. References

1. S. Cortinhas, *"Muffin vs Chihuahua — Image Classification,"* Kaggle Dataset, 2022.
2. J. Deng et al., *"ImageNet: A large-scale hierarchical image database,"* in Proc. IEEE CVPR, 2009, pp. 248–255.
3. L. Breiman, *"Random forests,"* Machine Learning, vol. 45, no. 1, pp. 5–32, 2001.
4. A. Krizhevsky, I. Sutskever, and G. E. Hinton, *"ImageNet classification with deep convolutional neural networks,"* in NeurIPS, vol. 25, 2012.
5. K. He, X. Zhang, S. Ren, and J. Sun, *"Deep residual learning for image recognition,"* in Proc. IEEE CVPR, 2016, pp. 770–778.
6. N. Dalal and B. Triggs, *"Histograms of oriented gradients for human detection,"* in Proc. IEEE CVPR, 2005, pp. 886–893.
7. S. Ioffe and C. Szegedy, *"Batch normalization: Accelerating deep network training by reducing internal covariate shift,"* in ICML, 2015.
8. M. Lin, Q. Chen, and S. Yan, *"Network in network,"* in Proc. ICLR, 2014.
9. D. P. Kingma and J. Ba, *"Adam: A method for stochastic optimization,"* in Proc. ICLR, 2015.
10. I. Loshchilov and F. Hutter, *"SGDR: Stochastic gradient descent with warm restarts,"* in Proc. ICLR, 2017.
11. R. R. Selvaraju et al., *"Grad-CAM: Visual explanations from deep networks via gradient-based localization,"* in Proc. IEEE ICCV, 2017, pp. 618–626.
12. Q. McNemar, *"Note on the sampling error of the difference between correlated proportions or percentages,"* Psychometrika, vol. 12, no. 2, pp. 153–157, 1947.
13. Y. Fan et al., *"Muffin or Chihuahua? Challenging multimodal large language models with multipanel VQA,"* arXiv:2401.15847, 2024.
