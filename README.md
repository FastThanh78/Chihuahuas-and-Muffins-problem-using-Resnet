# Chihuahua vs. Muffin Classification

This project addresses the classic Chihuahua vs. Muffin binary image classification problem using Convolutional Neural Networks (ResNet-18/34/50 and AlexNet) alongside a Random Forest baseline. It includes scripts for training from scratch, transfer learning with ImageNet-pretrained ResNet backbones, ONNX export, and an interactive Grad-CAM demo for visualizing model predictions.

## Usage

### Setup

```bash
pip install torch torchvision pillow numpy matplotlib gradio scikit-learn opencv-python joblib onnxruntime onnxscript
```

> **Note:** `data_process.py` uses local paths for `RAW_FOLDER` and `PROCESSED_FOLDER`. If you run this repository on another machine, update those paths in `data_process.py` (for example, `"Data/Raw"` and `"Data/Processed"`) before running `train.py` or `demo_gradcam.py`.

### Training

#### ResNet (`train.py`)

```bash
# Fine-tune all three pre-trained models (ResNet-18, ResNet-34, ResNet-50)
python train.py

# Train ResNet-18 from scratch (30 epochs, lr=1e-3)
python train.py scratch

# Fine-tune a specific model: resnet18, resnet34, or resnet50 (10 epochs, lr=1e-4)
python train.py resnet50

# Combine from-scratch training and fine-tuning in one command
python train.py scratch resnet18 resnet34 resnet50
```

Best PyTorch checkpoints (`*_best.pth`) and exported ONNX graphs (`*.onnx`) are saved to `models_weight/`.

#### AlexNet (`alexnet/train.py`)

```bash
cd alexnet
python train.py
```

Trains a simplified AlexNet from scratch (30 epochs) and saves the best weights, training history CSV, and ONNX export.

#### Random Forest (`random forest/train.py`)

```bash
cd "random forest"
python train.py
```

Extracts 256-dimensional HSV color histograms, fits a 300-tree Random Forest classifier, and writes the model and test predictions to `random forest/outputs/`.

### Interactive Grad-CAM Demo (`demo_gradcam.py`)

```bash
python demo_gradcam.py
```

This loads all four trained ResNet checkpoints (`ResNet-18 Scratch`, `ResNet-18 Fine-tune`, `ResNet-34 Fine-tune`, and `ResNet-50 Fine-tune`) from `models_weight/` and launches a Gradio web interface in your browser:

- **Input:** Upload any Chihuahua/Muffin image or click one of the 5 curated test examples.
- **Controls:** Adjust heatmap opacity with the **Alpha** slider and choose the Grad-CAM target class (`Auto`, `chihuahua`, or `muffin`).
- **Outputs:** Side-by-side class probabilities, `layer4` Grad-CAM heatmaps overlaid on the `224×224` model input, and per-model inference latency (`ms`).

## References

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
12. A. Paszke et al., *"PyTorch: An imperative style, high-performance deep learning library,"* in NeurIPS, vol. 32, 2019.
13. F. Pedregosa et al., *"Scikit-learn: Machine learning in Python,"* JMLR, vol. 12, pp. 2825–2830, 2011.
14. A. Abid et al., *"Gradio: Hassle-free sharing and testing of ML models in the wild,"* arXiv:1906.02569, 2019.
