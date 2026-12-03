import json
import time
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision import transforms

from data_process import PROCESSED_FOLDER, STATS_FILE, IMAGE_SIZE
from resnet18_scratch import ResNet18
from resnet_built_in import build_resnet, IMAGENET_MEAN, IMAGENET_STD
from train import WEIGHT_FOLDER

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ["chihuahua", "muffin"]  # Thứ tự alphabet của ImageFolder

# Tiền xử lý giống lúc đánh giá: Resize cạnh ngắn về 256 rồi CenterCrop 224x224
PREPROCESS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
])

# 5 ảnh ví dụ tuyển chọn trên tập Test (rõ nét, không ảnh lỗi/nhiễu, khởi động tức thì)
CURATED_EXAMPLES = [
    (
        str(Path(PROCESSED_FOLDER) / "test/chihuahua/img_2_403.jpg"),
        "Chihuahua con (Scratch sai 86% | 3 Fine-tune đúng 100%)",
    ),
    (
        str(Path(PROCESSED_FOLDER) / "test/chihuahua/img_2_677.jpg"),
        "Chihuahua áo vàng (Scratch sai 85% | 3 Fine-tune đúng 100%)",
    ),
    (
        str(Path(PROCESSED_FOLDER) / "test/muffin/img_4_24.jpg"),
        "Blueberry Muffin (Scratch sai 96% | 3 Fine-tune đúng 100%)",
    ),
    (
        str(Path(PROCESSED_FOLDER) / "test/muffin/img_4_791.jpg"),
        "Chocolate Muffin (Scratch sai 94% | 3 Fine-tune đúng 100%)",
    ),
    (
        str(Path(PROCESSED_FOLDER) / "test/muffin/img_4_1050.jpg"),
        "Blueberry Muffin khó (Ca duy nhất ResNet-50 đoán sai)",
    ),
]


def load_models():
    with open(STATS_FILE, encoding="utf-8") as f:
        stats = json.load(f)

    specs = {
        "ResNet-18 (Scratch)": (ResNet18(num_classes=2), "resnet18_scratch", stats["mean"], stats["std"]),
        "ResNet-18 (Fine-tune)": (build_resnet("resnet18"), "resnet18_finetune", IMAGENET_MEAN, IMAGENET_STD),
        "ResNet-34 (Fine-tune)": (build_resnet("resnet34"), "resnet34_finetune", IMAGENET_MEAN, IMAGENET_STD),
        "ResNet-50 (Fine-tune)": (build_resnet("resnet50"), "resnet50_finetune", IMAGENET_MEAN, IMAGENET_STD),
    }

    loaded = {}
    for name, (model, weight_name, mean, std) in specs.items():
        state = torch.load(WEIGHT_FOLDER / f"{weight_name}_best.pth", map_location=DEVICE, weights_only=True)
        model.load_state_dict(state)
        loaded[name] = (model.to(DEVICE).eval(), transforms.Normalize(mean, std))
    return loaded


def compute_gradcam(model, normalize, image_tensor, target_mode="Auto (Lớp dự đoán)"):
    """
    Tính xác suất dự đoán và bản đồ nhiệt Grad-CAM tại layer4.
    image_tensor: (1, 3, 224, 224) trong [0, 1], chưa normalize.
    """
    captured = {}
    handle = model.layer4.register_forward_hook(
        lambda module, inputs, output: captured.update(activation=output)
    )
    t0 = time.perf_counter()
    try:
        logits = model(normalize(image_tensor))[0]
    finally:
        handle.remove()

    if target_mode == "chihuahua":
        class_idx = 0
    elif target_mode == "muffin":
        class_idx = 1
    else:
        class_idx = int(logits.argmax().item())

    activation = captured["activation"]  # (1, C, 7, 7)
    gradient, = torch.autograd.grad(logits[class_idx], activation)
    weights = gradient.mean(dim=(2, 3), keepdim=True)  # Global Average Pooling trên gradient
    cam = (weights * activation).sum(dim=1, keepdim=True).relu()
    cam = F.interpolate(cam, size=image_tensor.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam / (cam.max() + 1e-8)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    probs = logits.softmax(dim=0).detach().cpu().tolist()
    return probs, cam.detach().cpu().numpy(), elapsed_ms


def overlay_heatmap(image_tensor, cam, alpha=0.48):
    """Chồng heatmap jet lên ảnh 224x224 sau CenterCrop."""
    heatmap = matplotlib.colormaps["jet"](cam)[..., :3]
    picture = image_tensor.permute(1, 2, 0).numpy()
    blended = np.clip((1.0 - alpha) * picture + alpha * heatmap, 0.0, 1.0)
    return (blended * 255).astype("uint8")


def run_inference(models, image, alpha, target_mode):
    if image is None:
        return [None] * (3 * len(models))

    img_tensor = PREPROCESS(image.convert("RGB"))
    batch = img_tensor.unsqueeze(0).to(DEVICE)

    outputs = []
    for model, normalize in models.values():
        probs, cam, ms = compute_gradcam(model, normalize, batch, target_mode)
        pred_dict = {cls: float(p) for cls, p in zip(CLASSES, probs)}
        vis = overlay_heatmap(img_tensor, cam, alpha=float(alpha))
        latency_md = f"⏱️ `{ms:.1f} ms` ({DEVICE.upper()})"
        outputs.extend([pred_dict, vis, latency_md])
    return outputs


def build_demo(models):
    available_examples = [
        (p, lbl) for p, lbl in CURATED_EXAMPLES if Path(p).exists()
    ]

    with gr.Blocks(title="Chihuahua vs. Muffin — ResNet & Grad-CAM Demo") as demo:
        gr.Markdown(
            "# 🐶 Chihuahua vs. 🧁 Muffin — So sánh 4 ResNet & Grad-CAM\n"
            "Tải ảnh bất kỳ lên hoặc chọn nhanh các ví dụ bên dưới để xem **xác suất dự đoán** và "
            "**bản đồ nhiệt Grad-CAM (`layer4`)** của 4 mô hình song song.\n"
            "- **Vùng màu đỏ/vàng:** khu vực ảnh hưởng mạnh nhất đến quyết định của mô hình.\n"
            "- **Ảnh hiển thị Grad-CAM:** đúng khung hình `224×224` sau `Resize(256) → CenterCrop(224)` mà mô hình nhìn thấy."
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(type="pil", label="Ảnh đầu vào", height=300)
                alpha_slider = gr.Slider(
                    minimum=0.0, maximum=0.9, value=0.48, step=0.05,
                    label="Độ đậm Heatmap (Alpha)",
                )
                target_radio = gr.Radio(
                    choices=["Auto (Lớp dự đoán)", "chihuahua", "muffin"],
                    value="Auto (Lớp dự đoán)",
                    label="Giải thích Grad-CAM theo lớp",
                )
                run_btn = gr.Button("Phân loại & Vẽ Grad-CAM", variant="primary")

            with gr.Column(scale=3):
                outputs = []
                with gr.Row():
                    for name in models:
                        with gr.Column():
                            lbl = gr.Label(num_top_classes=2, label=name)
                            cam_img = gr.Image(label="Grad-CAM (224×224)", interactive=False)
                            lat = gr.Markdown("⏱️ `-- ms`")
                            outputs.extend([lbl, cam_img, lat])

        fn = lambda img, a, mode: run_inference(models, img, a, mode)
        inputs = [input_image, alpha_slider, target_radio]

        run_btn.click(fn=fn, inputs=inputs, outputs=outputs)
        input_image.change(fn=fn, inputs=inputs, outputs=outputs)
        alpha_slider.release(fn=fn, inputs=inputs, outputs=outputs)
        target_radio.change(fn=fn, inputs=inputs, outputs=outputs)

        if available_examples:
            gr.Examples(
                examples=[[p] for p, _ in available_examples],
                inputs=[input_image],
                example_labels=[lbl for _, lbl in available_examples],
                label="Ví dụ tiêu biểu trên tập Test (bấm để thử ngay)",
            )

    return demo


if __name__ == "__main__":
    print(f"Đang nạp 4 mô hình ResNet trên {DEVICE.upper()}...")
    loaded_models = load_models()
    print("Sẵn sàng! Đang khởi chạy Gradio...")
    app = build_demo(loaded_models)
    app.launch(inbrowser=True)
