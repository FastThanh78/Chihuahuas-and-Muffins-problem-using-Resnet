"""Dữ liệu cho Random Forest: dùng thẳng thư mục Processed của repo ResNet-18 (ảnh RGB, cạnh ngắn 256).

Cách chia val giống hệt repo đó (và alexnet_simple), nên RF, AlexNet và ResNet-18 có cùng train/val/test.
RF không dùng mean/std trong stats.json (cây chỉ so sánh ngưỡng); stats.json chỉ để tìm thư mục Processed.
"""
from pathlib import Path

import torch

SEED = 10
VAL_RATIO = 0.1
IMAGE_SIZE = 224


def find_processed_folder():
    """Đi từ thư mục này ngược lên các thư mục cha, dừng ở nơi đầu tiên có stats.json. Chỉ đọc, không ghi gì."""
    for folder in Path(__file__).resolve().parents:
        # trong project: nằm đâu đó bên trong thư mục "processed data"
        for stats_file in (folder / "processed data").rglob("stats.json"):
            return str(stats_file.parent)

        # trong repo ResNet-18: Data/Processed
        stats_file = folder / "Data" / "Processed" / "stats.json"
        if stats_file.exists():
            return str(stats_file.parent)

    raise FileNotFoundError("Không tìm thấy processed data/.../Processed/stats.json hoặc Data/Processed/stats.json")


PROCESSED_FOLDER = find_processed_folder()


def split_train_val(number_of_images):
    """Xáo trộn số thứ tự ảnh (seed cố định), lấy 10% đầu làm val, phần còn lại làm train."""
    generator = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(number_of_images, generator=generator).tolist()
    number_val = int(VAL_RATIO * number_of_images)
    train_indices = indices[number_val:]
    val_indices = indices[:number_val]
    return train_indices, val_indices
