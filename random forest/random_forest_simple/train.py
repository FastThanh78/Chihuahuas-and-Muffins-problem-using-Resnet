"""Huấn luyện Random Forest, theo khung train.py của AlexNet, KHÔNG dò siêu tham số.
Ảnh được cắt về 224×224 (giống AlexNet và ResNet), thu về 128×128, trích đặc trưng rồi cho rừng học.

Augmentation giống hệt AlexNet và ResNet: cắt ngẫu nhiên 70–100% diện tích + lật ngang, chỉ trên ảnh train.
Mạng nơ-ron thấy một bản biến đổi mới ở mỗi epoch; rừng chỉ học một lần, nên mỗi ảnh train được thêm sẵn AUGMENT_COPIES bản.

Chạy: py -3.12 train.py            → lần lượt cả 7 trường hợp trên slide (khoảng 10 phút)
      py -3.12 train.py HSV        → chỉ một trường hợp
      py -3.12 train.py HSV LBP    → ghép HSV + LBP
Ghi ra outputs/: random_forest_<đặc trưng>_aug.joblib (mô hình đã học; không có _aug nếu AUGMENT_COPIES = 0)
"""
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import ConcatDataset, Subset
from torchvision import datasets, transforms

from data_process import IMAGE_SIZE, PROCESSED_FOLDER, split_train_val
from random_forest import FEATURE_SIZE, FEATURES, LENGTHS, build_model, extract_features

CASES = [
    ["HSV"],
    ["HOG"],
    ["HSV", "HOG"],
    ["LBP"],
    ["HSV", "LBP"],
    ["HOG", "LBP"],
    ["HSV", "HOG", "LBP"],
]
AUGMENT_COPIES = 4   # chọn trên val: từ 4 bản trở lên gần như không cải thiện thêm; 0 = không augmentation
OUTPUT_FOLDER = Path(__file__).resolve().parent / "outputs"


# ---------- Dữ liệu ----------
def to_arrays(dataset):
    """Trích đặc trưng từng ảnh → ma trận X (mỗi hàng một ảnh) và vector nhãn y."""
    features = []
    labels = []
    for index in range(len(dataset)):
        vector, label = dataset[index]                               # ảnh được đọc, biến đổi và trích đặc trưng tại đây
        features.append(vector)
        labels.append(label)
    return np.stack(features), np.array(labels)


def load_data(names):
    def to_vector(image):
        return extract_features(image, names)

    # không cần Normalize vì cây chỉ so sánh với ngưỡng
    test_transform = transforms.Compose([
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.Resize(FEATURE_SIZE),
        to_vector,
    ])
    augment_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.Resize(FEATURE_SIZE),
        to_vector,
    ])

    train_full = datasets.ImageFolder(PROCESSED_FOLDER + "/train", transform=test_transform)
    train_augmented = datasets.ImageFolder(PROCESSED_FOLDER + "/train", transform=augment_transform)
    test_dataset = datasets.ImageFolder(PROCESSED_FOLDER + "/test", transform=test_transform)

    train_indices, val_indices = split_train_val(len(train_full))
    val_dataset = Subset(train_full, val_indices)

    # ảnh train gốc + các bản biến đổi ngẫu nhiên (mỗi lần đọc lại một ảnh là một bản khác)
    train_parts = [Subset(train_full, train_indices)]
    for _ in range(AUGMENT_COPIES):
        train_parts.append(Subset(train_augmented, train_indices))
    train_dataset = ConcatDataset(train_parts)

    train = to_arrays(train_dataset)
    val = to_arrays(val_dataset)
    test = to_arrays(test_dataset)
    return train, val, test


def select_columns(x, all_names, chosen_names):
    """x chứa các đặc trưng all_names đặt cạnh nhau; chỉ giữ lại các cột của chosen_names."""
    parts = []
    start = 0
    for name in all_names:
        end = start + LENGTHS[name]
        if name in chosen_names:
            parts.append(x[:, start:end])
        start = end
    return np.concatenate(parts, axis=1)


# ---------- Huấn luyện và đánh giá ----------
def log_loss(y, probabilities):
    """Cross-entropy: trung bình của −log(xác suất gán cho lớp đúng)."""
    rows = np.arange(len(y))
    true_class_probabilities = probabilities[rows, y]                # mỗi ảnh lấy xác suất ở cột nhãn thật
    # chặn dưới 1e-15: có ảnh cả 300 cây đều sai, log(0) = −∞
    true_class_probabilities = np.clip(true_class_probabilities, 1e-15, 1)
    return -np.log(true_class_probabilities).mean()


def evaluate(model, split, x, y):
    probabilities = model.predict_proba(x)                           # trung bình ý kiến của 300 cây
    predictions = probabilities.argmax(axis=1)

    accuracy = accuracy_score(y, predictions)
    macro_f1 = f1_score(y, predictions, average="macro")
    loss = log_loss(y, probabilities)
    number_wrong = (predictions != y).sum()

    print(split, "acc", round(accuracy, 4), "|",
          "macro F1", round(macro_f1, 4), "|",
          "log loss", round(loss, 4), "|",
          "đoán sai", number_wrong, "/", len(y), "ảnh")
    print("confusion matrix (hàng = nhãn thật, cột = dự đoán; 0 = chihuahua, 1 = muffin):")
    print(confusion_matrix(y, predictions))


def model_name(names):
    """["HSV", "LBP"] → "random_forest_hsv_lbp_aug" (không có _aug nếu không augmentation)."""
    name = "random_forest_" + "_".join(names).lower()
    if AUGMENT_COPIES > 0:
        name = name + "_aug"
    return name


def fit(model, name, train, val, test):
    x_train, y_train = train
    x_val, y_val = val
    x_test, y_test = test
    print(name, "| train", x_train.shape, "| val", x_val.shape, "| test", x_test.shape)

    start = time.time()
    model.fit(x_train, y_train)                                      # 300 cây được dựng ở đây
    seconds = time.time() - start
    train_accuracy = model.score(x_train, y_train)
    print("huấn luyện", round(seconds, 1), "s | train acc", round(train_accuracy, 4))

    OUTPUT_FOLDER.mkdir(exist_ok=True)
    joblib.dump(model, OUTPUT_FOLDER / (name + ".joblib"), compress=3)

    evaluate(model, "val", x_val, y_val)
    evaluate(model, "test", x_test, y_test)


def train_random_forest(cases):
    # mỗi đặc trưng chỉ trích một lần, dùng chung cho mọi trường hợp cần đến nó
    needed_names = []
    for name in FEATURES:
        if any(name in names for names in cases):
            needed_names.append(name)

    torch.manual_seed(42)                                            # cố định các phép cắt và lật ngẫu nhiên
    start = time.time()
    train, val, test = load_data(needed_names)
    seconds = time.time() - start
    print("trích đặc trưng", " + ".join(needed_names), round(seconds, 1), "s",
          "| số bản augmentation mỗi ảnh train:", AUGMENT_COPIES)

    x_train, y_train = train
    x_val, y_val = val
    x_test, y_test = test
    for names in cases:
        print()
        fit(
            build_model(),
            model_name(names),
            train=(select_columns(x_train, needed_names, names), y_train),
            val=(select_columns(x_val, needed_names, names), y_val),
            test=(select_columns(x_test, needed_names, names), y_test),
        )


def read_cases(arguments):
    """Đọc tên đặc trưng gõ sau train.py; không gõ gì thì chạy cả 7 trường hợp."""
    if len(arguments) == 0:
        return CASES

    chosen = []
    for argument in arguments:
        name = argument.upper()
        if name not in FEATURES:
            sys.exit("Chỉ có 3 đặc trưng: HSV, HOG, LBP")
        chosen.append(name)

    # luôn ghép theo thứ tự HSV, HOG, LBP: đổi thứ tự cột thì rừng bốc đặc trưng khác đi, số sẽ lệch nhẹ
    ordered = []
    for name in FEATURES:
        if name in chosen:
            ordered.append(name)
    return [ordered]


if __name__ == "__main__":
    train_random_forest(read_cases(sys.argv[1:]))
