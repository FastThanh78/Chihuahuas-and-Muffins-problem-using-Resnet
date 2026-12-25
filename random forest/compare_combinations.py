"""Random Forest trên MỌI tổ hợp của HSV, HOG, LBP (7 tổ hợp), cùng khung với simple_hsv, simple_hog, simple_lbp:
rừng 300 cây mặc định (seed 42), cùng train/val/test. Mỗi đặc trưng trích 1 lần rồi ghép cột theo thứ tự HSV, HOG, LBP.

Kiểm tra chéo: 3 trường hợp đứng riêng phải ra đúng file dự đoán mà train.py của từng thư mục đã lưu.
Thời gian: lượt nhanh nhất trong 3 lượt; trích của tổ hợp = đọc và cắt ảnh + tính từng đặc trưng trong tổ hợp.
Chạy (~8 phút): py -3.12 compare_combinations.py
Ghi ra outputs/: combinations.xlsx (mỗi dòng 1 tổ hợp), combinations_test_predictions.csv (xác suất chihuahua của từng ảnh test)
"""
import os
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torchvision import datasets, transforms

from simple_hog.random_forest import extract_features as extract_hog
from simple_hsv.data_process import IMAGE_SIZE, PROCESSED_FOLDER, split_train_val
from simple_hsv.random_forest import FEATURE_SIZE, build_model, extract_features as extract_hsv
from simple_lbp.random_forest import extract_features as extract_lbp

HERE = Path(__file__).resolve().parent
EXTRACT = {"HSV": extract_hsv, "HOG": extract_hog, "LBP": extract_lbp}


def timed(function):
    """Chạy 3 lượt → (kết quả, số giây của lượt nhanh nhất)."""
    seconds = []
    for _ in range(3):
        start = time.perf_counter()
        result = function()
        seconds.append(time.perf_counter() - start)
    return result, min(seconds)


crop = transforms.Compose([transforms.CenterCrop(IMAGE_SIZE), transforms.Resize(FEATURE_SIZE)])   # giống train.py, trừ bước cuối
train_full = datasets.ImageFolder(PROCESSED_FOLDER + "/train")
test_set = datasets.ImageFolder(PROCESSED_FOLDER + "/test")
samples = train_full.samples + test_set.samples
y = np.array([label for _, label in samples])                                           # 0 = chihuahua, 1 = muffin
train, val = split_train_val(len(train_full))
test = np.arange(len(train_full), len(samples))
y_test = y[test]

images, read_s = timed(lambda: [np.asarray(crop(train_full.loader(path))) for path, _ in samples])
X, extract_s = {}, {}
for group, extract in EXTRACT.items():
    X[group], extract_s[group] = timed(lambda: np.stack([extract(image) for image in images]))
print(f"đọc và cắt {len(samples)} ảnh: {read_s:.1f} s |", " | ".join(f"tính {g}: {s:.1f} s" for g, s in extract_s.items()), flush=True)

rows, correct = [], {}
predictions = pd.DataFrame({"key": [os.path.relpath(path, PROCESSED_FOLDER).replace("\\", "/") for path, _ in test_set.samples],
                            "label": (y_test == 0).astype(int)})                        # 1 = chihuahua, như file của train.py
for groups in [groups for size in (1, 2, 3) for groups in combinations(EXTRACT, size)]:
    name = " + ".join(groups)
    x = np.hstack([X[group] for group in groups])
    model, fit_s = timed(lambda: build_model().fit(x[train], y[train]))
    probabilities = model.predict_proba(x[test])
    predictions[name] = probabilities[:, 0]
    if len(groups) == 1:                                                                # phải khớp mô hình đã lưu của train.py
        saved = pd.read_csv(HERE / f"simple_{name.lower()}" / "outputs" / "random_forest_test_predictions.csv")
        assert list(saved.key) == list(predictions.key) and np.allclose(saved.prob_chihuahua, predictions[name]), name

    predicted = probabilities.argmax(axis=1)
    correct[name] = predicted == y_test
    matrix = confusion_matrix(y_test, predicted)
    p_true = probabilities[np.arange(len(test)), y_test]
    only_hsv, only_this = int((correct["HSV"] & ~correct[name]).sum()), int((~correct["HSV"] & correct[name]).sum())
    edges = np.cumsum([X[group].shape[1] for group in groups])[:-1]                     # ranh giới cột giữa các đặc trưng
    rows.append({
        "Tổ hợp": name,
        "Accuracy": correct[name].mean().round(4),
        "Macro F1-Score": round(f1_score(y_test, predicted, average="macro"), 4),
        "Log Cross-Entropy Loss": -np.log(np.clip(p_true, 1e-15, 1)).mean().round(4),
        "AUC": round(roc_auc_score(y_test, probabilities[:, 1]), 4),
        "Số ảnh test đoán sai": int((~correct[name]).sum()),
        "Chihuahua đoán nhầm muffin": matrix[0, 1],
        "Muffin đoán nhầm chihuahua": matrix[1, 0],
        "Val Accuracy": round(model.score(x[val], y[val]), 4),
        "Số chiều đặc trưng": x.shape[1],
        "max_features (√)": model.estimators_[0].max_features_,
        "Thời gian trích đặc trưng (s)": round(read_s + sum(extract_s[group] for group in groups), 1),
        "Thời gian huấn luyện (s)": round(fit_s, 1),
        "Chỉ HSV đúng": only_hsv,
        "Chỉ tổ hợp đúng": only_this,
        "McNemar p so với HSV": binomtest(only_hsv, only_hsv + only_this).pvalue if only_hsv + only_this else 1.0,
        **{f"Độ quan trọng MDI của {group}": part.sum().round(4)
           for group, part in zip(groups, np.split(model.feature_importances_, edges))},
    })
    print(name, {key: value for key, value in rows[-1].items() if key != "Tổ hợp"}, flush=True)

(HERE / "outputs").mkdir(exist_ok=True)
predictions.to_csv(HERE / "outputs" / "combinations_test_predictions.csv", index=False)
with pd.ExcelWriter(HERE / "outputs" / "combinations.xlsx", engine="openpyxl") as writer:   # xlsx: Excel tiếng Việt đọc sai dấu chấm thập phân của csv
    pd.DataFrame(rows).to_excel(writer, sheet_name="RF 7 tổ hợp", index=False)
    for column in writer.sheets["RF 7 tổ hợp"].columns:
        column[0].alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
        writer.sheets["RF 7 tổ hợp"].column_dimensions[column[0].column_letter].width = 17
