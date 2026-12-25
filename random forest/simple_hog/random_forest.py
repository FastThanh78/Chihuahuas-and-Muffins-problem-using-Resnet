"""Random Forest trên đặc trưng thủ công cho ảnh RGB 128×128, 2 lớp: CHỈ DÙNG HOG (hình dạng, bỏ màu).

Mỗi ảnh → ảnh xám → HOG kiểu Dalal & Triggs: cell 16×16 pixel, 9 hướng 0–180°, block 2×2 cell, chuẩn hóa L2-Hys
→ 7 × 7 block × 36 = 1.764 số. Viết tay bằng numpy/OpenCV vì opencv-python 5.0 không có cv2.HOGDescriptor.
Rừng: 300 cây, còn lại giữ mặc định của scikit-learn (mỗi lần chia xét √1764 = 42 đặc trưng, cây mọc hết cỡ).
"""
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier

FEATURE_SIZE = 128
HOG_CELL, HOG_BINS = 16, 9
N_CELLS = FEATURE_SIZE // HOG_CELL                                                     # 8 × 8 cell
CELL_ID = (np.arange(FEATURE_SIZE) // HOG_CELL)[:, None] * N_CELLS + np.arange(FEATURE_SIZE) // HOG_CELL  # pixel → số thứ tự cell


def hog(gray):
    """Ảnh xám 128×128 → vector HOG 1.764 số."""
    gray = gray.astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)                                     # kernel [-1, 0, 1]
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bins = ((angle % 180) // (180 / HOG_BINS)).astype(np.int64)                         # hướng không dấu
    cells = np.bincount((CELL_ID * HOG_BINS + bins).ravel(), magnitude.ravel(), N_CELLS * N_CELLS * HOG_BINS)
    cells = cells.reshape(N_CELLS, N_CELLS, HOG_BINS)                                   # histogram hướng của từng cell
    blocks = np.concatenate([cells[:-1, :-1], cells[:-1, 1:], cells[1:, :-1], cells[1:, 1:]], axis=-1)
    blocks = blocks / np.sqrt((blocks ** 2).sum(-1, keepdims=True) + 1e-10)
    blocks = np.minimum(blocks, 0.2)                                                    # L2-Hys: 1 cạnh rất mạnh không lấn át cả block
    return (blocks / np.sqrt((blocks ** 2).sum(-1, keepdims=True) + 1e-10)).ravel()


def extract_features(image):
    """Ảnh RGB 128×128 (PIL hoặc numpy) → vector float32 1.764 số; là transform cuối cùng."""
    return hog(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)).astype(np.float32)


def build_model():
    return RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)


if __name__ == "__main__":
    # đặc trưng phải phản ứng đúng lý thuyết trên ảnh tổng hợp
    edge = np.zeros((FEATURE_SIZE, FEATURE_SIZE), np.uint8)
    edge[:, FEATURE_SIZE // 2:] = 255
    assert hog(edge).reshape(-1, 4, HOG_BINS).sum((0, 1)).argmax() == 0                 # biên dọc → gradient ngang → bin 0–20°
    assert hog(edge.T).reshape(-1, 4, HOG_BINS).sum((0, 1)).argmax() == HOG_BINS // 2   # biên ngang → bin 80–100°
    features = extract_features(np.random.default_rng(0).integers(0, 256, (FEATURE_SIZE, FEATURE_SIZE, 3), np.uint8))
    assert features.shape == (1764,) and features.dtype == np.float32, features.shape
    print("đặc trưng ok", features.shape)
