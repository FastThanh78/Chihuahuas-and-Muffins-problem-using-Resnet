"""Random Forest trên đặc trưng thủ công cho ảnh RGB 128×128, 2 lớp: CHỈ DÙNG LBP (kết cấu bề mặt, bỏ màu).

Mỗi ảnh → ảnh xám → LBP bất biến xoay, đồng nhất (riu2, Ojala 2002): so 8 điểm trên vòng tròn bán kính 1 và 2 với pixel tâm,
mỗi pixel nhận 1 trong 10 mã (0–8 = số điểm sáng hơn tâm của một mẫu "đồng nhất" như chấm, cạnh, góc; 9 = mẫu lộn xộn).
Đếm tỷ lệ mỗi mã trong từng ô của lưới 4 × 4 (ô 32×32 pixel) → 2 bán kính × 16 ô × 10 mã = 320 số.
Viết tay bằng numpy vì máy không có scikit-image.
Rừng: 300 cây, còn lại giữ mặc định của scikit-learn (mỗi lần chia xét √320 ≈ 17 đặc trưng, cây mọc hết cỡ).
"""
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier

FEATURE_SIZE = 128
LBP_POINTS, LBP_RADII, LBP_GRID = 8, (1, 2), 4
LBP_CODES = LBP_POINTS + 2                                                              # 10 mã riu2
CELL = FEATURE_SIZE // LBP_GRID                                                         # ô 32×32 pixel
CELL_ID = (np.arange(FEATURE_SIZE) // CELL)[:, None] * LBP_GRID + np.arange(FEATURE_SIZE) // CELL  # pixel → số thứ tự ô


def lbp_codes(gray, radius):
    """Ảnh xám → mã LBP riu2 (0–9) của từng pixel. Điểm lân cận lẻ pixel được nội suy song tuyến tính; ngoài ảnh coi là 0."""
    gray = gray.astype(np.float64)
    height, width = gray.shape
    pad = radius + 1
    padded = np.pad(gray, pad)
    bits = []
    for p in range(LBP_POINTS):
        angle = 2 * np.pi * p / LBP_POINTS
        dy, dx = round(-radius * np.sin(angle), 5), round(radius * np.cos(angle), 5)
        y0, x0 = int(np.floor(dy)), int(np.floor(dx))
        fy, fx = dy - y0, dx - x0
        window = padded[pad + y0: pad + y0 + height + 1, pad + x0: pad + x0 + width + 1]  # 4 pixel bao quanh điểm lân cận
        neighbour = ((1 - fy) * (1 - fx) * window[:-1, :-1] + (1 - fy) * fx * window[:-1, 1:]
                     + fy * (1 - fx) * window[1:, :-1] + fy * fx * window[1:, 1:])
        bits.append(neighbour >= gray - 1e-6)                                           # sai số làm tròn không được lật bit ở vùng phẳng
    bits = np.stack(bits)
    transitions = (bits != np.roll(bits, 1, axis=0)).sum(0)                              # số lần đổi 0 ↔ 1 khi đi quanh vòng tròn
    return np.where(transitions <= 2, bits.sum(0), LBP_POINTS + 1)


def lbp(gray):
    """Ảnh xám 128×128 → 320 số: tỷ lệ mỗi mã LBP trong từng ô của lưới, cho 2 bán kính."""
    histograms = [np.bincount((CELL_ID * LBP_CODES + lbp_codes(gray, radius)).ravel(), minlength=LBP_GRID ** 2 * LBP_CODES)
                  for radius in LBP_RADII]
    return np.concatenate(histograms) / CELL ** 2


def extract_features(image):
    """Ảnh RGB 128×128 (PIL hoặc numpy) → vector float32 320 số; là transform cuối cùng."""
    return lbp(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)).astype(np.float32)


def build_model():
    return RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)


if __name__ == "__main__":
    # đặc trưng phải phản ứng đúng lý thuyết trên ảnh tổng hợp
    size = FEATURE_SIZE
    flat = np.full((size, size), 100, np.uint8)
    assert (lbp_codes(flat, 1)[1:-1, 1:-1] == LBP_POINTS).all()                         # vùng phẳng: mọi lân cận ≥ tâm → mã 8
    spot = np.zeros((size, size), np.uint8)
    spot[size // 2, size // 2] = 255
    assert lbp_codes(spot, 1)[size // 2, size // 2] == 0                                # chấm sáng: mọi lân cận tối hơn → mã 0
    assert lbp_codes(255 - spot, 1)[size // 2, size // 2] == LBP_POINTS                 # chấm tối → mã 8
    edge = np.zeros((size, size), np.uint8)
    edge[:, size // 2:] = 255
    assert (lbp_codes(edge, 1)[1:-1, size // 2] == 5).all()                             # mép sáng của biên dọc: 3 lân cận bên trái tối → mã 5
    noise = np.random.default_rng(0).integers(0, 256, (size, size, 3), np.uint8)
    assert (lbp_codes(cv2.cvtColor(noise, cv2.COLOR_RGB2GRAY), 2) == LBP_POINTS + 1).mean() > 0.3  # nhiễu → nhiều mẫu lộn xộn (mã 9)
    features = extract_features(noise)
    assert features.shape == (320,) and features.dtype == np.float32, features.shape
    assert abs(features.sum() - len(LBP_RADII) * LBP_GRID ** 2) < 1e-3                  # mỗi ô của mỗi bán kính: tổng tỷ lệ = 1
    print("đặc trưng ok", features.shape)
