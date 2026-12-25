"""Random Forest trên đặc trưng thủ công cho ảnh RGB 128×128, 2 lớp

Mỗi ảnh → 1 vector số → 300 cây quyết định bỏ phiếu. Có 3 loại đặc trưng, dùng riêng hoặc ghép nối tiếp nhau:
  - HSV: màu sắc   → 16 × 4 × 4 ô màu                       =   256 số
  - HOG: hình dạng → 7 × 7 block × 4 cell × 9 hướng          = 1.764 số
  - LBP: kết cấu   → 2 bán kính × 4 × 4 ô × 10 mã            =   320 số
"""
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier

FEATURE_SIZE = 128                                   # ảnh đưa vào trích đặc trưng: 128×128

# ---------- Tham số HSV ----------
HUE_BINS = 16                                        # H (màu gì) chia 16 khoảng
SATURATION_BINS = 4                                  # S (đậm hay nhạt) chia 4 khoảng
VALUE_BINS = 4                                       # V (sáng hay tối) chia 4 khoảng

# ---------- Tham số HOG ----------
CELL_SIZE = 16                                       # mỗi cell 16×16 pixel
CELLS_PER_SIDE = FEATURE_SIZE // CELL_SIZE           # 8 cell mỗi cạnh ảnh
BLOCKS_PER_SIDE = CELLS_PER_SIDE - 1                 # block 2×2 cell trượt từng cell → 7 vị trí mỗi cạnh
DIRECTIONS = 9                                       # 0–180° chia 9 hướng
DEGREES_PER_DIRECTION = 180 // DIRECTIONS            # mỗi hướng 20°
MAX_BLOCK_VALUE = 0.2                                # ngưỡng chặn khi chuẩn hóa block

# ---------- Tham số LBP ----------
RADII = (1, 2)                                       # so với các điểm cách tâm 1 pixel, rồi 2 pixel
POINTS = 8                                           # 8 điểm trên vòng tròn
MIXED_CODE = POINTS + 1                              # mã 9: mẫu lộn xộn
CODES = POINTS + 2                                   # 10 mã: 0–8 và mã 9
AREAS_PER_SIDE = 4                                   # lưới 4×4 ô
AREA_SIZE = FEATURE_SIZE // AREAS_PER_SIDE           # mỗi ô 32×32 pixel
PADDING = max(RADII) + 1                             # viền thêm quanh ảnh, đủ để dịch theo bán kính lớn nhất


# ---------- 1. HSV: tỷ lệ pixel rơi vào mỗi ô màu ----------
def hsv_histogram(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    counts = cv2.calcHist(
        images=[hsv],
        channels=[0, 1, 2],                                          # đếm theo tổ hợp cả 3 kênh H, S, V
        mask=None,                                                   # dùng toàn bộ ảnh
        histSize=[HUE_BINS, SATURATION_BINS, VALUE_BINS],
        ranges=[0, 180, 0, 256, 0, 256],                             # OpenCV: H từ 0–179, S và V từ 0–255
    )

    counts = counts.ravel()                                          # bảng 16 × 4 × 4 → 256 số
    return counts / counts.sum()                                     # số đếm → tỷ lệ, tổng = 1


# ---------- 2. HOG: trong mỗi vùng ảnh, các cạnh nằm theo hướng nào ----------
def normalize(block):
    """Chia cho độ dài vector để block có độ dài 1 (1e-10: tránh chia cho 0 ở vùng phẳng)."""
    length = np.sqrt((block ** 2).sum() + 1e-10)
    return block / length


def hog_gradients(gray):
    """Mỗi pixel → độ mạnh của cạnh và số thứ tự hướng (0–8)."""
    gradient_x = cv2.Sobel(gray, cv2.CV_32F, dx=1, dy=0, ksize=1)    # pixel bên phải − pixel bên trái
    gradient_y = cv2.Sobel(gray, cv2.CV_32F, dx=0, dy=1, ksize=1)    # pixel bên dưới − pixel bên trên
    magnitude, angle = cv2.cartToPolar(gradient_x, gradient_y, angleInDegrees=True)

    angle = angle % 180                                              # hai chiều ngược nhau coi là cùng một hướng
    direction = angle // DEGREES_PER_DIRECTION
    return magnitude, direction.astype(int)


def hog_cells(magnitude, direction):
    """Mỗi cell → 9 số: tổng độ mạnh của cạnh theo từng hướng."""
    cells = np.zeros((CELLS_PER_SIDE, CELLS_PER_SIDE, DIRECTIONS))
    for row in range(CELLS_PER_SIDE):
        for column in range(CELLS_PER_SIDE):
            top = row * CELL_SIZE
            left = column * CELL_SIZE
            cell_magnitude = magnitude[top:top + CELL_SIZE, left:left + CELL_SIZE]
            cell_direction = direction[top:top + CELL_SIZE, left:left + CELL_SIZE]

            # mỗi pixel cộng độ mạnh của nó vào hướng của nó
            cells[row, column] = np.bincount(
                cell_direction.ravel(),
                weights=cell_magnitude.ravel(),
                minlength=DIRECTIONS,
            )
    return cells


def hog(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = gray.astype(np.float32)

    magnitude, direction = hog_gradients(gray)
    cells = hog_cells(magnitude, direction)

    # ghép 2×2 cell thành block rồi chuẩn hóa để giảm ảnh hưởng của độ sáng và độ tương phản
    blocks = []
    for row in range(BLOCKS_PER_SIDE):
        for column in range(BLOCKS_PER_SIDE):
            block = cells[row:row + 2, column:column + 2]
            block = block.ravel()                                    # 2 × 2 × 9 = 36 số
            block = normalize(block)
            block = np.minimum(block, MAX_BLOCK_VALUE)               # L2-Hys: một cạnh quá mạnh không lấn át cả block
            block = normalize(block)
            blocks.append(block)
    return np.concatenate(blocks)                                    # 49 × 36 = 1.764 số


# ---------- 3. LBP: bề mặt mịn hay sần ----------
def shift_image(padded, down, right):
    """Trả về ảnh mà tại mỗi vị trí là pixel nằm cách đó `down` hàng xuống dưới và `right` cột sang phải."""
    top = PADDING + down
    left = PADDING + right
    return padded[top:top + FEATURE_SIZE, left:left + FEATURE_SIZE]


def lbp_neighbour(padded, radius, point):
    """Độ sáng tại điểm thứ `point` trên vòng tròn quanh mỗi pixel, tính cho cả ảnh cùng lúc."""
    angle = 2 * np.pi * point / POINTS
    down = round(-radius * np.sin(angle), 5)                         # dấu trừ vì hàng trong ảnh tăng dần xuống dưới
    right = round(radius * np.cos(angle), 5)

    # điểm chéo rơi vào vị trí lẻ → nội suy song tuyến tính từ 4 pixel bao quanh, pixel càng gần trọng số càng lớn
    top = int(np.floor(down))
    left = int(np.floor(right))
    bottom_weight = down - top
    right_weight = right - left
    top_weight = 1 - bottom_weight
    left_weight = 1 - right_weight

    top_left = top_weight * left_weight * shift_image(padded, top, left)
    top_right = top_weight * right_weight * shift_image(padded, top, left + 1)
    bottom_left = bottom_weight * left_weight * shift_image(padded, top + 1, left)
    bottom_right = bottom_weight * right_weight * shift_image(padded, top + 1, left + 1)
    return top_left + top_right + bottom_left + bottom_right


def lbp_codes(gray, radius):
    """Mỗi pixel → 1 mã 0–9, từ việc so 8 điểm trên vòng tròn quanh nó với chính nó."""
    padded = np.pad(gray, PADDING)                                   # ngoài ảnh coi là 0

    bits = []
    for point in range(POINTS):
        neighbour = lbp_neighbour(padded, radius, point)
        bit = neighbour >= gray - 1e-6                               # 1 = sáng bằng hoặc hơn tâm (1e-6: bỏ qua sai số làm tròn)
        bits.append(bit)
    bits = np.stack(bits)                                            # (8, 128, 128): 8 bit cho mỗi pixel

    # số lần đổi 0 ↔ 1 khi đi hết vòng tròn: so mỗi bit với bit đứng ngay trước nó
    previous_bits = np.roll(bits, 1, axis=0)
    changes = (bits != previous_bits).sum(axis=0)

    number_of_ones = bits.sum(axis=0)
    is_regular = changes <= 2
    return np.where(is_regular, number_of_ones, MIXED_CODE)          # mẫu đều đặn: đếm số bit 1 (0–8); mẫu lộn xộn: mã 9


def lbp(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = gray.astype(np.float64)

    histograms = []
    for radius in RADII:
        codes = lbp_codes(gray, radius)
        for row in range(AREAS_PER_SIDE):
            for column in range(AREAS_PER_SIDE):
                top = row * AREA_SIZE
                left = column * AREA_SIZE
                area = codes[top:top + AREA_SIZE, left:left + AREA_SIZE]
                counts = np.bincount(area.ravel(), minlength=CODES)
                histograms.append(counts / area.size)                # tỷ lệ mỗi mã trong ô
    return np.concatenate(histograms)                                # 2 × 16 × 10 = 320 số


# ---------- Ghép đặc trưng và mô hình ----------
# tên đặc trưng → hàm trích
FEATURES = {
    "HSV": hsv_histogram,
    "HOG": hog,
    "LBP": lbp,
}

# tên đặc trưng → độ dài vector
LENGTHS = {
    "HSV": HUE_BINS * SATURATION_BINS * VALUE_BINS,                              # 256
    "HOG": BLOCKS_PER_SIDE * BLOCKS_PER_SIDE * 4 * DIRECTIONS,                   # 1.764
    "LBP": len(RADII) * AREAS_PER_SIDE * AREAS_PER_SIDE * CODES,                 # 320
}


def extract_features(image, names):
    """names = ["HSV"] hoặc ["HSV", "HOG"]...: ghép nối tiếp các vector thành một vector."""
    rgb = np.asarray(image)

    vectors = []
    for name in names:
        extract = FEATURES[name]
        vectors.append(extract(rgb))

    vector = np.concatenate(vectors)
    return vector.astype(np.float32)


def build_model():
    return RandomForestClassifier(
        n_estimators=300,        # 300 cây
        criterion="gini",        # chọn câu hỏi làm giảm Gini nhiều nhất
        max_features="sqrt",     # mỗi nút chỉ xét ngẫu nhiên √(số đặc trưng) → các cây khác nhau
        max_depth=None,          # cây mọc đến khi lá thuần nhất
        bootstrap=True,          # mỗi cây học trên một mẫu bốc có hoàn lại từ ảnh train
        random_state=42,
        n_jobs=-1,               # dùng mọi nhân CPU
    )


# ---------- Tự kiểm tra: py -3.12 random_forest.py ----------
def self_check():
    image_shape = (FEATURE_SIZE, FEATURE_SIZE, 3)

    # độ dài vector đúng như khai báo
    noise = np.random.default_rng(0).integers(0, 256, image_shape, np.uint8)
    for name in FEATURES:
        vector = extract_features(noise, [name])
        assert vector.shape == (LENGTHS[name],), name

    # HSV: ảnh đỏ thuần → mọi pixel rơi vào ô H = 0, S và V cao nhất
    red = np.zeros(image_shape, np.uint8)
    red[:, :, 0] = 255
    histogram = hsv_histogram(red).reshape(HUE_BINS, SATURATION_BINS, VALUE_BINS)
    assert histogram[0, -1, -1] == 1

    # HOG: nửa trái đen, nửa phải trắng → biên dọc → gradient nằm ngang → hướng 0–20°
    edge = np.zeros(image_shape, np.uint8)
    edge[:, FEATURE_SIZE // 2:] = 255
    total_per_direction = hog(edge).reshape(-1, DIRECTIONS).sum(axis=0)
    assert total_per_direction.argmax() == 0

    # LBP: vùng phẳng → cả 8 điểm bằng tâm → mã 8 (bỏ viền ngoài vì ngoài ảnh coi là 0)
    flat = np.full((FEATURE_SIZE, FEATURE_SIZE), 100.0)
    codes = lbp_codes(flat, radius=1)
    assert (codes[1:-1, 1:-1] == 8).all()

    print("Đặc trưng ok |", LENGTHS)


if __name__ == "__main__":
    self_check()
