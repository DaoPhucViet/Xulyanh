# ############################################################################
# PHÂN CÔNG: TV1 (Nền tảng mô hình màu)  |  CHỨC NĂNG 1 – Chuyển đổi mô hình màu
# Đây là file thuật toán gốc của cả dự án: mọi file khác đều gọi vào đây để đổi không gian màu.
# Nhóm hàm: [A] chuẩn hóa dữ liệu -> [B] RGB<->CMY -> [C] RGB<->CMYK -> [D] RGB<->HSV
#           -> [E] hàm tổng quát + kiểm chứng sai số + đối chiếu OpenCV + tra cứu pixel.
# Giao diện dùng: MainWindow.update_conversion / _fill_verify_table / show_pixel_info (src/gui/main_window.py).
# ############################################################################
"""
color_conversions.py
====================
Tự cài đặt (from scratch) các công thức chuyển đổi giữa các mô hình màu
RGB <-> CMY, RGB <-> CMYK, RGB <-> HSV bằng phép toán vector hóa NumPy.

Quy ước dữ liệu
---------------
* Ảnh đầu vào/đầu ra ở dạng ``uint8`` có giá trị [0, 255], thứ tự kênh **RGB**
  (lưu ý: OpenCV đọc ảnh theo thứ tự BGR, cần đảo kênh trước khi đưa vào đây).
* Bên trong các hàm, ảnh được chuẩn hóa về số thực ``float64`` trong đoạn [0, 1]
  để tránh tràn số và để khớp với công thức toán học.
* Đơn vị các kênh sau khi chuyển đổi:
    - C, M, Y, K : [0, 1]   (lượng mực, 0 = không mực, 1 = đậm đặc)
    - H          : [0, 360) (độ, góc trên vòng tròn màu)
    - S, V       : [0, 1]
"""

from __future__ import annotations

import numpy as np

# Hằng số nhỏ để tránh phép chia cho 0
EPS = 1e-10

# Danh sách các mô hình màu được hỗ trợ
SUPPORTED_SPACES = ("RGB", "CMY", "CMYK", "HSV")


# ---------------------------------------------------------------------------
# Tiện ích chuẩn hóa dữ liệu
# ---------------------------------------------------------------------------
# >>> [TV1] CN1 – Chuyển đổi mô hình màu | [A] Chuẩn hóa
# >>> Mô tả: uint8 [0,255] -> float [0,1] để tính công thức không bị tràn số.
# >>> Được gọi bởi: mọi hàm convert_*, segmentation.segment_hsv
def to_float(img_uint8: np.ndarray) -> np.ndarray:
    """Chuẩn hóa ảnh uint8 [0, 255] về float64 [0, 1]."""
    return img_uint8.astype(np.float64) / 255.0


# >>> [TV1] CN1 – Chuyển đổi mô hình màu | [A] Chuẩn hóa
# >>> Mô tả: float [0,1] -> uint8 [0,255] (làm tròn + cắt biên) để hiển thị/lưu ảnh.
# >>> Được gọi bởi: convert_to_rgb, update_conversion
def to_uint8(img_float: np.ndarray) -> np.ndarray:
    """Chuyển ảnh float [0, 1] về uint8 [0, 255] (có làm tròn và cắt biên)."""
    return np.clip(np.round(img_float * 255.0), 0, 255).astype(np.uint8)


# >>> [TV1] CN1 – Chuyển đổi mô hình màu | [A] Chuẩn hóa
# >>> Mô tả: Tách mảng (H,W,3) thành 3 mảng 2 chiều để viết công thức gọn.
# >>> Được gọi bởi: rgb_to_cmyk, rgb_to_hsv, hsv_to_rgb
def _split(img: np.ndarray):
    """Tách ảnh (H, W, 3) thành 3 mảng 2 chiều."""
    return img[..., 0], img[..., 1], img[..., 2]


# ---------------------------------------------------------------------------
# 1. RGB <-> CMY
# ---------------------------------------------------------------------------
# >>> [TV1] CN1 – Chuyển đổi mô hình màu | [B] RGB<->CMY
# >>> Mô tả: C=1-R, M=1-G, Y=1-B (màu trừ = phần bù của màu cộng).
# >>> Được gọi bởi: convert_from_rgb
def rgb_to_cmy(rgb: np.ndarray) -> np.ndarray:
    """RGB [0,1] -> CMY [0,1].   Công thức:  C = 1 - R,  M = 1 - G,  Y = 1 - B."""
    return 1.0 - rgb


# >>> [TV1] CN1 – Chuyển đổi mô hình màu | [B] RGB<->CMY
# >>> Mô tả: Công thức ngược của rgb_to_cmy.
# >>> Được gọi bởi: convert_to_rgb
def cmy_to_rgb(cmy: np.ndarray) -> np.ndarray:
    """CMY [0,1] -> RGB [0,1].   Công thức:  R = 1 - C,  G = 1 - M,  B = 1 - Y."""
    return 1.0 - cmy


# ---------------------------------------------------------------------------
# 2. RGB <-> CMYK
# ---------------------------------------------------------------------------
# >>> [TV1] CN1 – Chuyển đổi mô hình màu | [C] RGB<->CMYK
# >>> Mô tả: Bước 1 tính K = 1-max(R,G,B); bước 2 tính C,M,Y theo K; xử lý K=1 để tránh chia 0.
# >>> Được gọi bởi: convert_from_rgb
def rgb_to_cmyk(rgb: np.ndarray) -> np.ndarray:
    """
    RGB [0,1] -> CMYK [0,1], trả về mảng (H, W, 4).

    Bước 1:  K = 1 - max(R, G, B)
    Bước 2:  C = (1 - R - K) / (1 - K)   (tương tự cho M, Y)
             Nếu K = 1 (điểm ảnh đen tuyệt đối) thì C = M = Y = 0.
    """
    r, g, b = _split(rgb)
    k = 1.0 - np.max(rgb, axis=-1)
    denom = 1.0 - k
    safe = denom > EPS                       # vị trí không phải đen tuyệt đối
    denom_safe = np.where(safe, denom, 1.0)  # tránh chia cho 0

    c = np.where(safe, (1.0 - r - k) / denom_safe, 0.0)
    m = np.where(safe, (1.0 - g - k) / denom_safe, 0.0)
    y = np.where(safe, (1.0 - b - k) / denom_safe, 0.0)
    return np.clip(np.stack([c, m, y, k], axis=-1), 0.0, 1.0)


# >>> [TV1] CN1 – Chuyển đổi mô hình màu | [C] RGB<->CMYK
# >>> Mô tả: R=(1-C)(1-K), G=(1-M)(1-K), B=(1-Y)(1-K).
# >>> Được gọi bởi: convert_to_rgb
def cmyk_to_rgb(cmyk: np.ndarray) -> np.ndarray:
    """CMYK [0,1] -> RGB [0,1].  Công thức:  R = (1 - C)(1 - K)  (tương tự G, B)."""
    c, m, y, k = cmyk[..., 0], cmyk[..., 1], cmyk[..., 2], cmyk[..., 3]
    r = (1.0 - c) * (1.0 - k)
    g = (1.0 - m) * (1.0 - k)
    b = (1.0 - y) * (1.0 - k)
    return np.stack([r, g, b], axis=-1)


# ---------------------------------------------------------------------------
# 3. RGB <-> HSV
# ---------------------------------------------------------------------------
# >>> [TV1] CN1 – Chuyển đổi mô hình màu | [D] RGB<->HSV
# >>> Mô tả: Tính V=Cmax, S=Δ/Cmax, H theo 3 nhánh (R/G/B lớn nhất) bằng np.where (vector hóa, không dùng vòng lặp).
# >>> Được gọi bởi: convert_from_rgb, segmentation.run_segmentation, MainWindow.load_image
def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """
    RGB [0,1] -> HSV với H tính bằng độ [0, 360), S và V trong [0, 1].

        Cmax = max(R,G,B),  Cmin = min(R,G,B),  Δ = Cmax - Cmin
        H = 0                          nếu Δ = 0
            60 * (((G - B)/Δ) mod 6)   nếu Cmax = R
            60 * ((B - R)/Δ + 2)       nếu Cmax = G
            60 * ((R - G)/Δ + 4)       nếu Cmax = B
        S = 0 nếu Cmax = 0, ngược lại Δ / Cmax
        V = Cmax
    """
    r, g, b = _split(rgb)
    c_max = np.max(rgb, axis=-1)
    c_min = np.min(rgb, axis=-1)
    delta = c_max - c_min

    h = np.zeros_like(c_max)
    has_color = delta > EPS
    delta_safe = np.where(has_color, delta, 1.0)

    # Xác định kênh lớn nhất (ưu tiên R -> G -> B khi bằng nhau)
    is_r = has_color & (c_max == r)
    is_g = has_color & (c_max == g) & ~is_r
    is_b = has_color & ~is_r & ~is_g

    h = np.where(is_r, 60.0 * np.mod((g - b) / delta_safe, 6.0), h)
    h = np.where(is_g, 60.0 * ((b - r) / delta_safe + 2.0), h)
    h = np.where(is_b, 60.0 * ((r - g) / delta_safe + 4.0), h)
    h = np.mod(h, 360.0)  # đảm bảo H nằm trong [0, 360)

    s = np.where(c_max > EPS, delta / np.where(c_max > EPS, c_max, 1.0), 0.0)
    v = c_max
    return np.stack([h, s, v], axis=-1)


# >>> [TV1] CN1 – Chuyển đổi mô hình màu | [D] RGB<->HSV
# >>> Mô tả: Chia H thành 6 cung 60°, np.select chọn (R',G',B') rồi cộng m = V-C.
# >>> Được gọi bởi: convert_to_rgb, channel_analysis.channel_to_image (tô màu Hue)
def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """
    HSV (H độ, S/V [0,1]) -> RGB [0,1].

        C = V * S
        X = C * (1 - |(H/60) mod 2 - 1|)
        m = V - C
        (R', G', B') phụ thuộc vào H thuộc 1 trong 6 cung 60 độ
        (R, G, B)  = (R' + m, G' + m, B' + m)
    """
    h, s, v = _split(hsv)
    c = v * s
    h_prime = np.mod(h, 360.0) / 60.0
    x = c * (1.0 - np.abs(np.mod(h_prime, 2.0) - 1.0))
    m = v - c
    zero = np.zeros_like(h)

    sector = np.floor(h_prime).astype(np.int32) % 6
    conditions = [sector == i for i in range(6)]
    r1 = np.select(conditions, [c, x, zero, zero, x, c])
    g1 = np.select(conditions, [x, c, c, x, zero, zero])
    b1 = np.select(conditions, [zero, zero, x, c, c, x])
    return np.stack([r1 + m, g1 + m, b1 + m], axis=-1)


# ---------------------------------------------------------------------------
# 4. Hàm tổng quát & kiểm chứng
# ---------------------------------------------------------------------------
# >>> [TV1] CN1 – Chuyển đổi mô hình màu | [E] Hàm tổng quát
# >>> Mô tả: Bảng tra tên không gian màu -> hàm chuyển xuôi / ngược (tránh if-else dài).
# >>> Được gọi bởi: convert_from_rgb, convert_to_rgb
_FORWARD = {"RGB": lambda x: x.copy(), "CMY": rgb_to_cmy, "CMYK": rgb_to_cmyk, "HSV": rgb_to_hsv}
_BACKWARD = {"RGB": lambda x: x.copy(), "CMY": cmy_to_rgb, "CMYK": cmyk_to_rgb, "HSV": hsv_to_rgb}


# >>> [TV1] CN1 – Chuyển đổi mô hình màu | [E] Hàm tổng quát
# >>> Mô tả: Giao diện duy nhất cho phần còn lại của dự án: ảnh RGB uint8 -> không gian bất kỳ.
# >>> Được gọi bởi: channel_analysis.decompose, round_trip_error
def convert_from_rgb(img_rgb_uint8: np.ndarray, space: str) -> np.ndarray:
    """Chuyển ảnh RGB uint8 sang không gian ``space`` (giá trị thực, đơn vị như mô tả đầu file)."""
    if space not in _FORWARD:
        raise ValueError(f"Mô hình màu không hỗ trợ: {space}")
    return _FORWARD[space](to_float(img_rgb_uint8))


# >>> [TV1] CN1 – Chuyển đổi mô hình màu | [E] Hàm tổng quát
# >>> Mô tả: Dữ liệu ở không gian bất kỳ -> ảnh RGB uint8.
# >>> Được gọi bởi: round_trip_error
def convert_to_rgb(data: np.ndarray, space: str) -> np.ndarray:
    """Chuyển dữ liệu ở không gian ``space`` về ảnh RGB uint8."""
    if space not in _BACKWARD:
        raise ValueError(f"Mô hình màu không hỗ trợ: {space}")
    return to_uint8(_BACKWARD[space](data))


# >>> [TV1] CN1 – Chuyển đổi mô hình màu | [E] Kiểm chứng
# >>> Mô tả: Chuyển RGB->X->RGB rồi so với ảnh gốc, trả MAE/sai số max/bản đồ sai số (chứng minh công thức đúng).
# >>> Được gọi bởi: MainWindow.update_conversion, _fill_verify_table
def round_trip_error(img_rgb_uint8: np.ndarray, space: str) -> dict:
    """
    Kiểm chứng tính đúng đắn của cặp công thức xuôi/ngược:
        RGB -> space -> RGB, sau đó so sánh với ảnh gốc.

    Trả về dict gồm ảnh khôi phục, MAE (sai số tuyệt đối trung bình) và
    sai số lớn nhất (đơn vị mức xám 0-255).
    """
    converted = convert_from_rgb(img_rgb_uint8, space)
    restored = convert_to_rgb(converted, space)
    diff = np.abs(restored.astype(np.int16) - img_rgb_uint8.astype(np.int16))
    return {
        "converted": converted,
        "restored": restored,
        "diff": diff.astype(np.uint8),
        "mae": float(diff.mean()),
        "max_error": int(diff.max()),
    }


# >>> [TV1] CN1 – Chuyển đổi mô hình màu | [E] Đối chiếu OpenCV
# >>> Mô tả: So HSV tự cài đặt với cv2.cvtColor; Hue so theo khoảng cách vòng tròn (359° ~ 1°).
# >>> Được gọi bởi: MainWindow._fill_verify_table
def compare_hsv_with_opencv(img_rgb_uint8: np.ndarray) -> dict:
    """
    Đối chiếu kết quả HSV tự cài đặt với hàm ``cv2.cvtColor`` của OpenCV
    (dùng ảnh float32 để OpenCV trả về H trong [0, 360], S/V trong [0, 1]).
    """
    import cv2  # import cục bộ: module lõi không phụ thuộc bắt buộc vào OpenCV

    ours = convert_from_rgb(img_rgb_uint8, "HSV")
    ref = cv2.cvtColor(to_float(img_rgb_uint8).astype(np.float32), cv2.COLOR_RGB2HSV).astype(np.float64)

    # Sai khác Hue tính theo khoảng cách trên vòng tròn (359° và 1° chỉ lệch 2°)
    dh = np.abs(ours[..., 0] - ref[..., 0])
    dh = np.minimum(dh, 360.0 - dh)
    chromatic = ours[..., 1] > 0.01  # Hue không xác định với pixel xám -> bỏ qua
    return {
        "max_dh_deg": float(dh[chromatic].max()) if chromatic.any() else 0.0,
        "max_ds": float(np.abs(ours[..., 1] - ref[..., 1]).max()),
        "max_dv": float(np.abs(ours[..., 2] - ref[..., 2]).max()),
    }


# >>> [TV1] CN1 – Chuyển đổi mô hình màu | [E] Tra cứu pixel
# >>> Mô tả: Giá trị 1 điểm ảnh ở cả 4 mô hình màu.
# >>> Được gọi bởi: MainWindow.show_pixel_info, pick_color_from_image
def pixel_in_all_spaces(rgb_pixel) -> dict:
    """Tính giá trị 1 điểm ảnh (R, G, B uint8) ở tất cả các mô hình màu (dùng cho tra cứu)."""
    px = np.asarray(rgb_pixel, dtype=np.uint8).reshape(1, 1, 3)
    f = to_float(px)
    return {
        "RGB": tuple(int(v) for v in px[0, 0]),
        "CMY": tuple(float(v) for v in rgb_to_cmy(f)[0, 0]),
        "CMYK": tuple(float(v) for v in rgb_to_cmyk(f)[0, 0]),
        "HSV": tuple(float(v) for v in rgb_to_hsv(f)[0, 0]),
    }

