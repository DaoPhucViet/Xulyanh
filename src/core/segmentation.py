# ############################################################################
# PHÂN CÔNG: TV3 (Phân đoạn & So sánh)  |  CHỨC NĂNG 3 (phân đoạn ngưỡng RGB/HSV) + CHỨC NĂNG 4 (so sánh tập ảnh)
# Nhóm: [A] cấu trúc ngưỡng + preset màu -> [B] phân đoạn RGB/HSV + hậu xử lý -> [C] chỉ số đánh giá
#       (IoU, Precision/Recall, số vùng liên thông) -> [D] hàm tổng hợp run_segmentation -> [E] tiện ích chọn màu/lưu.
# Phụ thuộc: color_conversions.rgb_to_hsv (TV1). Giao diện dùng: MainWindow.update_segmentation và run_batch.
# ############################################################################
"""
segmentation.py
===============
Phân đoạn ảnh theo ngưỡng màu trên hai không gian RGB và HSV, cùng các chỉ số
dùng để so sánh kết quả phân đoạn.

Nguyên lý: một điểm ảnh thuộc đối tượng khi giá trị của **cả 3 kênh** đều nằm
trong khoảng [min, max] tương ứng:

    Mask(x, y) = 1  nếu  min_i <= c_i(x, y) <= max_i  với mọi kênh i
                 0  trong trường hợp ngược lại

Riêng kênh Hue là đại lượng góc (vòng tròn 0° ≡ 360°). Nếu H_min > H_max thì
dải Hue được hiểu là "vòng qua 0°", ví dụ [340°, 15°] dùng cho màu Đỏ:
    H >= 340°  HOẶC  H <= 15°
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .color_conversions import rgb_to_hsv, to_float


# ---------------------------------------------------------------------------
# Cấu trúc ngưỡng
# ---------------------------------------------------------------------------
# >>> [TV3] CN3 – Phân đoạn theo ngưỡng | [A] Cấu trúc ngưỡng
# >>> Mô tả: Ngưỡng min/max cho R,G,B (0-255).
# >>> Được gọi bởi: MainWindow.current_rgb_threshold
@dataclass
class RGBThreshold:
    """Ngưỡng trên không gian RGB, đơn vị mức xám 0 – 255."""
    r_min: int = 0
    r_max: int = 255
    g_min: int = 0
    g_max: int = 255
    b_min: int = 0
    b_max: int = 255

    def describe(self) -> str:
        return (f"R[{self.r_min}–{self.r_max}] G[{self.g_min}–{self.g_max}] "
                f"B[{self.b_min}–{self.b_max}]")


# >>> [TV3] CN3 – Phân đoạn theo ngưỡng | [A] Cấu trúc ngưỡng
# >>> Mô tả: Ngưỡng H(độ), S/V(%); hue_wraps=True khi H min > H max (dải Hue vòng qua 0°, dùng cho màu Đỏ).
# >>> Được gọi bởi: MainWindow.current_hsv_threshold
@dataclass
class HSVThreshold:
    """Ngưỡng trên không gian HSV: H theo độ (0 – 360), S và V theo phần trăm (0 – 100)."""
    h_min: int = 0
    h_max: int = 360
    s_min: int = 0
    s_max: int = 100
    v_min: int = 0
    v_max: int = 100

    @property
    def hue_wraps(self) -> bool:
        """True nếu dải Hue vòng qua 0° (H_min > H_max)."""
        return self.h_min > self.h_max

    def describe(self) -> str:
        wrap = " (vòng qua 0°)" if self.hue_wraps else ""
        return (f"H[{self.h_min}°–{self.h_max}°]{wrap} S[{self.s_min}–{self.s_max}%] "
                f"V[{self.v_min}–{self.v_max}%]")


# >>> [TV3] CN3 – Phân đoạn theo ngưỡng | [A] Preset màu
# >>> Mô tả: Một bộ ngưỡng mẫu (RGB + HSV) cho 1 màu mục tiêu.
# >>> Được gọi bởi: PRESETS
@dataclass
class ColorPreset:
    key: str            # Khóa dùng để tra cứu ground truth (vd: "red")
    name: str           # Tên hiển thị
    rgb: RGBThreshold
    hsv: HSVThreshold


# Bộ ngưỡng mẫu cho các màu phổ biến.
# Ngưỡng RGB được chọn theo cách "tự nhiên" (giống cách sinh viên thường đặt):
# kênh chính cao, các kênh khác thấp -> hoạt động tốt khi đủ sáng nhưng dễ hỏng khi
# có bóng đổ/chói sáng. Ngưỡng HSV cố định dải Hue và để rộng V.
# >>> [TV3] CN3 – Phân đoạn theo ngưỡng | [A] Preset màu
# >>> Mô tả: 5 preset Đỏ/Xanh lá/Xanh dương/Vàng/Cam. RGB đặt 'tự nhiên' nên dễ hỏng khi đổi ánh sáng; HSV cố định Hue.
# >>> Được gọi bởi: MainWindow._setup_widgets, on_preset_changed
PRESETS: list[ColorPreset] = [
    ColorPreset("red", "Đỏ",
                RGBThreshold(150, 255, 0, 100, 0, 100),
                HSVThreshold(340, 15, 40, 100, 15, 100)),
    ColorPreset("green", "Xanh lá",
                RGBThreshold(0, 120, 120, 255, 0, 120),
                HSVThreshold(75, 160, 35, 100, 15, 100)),
    ColorPreset("blue", "Xanh dương",
                RGBThreshold(0, 100, 0, 140, 130, 255),
                HSVThreshold(195, 260, 40, 100, 15, 100)),
    ColorPreset("yellow", "Vàng",
                RGBThreshold(170, 255, 150, 255, 0, 120),
                HSVThreshold(42, 70, 40, 100, 25, 100)),
    ColorPreset("orange", "Cam",
                RGBThreshold(180, 255, 80, 150, 0, 90),
                HSVThreshold(16, 40, 50, 100, 25, 100)),
]
PRESET_BY_KEY = {p.key: p for p in PRESETS}


# ---------------------------------------------------------------------------
# Phân đoạn
# ---------------------------------------------------------------------------
# >>> [TV3] CN3 – Phân đoạn theo ngưỡng | [B] Phân đoạn RGB
# >>> Mô tả: Mask = AND của 3 điều kiện min<=kênh<=max trên R,G,B.
# >>> Được gọi bởi: run_segmentation
def segment_rgb(img_rgb: np.ndarray, thr: RGBThreshold) -> np.ndarray:
    """Tạo mặt nạ nhị phân (bool) bằng ngưỡng RGB."""
    r, g, b = img_rgb[..., 0], img_rgb[..., 1], img_rgb[..., 2]
    return ((r >= thr.r_min) & (r <= thr.r_max) &
            (g >= thr.g_min) & (g <= thr.g_max) &
            (b >= thr.b_min) & (b <= thr.b_max))


# >>> [TV3] CN3 – Phân đoạn theo ngưỡng | [B] Phân đoạn HSV
# >>> Mô tả: Như RGB nhưng đổi sang HSV trước; Hue xử lý vòng tròn bằng phép OR khi hue_wraps.
# >>> Được gọi bởi: run_segmentation
def segment_hsv(img_rgb: np.ndarray, thr: HSVThreshold, hsv: np.ndarray | None = None) -> np.ndarray:
    """
    Tạo mặt nạ nhị phân (bool) bằng ngưỡng HSV.
    ``hsv`` (H độ, S/V [0,1]) có thể truyền vào sẵn để không phải tính lại.
    """
    if hsv is None:
        hsv = rgb_to_hsv(to_float(img_rgb))
    h = hsv[..., 0]
    s = hsv[..., 1] * 100.0
    v = hsv[..., 2] * 100.0

    if thr.hue_wraps:   # Dải Hue vòng qua 0°: hợp (OR) của hai khoảng
        mask_h = (h >= thr.h_min) | (h <= thr.h_max)
    else:
        mask_h = (h >= thr.h_min) & (h <= thr.h_max)
    mask_s = (s >= thr.s_min) & (s <= thr.s_max)
    mask_v = (v >= thr.v_min) & (v <= thr.v_max)
    return mask_h & mask_s & mask_v


# >>> [TV3] CN3 – Phân đoạn theo ngưỡng | [B] Hậu xử lý
# >>> Mô tả: Phép mở (xóa đốm nhiễu) rồi đóng (lấp lỗ nhỏ) bằng kernel elip.
# >>> Được gọi bởi: run_segmentation
def morphology_clean(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Lọc nhiễu bằng phép mở (xóa đốm nhỏ) rồi phép đóng (lấp lỗ nhỏ)."""
    k = max(1, int(kernel_size) | 1)  # kernel kích thước lẻ
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = mask.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
    return m > 0


# >>> [TV3] CN3 – Phân đoạn theo ngưỡng | [B] Hiển thị kết quả
# >>> Mô tả: Giữ màu vùng đối tượng, nền làm tối + xám để dễ quan sát.
# >>> Được gọi bởi: MainWindow.update_segmentation, run_batch
def apply_mask(img_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Giữ lại vùng đối tượng, phần nền được làm tối và chuyển xám nhẹ để dễ quan sát."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    background = (np.dstack([gray, gray, gray]) * 0.25).astype(np.uint8)
    return np.where(mask[..., None], img_rgb, background)


# >>> [TV3] CN3 – Phân đoạn theo ngưỡng | [B] Hiển thị kết quả
# >>> Mô tả: Mask bool -> ảnh xám 0/255.
# >>> Được gọi bởi: MainWindow.update_segmentation
def mask_to_image(mask: np.ndarray) -> np.ndarray:
    """Đổi mặt nạ bool sang ảnh xám uint8 (trắng = đối tượng)."""
    return mask.astype(np.uint8) * 255


# Màu dùng cho bản đồ sai khác giữa hai mặt nạ
# >>> [TV3] CN3 – Phân đoạn theo ngưỡng | [B] Bản đồ sai khác
# >>> Mô tả: Bảng màu: xanh lá = cả hai chọn, đỏ = chỉ RGB, xanh dương = chỉ HSV.
# >>> Được gọi bởi: diff_map, help_texts.DIFF_LEGEND
DIFF_COLORS = {
    "both": (46, 204, 113),      # Cả hai phương pháp cùng chọn  -> xanh lá
    "rgb_only": (231, 76, 60),   # Chỉ RGB chọn                  -> đỏ
    "hsv_only": (52, 152, 219),  # Chỉ HSV chọn                  -> xanh dương
}


# >>> [TV3] CN3 – Phân đoạn theo ngưỡng | [B] Bản đồ sai khác
# >>> Mô tả: Tô màu vùng giống/khác nhau giữa mask RGB và mask HSV.
# >>> Được gọi bởi: MainWindow.update_segmentation
def diff_map(mask_rgb: np.ndarray, mask_hsv: np.ndarray) -> np.ndarray:
    """Tạo ảnh màu thể hiện vùng giống/khác nhau giữa mặt nạ RGB và HSV."""
    out = np.zeros(mask_rgb.shape + (3,), dtype=np.uint8)
    out[mask_rgb & mask_hsv] = DIFF_COLORS["both"]
    out[mask_rgb & ~mask_hsv] = DIFF_COLORS["rgb_only"]
    out[~mask_rgb & mask_hsv] = DIFF_COLORS["hsv_only"]
    return out


# ---------------------------------------------------------------------------
# Chỉ số đánh giá
# ---------------------------------------------------------------------------
# >>> [TV3] CN3+CN4 | [C] Chỉ số
# >>> Mô tả: % pixel được chọn.
# >>> Được gọi bởi: SegmentationResult.__post_init__
def foreground_ratio(mask: np.ndarray) -> float:
    """Tỷ lệ phần trăm số pixel được chọn là đối tượng."""
    return float(mask.mean() * 100.0)


# >>> [TV3] CN3+CN4 | [C] Chỉ số
# >>> Mô tả: Đếm vùng liên thông (>= min_area) để đo độ vỡ vụn/nhiễu.
# >>> Được gọi bởi: SegmentationResult.__post_init__
def count_components(mask: np.ndarray, min_area: int = 15) -> int:
    """Đếm số vùng liên thông (bỏ qua vùng nhỏ hơn ``min_area`` pixel)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return int(np.sum(stats[1:, cv2.CC_STAT_AREA] >= min_area))  # bỏ nhãn 0 (nền)


# >>> [TV3] CN3+CN4 | [C] Chỉ số
# >>> Mô tả: IoU = |A∩B| / |A∪B| – độ trùng khớp 2 mặt nạ.
# >>> Được gọi bởi: SegmentationResult.__post_init__
def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over Union giữa hai mặt nạ (1.0 nếu cả hai đều rỗng)."""
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


# >>> [TV3] CN3+CN4 | [C] Chỉ số
# >>> Mô tả: Precision (chọn đúng bao nhiêu) / Recall (bắt đủ bao nhiêu) so với ground truth.
# >>> Được gọi bởi: SegmentationResult.__post_init__
def precision_recall(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Precision (độ chính xác) và Recall (độ phủ) của mặt nạ dự đoán so với ground truth."""
    tp = np.logical_and(pred, gt).sum()
    precision = tp / pred.sum() if pred.sum() else 0.0
    recall = tp / gt.sum() if gt.sum() else 0.0
    return float(precision), float(recall)


# >>> [TV3] CN3+CN4 | [D] Kết quả tổng hợp
# >>> Mô tả: Chứa 2 mask, thời gian, và tự tính toàn bộ chỉ số trong __post_init__; verdict() cho kết luận ngắn.
# >>> Được gọi bởi: run_segmentation
@dataclass
class SegmentationResult:
    """Kết quả phân đoạn của một ảnh bằng cả hai phương pháp."""
    mask_rgb: np.ndarray
    mask_hsv: np.ndarray
    time_rgb_ms: float
    time_hsv_ms: float
    gt: np.ndarray | None = None

    # Các chỉ số được tính trong __post_init__
    def __post_init__(self):
        self.ratio_rgb = foreground_ratio(self.mask_rgb)
        self.ratio_hsv = foreground_ratio(self.mask_hsv)
        self.regions_rgb = count_components(self.mask_rgb)
        self.regions_hsv = count_components(self.mask_hsv)
        self.iou_rgb_hsv = iou(self.mask_rgb, self.mask_hsv)
        if self.gt is not None:
            self.iou_rgb_gt = iou(self.mask_rgb, self.gt)
            self.iou_hsv_gt = iou(self.mask_hsv, self.gt)
            self.pr_rgb = precision_recall(self.mask_rgb, self.gt)
            self.pr_hsv = precision_recall(self.mask_hsv, self.gt)
        else:
            self.iou_rgb_gt = self.iou_hsv_gt = None
            self.pr_rgb = self.pr_hsv = None

    def verdict(self) -> str:
        """Kết luận ngắn gọn phương pháp nào tốt hơn trên ảnh này."""
        if self.gt is not None:
            d = self.iou_hsv_gt - self.iou_rgb_gt
            if abs(d) < 0.02:
                return "Tương đương"
            return f"HSV tốt hơn (+{d:.2f} IoU)" if d > 0 else f"RGB tốt hơn (+{-d:.2f} IoU)"
        d = self.ratio_hsv - self.ratio_rgb
        if abs(d) < 0.5:
            return "Kết quả gần giống nhau"
        return (f"HSV chọn nhiều hơn {d:.1f}% diện tích" if d > 0
                else f"RGB chọn nhiều hơn {-d:.1f}% diện tích")


# >>> [TV3] CN3+CN4 | [D] Hàm tổng hợp
# >>> Mô tả: Chạy RGB và HSV cùng điều kiện, đo thời gian từng bên (HSV gồm cả bước đổi màu nếu hsv=None).
# >>> Được gọi bởi: MainWindow.update_segmentation (CN3), run_batch (CN4)
def run_segmentation(img_rgb: np.ndarray, rgb_thr: RGBThreshold, hsv_thr: HSVThreshold,
                     use_morph: bool = False, kernel_size: int = 5,
                     hsv: np.ndarray | None = None, gt: np.ndarray | None = None) -> SegmentationResult:
    """
    Chạy phân đoạn trên cả RGB và HSV với cùng điều kiện hậu xử lý, đo thời gian
    (thời gian HSV bao gồm cả bước chuyển đổi RGB -> HSV nếu chưa có sẵn).
    """
    t0 = time.perf_counter()
    mask_rgb = segment_rgb(img_rgb, rgb_thr)
    if use_morph:
        mask_rgb = morphology_clean(mask_rgb, kernel_size)
    t1 = time.perf_counter()
    mask_hsv = segment_hsv(img_rgb, hsv_thr, hsv)
    if use_morph:
        mask_hsv = morphology_clean(mask_hsv, kernel_size)
    t2 = time.perf_counter()
    return SegmentationResult(mask_rgb, mask_hsv, (t1 - t0) * 1000, (t2 - t1) * 1000, gt)


# >>> [TV3] CN3 – Phân đoạn theo ngưỡng | [E] Click chọn màu
# >>> Mô tả: Tạo ngưỡng quanh màu 1 pixel: RGB ±45, Hue ±15°.
# >>> Được gọi bởi: MainWindow.pick_color_from_image
def threshold_from_pixel(rgb_pixel, rgb_tol: int = 45, hue_tol: int = 15) -> tuple[RGBThreshold, HSVThreshold]:
    """
    Tạo bộ ngưỡng xung quanh màu của một điểm ảnh (chức năng "click để chọn màu").
    RGB: ±rgb_tol trên mỗi kênh.  HSV: ±hue_tol độ cho H, S và V để rộng.
    """
    r, g, b = (int(c) for c in rgb_pixel)
    rgb_thr = RGBThreshold(max(0, r - rgb_tol), min(255, r + rgb_tol),
                           max(0, g - rgb_tol), min(255, g + rgb_tol),
                           max(0, b - rgb_tol), min(255, b + rgb_tol))
    h, s, v = rgb_to_hsv(to_float(np.array([[[r, g, b]]], dtype=np.uint8)))[0, 0]
    s, v = s * 100, v * 100
    hsv_thr = HSVThreshold(int(round(h - hue_tol)) % 360, int(round(h + hue_tol)) % 360,
                           int(max(0, s - 35)), 100, int(max(0, v - 60)), 100)
    return rgb_thr, hsv_thr


# >>> [TV3] CN3 – Phân đoạn theo ngưỡng | [E] Lưu kết quả
# >>> Mô tả: Xuất ngưỡng ra dict để ghi JSON.
# >>> Được gọi bởi: MainWindow.save_segmentation
def thresholds_to_dict(rgb_thr: RGBThreshold, hsv_thr: HSVThreshold) -> dict:
    """Xuất bộ ngưỡng ra dict (dùng khi lưu kết quả)."""
    return {"rgb": asdict(rgb_thr), "hsv": asdict(hsv_thr)}
