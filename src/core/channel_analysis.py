# ############################################################################
# PHÂN CÔNG: TV2 (Phân tích kênh màu)  |  CHỨC NĂNG 2 – Hiển thị và phân tích các kênh màu
# Nhóm hàm: [A] mô tả kênh (ChannelInfo/CHANNELS) -> [B] tách kênh (decompose)
#           -> [C] tạo ảnh hiển thị kênh (mức xám / giả màu) -> [D] thống kê + Histogram
#           -> [E] sinh nhận xét tự động (HTML).
# Phụ thuộc: color_conversions.py (TV1) để đổi không gian màu. Giao diện dùng: MainWindow.update_channels.
# ############################################################################
"""
channel_analysis.py
===================
Tách kênh, tạo ảnh hiển thị cho từng kênh, tính thống kê và sinh nhận xét
tự động cho các mô hình màu RGB, CMY, CMYK, HSV.

Để người dùng dễ đọc, giá trị của mỗi kênh được quy đổi sang **đơn vị tự nhiên**:
    * R, G, B        : mức xám 0 – 255
    * C, M, Y, K     : phần trăm mực 0 – 100 %
    * H              : góc 0 – 360 độ
    * S, V           : phần trăm 0 – 100 %
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from matplotlib import colormaps

from .color_conversions import convert_from_rgb, hsv_to_rgb


# ---------------------------------------------------------------------------
# Mô tả các kênh của từng mô hình màu
# ---------------------------------------------------------------------------
# >>> [TV2] CN2 – Phân tích kênh màu | [A] Mô tả kênh
# >>> Mô tả: Metadata 1 kênh: ký hiệu, tên, đơn vị, hệ số đổi về đơn vị hiển thị, màu vẽ Histogram.
# >>> Được gọi bởi: CHANNELS
@dataclass(frozen=True)
class ChannelInfo:
    key: str          # Ký hiệu kênh: "R", "H", ...
    name: str         # Tên đầy đủ tiếng Việt
    unit: str         # Đơn vị hiển thị
    scale: float      # Hệ số nhân từ giá trị gốc [0,1] (hoặc độ) sang đơn vị hiển thị
    max_value: float  # Giá trị lớn nhất theo đơn vị hiển thị
    color: str        # Màu dùng khi vẽ Histogram


# >>> [TV2] CN2 – Phân tích kênh màu | [A] Mô tả kênh
# >>> Mô tả: Danh sách kênh của RGB/CMY/CMYK/HSV (thêm mô hình mới chỉ cần thêm vào đây).
# >>> Được gọi bởi: decompose, MainWindow.update_channels
CHANNELS = {
    "RGB": [
        ChannelInfo("R", "Đỏ (Red)", "", 255, 255, "#e53935"),
        ChannelInfo("G", "Lục (Green)", "", 255, 255, "#43a047"),
        ChannelInfo("B", "Lam (Blue)", "", 255, 255, "#1e88e5"),
    ],
    "CMY": [
        ChannelInfo("C", "Lục lam (Cyan)", "%", 100, 100, "#00acc1"),
        ChannelInfo("M", "Đỏ tươi (Magenta)", "%", 100, 100, "#d81b60"),
        ChannelInfo("Y", "Vàng (Yellow)", "%", 100, 100, "#fbc02d"),
    ],
    "CMYK": [
        ChannelInfo("C", "Lục lam (Cyan)", "%", 100, 100, "#00acc1"),
        ChannelInfo("M", "Đỏ tươi (Magenta)", "%", 100, 100, "#d81b60"),
        ChannelInfo("Y", "Vàng (Yellow)", "%", 100, 100, "#fbc02d"),
        ChannelInfo("K", "Đen (Key/Black)", "%", 100, 100, "#424242"),
    ],
    "HSV": [
        ChannelInfo("H", "Sắc màu (Hue)", "°", 1, 360, "#8e24aa"),
        ChannelInfo("S", "Độ bão hòa (Saturation)", "%", 100, 100, "#fb8c00"),
        ChannelInfo("V", "Độ sáng (Value)", "%", 100, 100, "#546e7a"),
    ],
}

# Ngưỡng bão hòa tối thiểu để coi một pixel là "có màu" (Hue có ý nghĩa)
# >>> [TV2] CN2 – Phân tích kênh màu | [A] Ngưỡng 'pixel có màu'
# >>> Mô tả: Pixel xám/đen/trắng (S hoặc V thấp) có Hue vô nghĩa nên bị loại khỏi thống kê & Histogram của H.
# >>> Được gọi bởi: chromatic_mask
CHROMA_S_MIN = 0.15
CHROMA_V_MIN = 0.15


# >>> [TV2] CN2 – Phân tích kênh màu | [B] Tách kênh
# >>> Mô tả: Gói (ChannelInfo, ma trận giá trị) của 1 kênh sau khi tách.
# >>> Được gọi bởi: decompose
@dataclass
class ChannelData:
    info: ChannelInfo
    values: np.ndarray  # Ma trận giá trị của kênh theo đơn vị hiển thị


# >>> [TV2] CN2 – Phân tích kênh màu | [B] Tách kênh
# >>> Mô tả: Đổi ảnh sang không gian đích (gọi TV1) rồi cắt thành danh sách ChannelData.
# >>> Được gọi bởi: MainWindow.update_channels
def decompose(img_rgb: np.ndarray, space: str) -> tuple[np.ndarray, list[ChannelData]]:
    """
    Chuyển ảnh sang mô hình ``space`` rồi tách thành danh sách kênh.

    Trả về (dữ liệu gốc sau chuyển đổi, danh sách ChannelData).
    """
    data = convert_from_rgb(img_rgb, space)
    channels = [
        ChannelData(info, data[..., i] * info.scale)
        for i, info in enumerate(CHANNELS[space])
    ]
    return data, channels


# >>> [TV2] CN2 – Phân tích kênh màu | [A] Ngưỡng 'pixel có màu'
# >>> Mô tả: Mặt nạ các pixel đủ bão hòa & đủ sáng.
# >>> Được gọi bởi: compute_stats, histogram, generate_comments
def chromatic_mask(hsv: np.ndarray) -> np.ndarray:
    """Mặt nạ các pixel có màu rõ ràng (đủ bão hòa và đủ sáng)."""
    return (hsv[..., 1] >= CHROMA_S_MIN) & (hsv[..., 2] >= CHROMA_V_MIN)


# ---------------------------------------------------------------------------
# Tạo ảnh hiển thị cho kênh
# ---------------------------------------------------------------------------
# >>> [TV2] CN2 – Phân tích kênh màu | [C] Ảnh hiển thị kênh
# >>> Mô tả: Mức xám hoặc giả màu theo ý nghĩa kênh (R/G/B giữ màu kênh, C/M/Y mô phỏng mực in, H tô sắc thuần).
# >>> Được gọi bởi: MainWindow.update_channels
def channel_to_image(channel: ChannelData, use_colormap: bool) -> np.ndarray:
    """
    Tạo ảnh uint8 để hiển thị một kênh.

    * Chế độ mức xám  : giá trị kênh càng lớn -> pixel càng sáng.
    * Chế độ giả màu  : tô màu theo ý nghĩa vật lý của kênh để dễ hình dung
        - R/G/B : chỉ giữ lại thành phần màu tương ứng
        - C/M/Y/K : mô phỏng lớp mực in trên giấy trắng
        - H : tô màu sắc thuần (S = V = 100 %)
        - S, V : bảng màu 'viridis' / 'magma' của Matplotlib
    """
    key = channel.info.key
    norm = np.clip(channel.values / channel.info.max_value, 0.0, 1.0)

    if not use_colormap:
        gray = np.round(norm * 255).astype(np.uint8)
        return np.dstack([gray, gray, gray])

    zeros = np.zeros_like(norm)
    ones = np.ones_like(norm)
    if key == "R":
        rgb = np.dstack([norm, zeros, zeros])
    elif key == "G":
        rgb = np.dstack([zeros, norm, zeros])
    elif key == "B":
        rgb = np.dstack([zeros, zeros, norm])
    elif key == "C":   # mực Cyan hấp thụ ánh sáng đỏ
        rgb = np.dstack([1 - norm, ones, ones])
    elif key == "M":   # mực Magenta hấp thụ ánh sáng lục
        rgb = np.dstack([ones, 1 - norm, ones])
    elif key == "Y":   # mực Yellow hấp thụ ánh sáng lam
        rgb = np.dstack([ones, ones, 1 - norm])
    elif key == "K":
        rgb = np.dstack([1 - norm, 1 - norm, 1 - norm])
    elif key == "H":
        rgb = hsv_to_rgb(np.dstack([channel.values, ones, ones]))
    elif key == "S":
        rgb = colormaps["viridis"](norm)[..., :3]
    else:  # "V"
        rgb = colormaps["magma"](norm)[..., :3]
    return np.clip(np.round(rgb * 255), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Thống kê
# ---------------------------------------------------------------------------
# >>> [TV2] CN2 – Phân tích kênh màu | [D] Thống kê
# >>> Mô tả: Mean/Std vòng tròn cho Hue (0° và 360° là cùng một màu nên không dùng trung bình thường).
# >>> Được gọi bởi: compute_stats
def _circular_stats(hue_deg: np.ndarray) -> tuple[float, float]:
    """Trung bình và độ lệch chuẩn theo thống kê vòng tròn cho kênh Hue (đơn vị độ)."""
    rad = np.deg2rad(hue_deg)
    s, c = np.sin(rad).mean(), np.cos(rad).mean()
    mean = np.rad2deg(np.arctan2(s, c)) % 360
    r = np.clip(np.hypot(s, c), 1e-12, 1.0)
    std = np.rad2deg(np.sqrt(-2.0 * np.log(r)))
    return float(mean), float(std)


# >>> [TV2] CN2 – Phân tích kênh màu | [D] Thống kê
# >>> Mô tả: Mean/Std/Min/Max/Median cho mỗi kênh; riêng H dùng thống kê vòng tròn.
# >>> Được gọi bởi: MainWindow.update_channels, _fill_stats_table
def compute_stats(channels: list[ChannelData], hsv: np.ndarray | None = None) -> list[dict]:
    """
    Tính Mean, Std, Min, Max, Median cho mỗi kênh.
    Riêng kênh Hue: dùng thống kê vòng tròn và chỉ xét các pixel có màu.
    """
    stats = []
    for ch in channels:
        v = ch.values
        if ch.info.key == "H" and hsv is not None:
            sel = v[chromatic_mask(hsv)]
            if sel.size == 0:
                sel = v.ravel()
            mean, std = _circular_stats(sel)
            stats.append({"key": "H", "mean": mean, "std": std,
                          "min": float(sel.min()), "max": float(sel.max()),
                          "median": float(np.median(sel))})
        else:
            stats.append({"key": ch.info.key, "mean": float(v.mean()), "std": float(v.std()),
                          "min": float(v.min()), "max": float(v.max()),
                          "median": float(np.median(v))})
    return stats


# >>> [TV2] CN2 – Phân tích kênh màu | [D] Histogram
# >>> Mô tả: Tần suất theo % số pixel (256 bin cho RGB, 101 bin cho %, 180 bin cho H).
# >>> Được gọi bởi: MainWindow._plot_histograms
def histogram(channel: ChannelData, hsv: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Tính Histogram của một kênh. Trả về (tâm các bin, tần suất tính theo %).
    Kênh Hue bỏ qua các pixel xám (S, V thấp) vì Hue của chúng không có ý nghĩa.
    """
    info = channel.info
    values = channel.values
    if info.key == "H" and hsv is not None:
        values = values[chromatic_mask(hsv)]
        bins = 180
    elif info.max_value == 255:
        bins = 256
    else:
        bins = 101
    counts, edges = np.histogram(values, bins=bins, range=(0, info.max_value))
    total = max(values.size, 1)
    centers = (edges[:-1] + edges[1:]) / 2
    return centers, counts / total * 100.0


# ---------------------------------------------------------------------------
# Nhận xét tự động
# ---------------------------------------------------------------------------
# >>> [TV2] CN2 – Phân tích kênh màu | [E] Nhận xét tự động
# >>> Mô tả: Bảng góc Hue -> tên màu tiếng Việt.
# >>> Được gọi bởi: hue_to_name
HUE_NAMES = [  # (cận trên, tên màu)
    (15, "Đỏ"), (40, "Cam"), (70, "Vàng"), (160, "Xanh lá"), (200, "Lục lam (Cyan)"),
    (260, "Xanh dương"), (300, "Tím"), (345, "Hồng / Đỏ tươi"), (360, "Đỏ"),
]


# >>> [TV2] CN2 – Phân tích kênh màu | [E] Nhận xét tự động
# >>> Mô tả: Đổi góc Hue sang tên màu gần đúng.
# >>> Được gọi bởi: generate_comments, MainWindow.show_pixel_info
def hue_to_name(hue_deg: float) -> str:
    """Đổi góc Hue sang tên màu gần đúng."""
    for upper, name in HUE_NAMES:
        if hue_deg < upper:
            return name
    return "Đỏ"


# >>> [TV2] CN2 – Phân tích kênh màu | [E] Nhận xét tự động
# >>> Mô tả: Phân mức thấp/trung bình/cao theo 2 ngưỡng.
# >>> Được gọi bởi: generate_comments
def _level(value: float, low: float, high: float, words=("thấp", "trung bình", "cao")) -> str:
    return words[0] if value < low else (words[2] if value > high else words[1])


# >>> [TV2] CN2 – Phân tích kênh màu | [E] Nhận xét tự động
# >>> Mô tả: Sinh HTML nhận xét riêng cho RGB / CMY-CMYK / HSV dựa trên số liệu thật của ảnh.
# >>> Được gọi bởi: MainWindow.update_channels
def generate_comments(space: str, img_rgb: np.ndarray, channels: list[ChannelData],
                      stats: list[dict], hsv: np.ndarray) -> str:
    """Sinh đoạn nhận xét (HTML) dựa trên thống kê thực tế của ảnh."""
    lines: list[str] = []

    if space == "RGB":
        means = {s["key"]: s["mean"] for s in stats}
        dominant = max(means, key=means.get)
        flat = [ch.values.ravel()[::7] for ch in channels]  # lấy mẫu thưa cho nhanh
        corr = np.corrcoef(flat)
        avg_corr = (corr[0, 1] + corr[0, 2] + corr[1, 2]) / 3
        brightness = np.mean(list(means.values()))
        lines.append(f"Kênh có giá trị trung bình lớn nhất là <b>{dominant}</b> "
                     f"({means[dominant]:.1f}) → tông màu tổng thể nghiêng về kênh này.")
        lines.append(f"Độ sáng trung bình của ảnh ở mức <b>{_level(brightness, 85, 170)}</b> "
                     f"({brightness:.1f}/255).")
        lines.append(f"Hệ số tương quan trung bình giữa 3 kênh R-G-B là <b>{avg_corr:.2f}</b>. "
                     + ("Tương quan cao chứng tỏ <b>độ sáng chi phối cả 3 kênh</b>: khi ánh sáng thay đổi, "
                        "R, G, B cùng tăng/giảm → khó phân đoạn màu chỉ bằng RGB."
                        if avg_corr > 0.6 else
                        "Tương quan thấp → các kênh mang thông tin màu khá độc lập."))
    elif space in ("CMY", "CMYK"):
        means = {s["key"]: s["mean"] for s in stats}
        cmy_keys = ["C", "M", "Y"]
        dominant = max(cmy_keys, key=lambda k: means[k])
        lines.append(f"Lượng mực trung bình: C = {means['C']:.1f}%, M = {means['M']:.1f}%, "
                     f"Y = {means['Y']:.1f}%. Mực <b>{dominant}</b> được dùng nhiều nhất.")
        if space == "CMY":
            lines.append("CMY là ảnh âm bản của RGB (C = 1 − R ...): vùng sáng trên ảnh gốc "
                         "tương ứng lượng mực thấp, vùng tối cần nhiều mực ở cả 3 kênh.")
        else:
            k = channels[3].values
            dark_ratio = float((k > 50).mean() * 100)
            lines.append(f"Kênh <b>K</b> trung bình {means['K']:.1f}%, chỉ {dark_ratio:.1f}% pixel có K > 50%. "
                         "Kênh K tập trung ở vùng tối, bóng đổ và đường viền.")
            lines.append("Tách thành phần đen sang K làm giảm lượng mực C, M, Y ở vùng tối "
                         "→ tiết kiệm mực và cho màu đen sâu hơn khi in.")
    else:  # HSV
        h, s, v = channels[0].values, channels[1].values, channels[2].values
        chroma = chromatic_mask(hsv)
        chroma_ratio = float(chroma.mean() * 100)
        if chroma.any():
            counts, edges = np.histogram(h[chroma], bins=36, range=(0, 360))
            top = np.argsort(counts)[::-1][:3]
            parts = []
            for idx in top:
                if counts[idx] == 0:
                    continue
                center = (edges[idx] + edges[idx + 1]) / 2
                parts.append(f"{hue_to_name(center)} (~{center:.0f}°, "
                             f"{counts[idx] / chroma.sum() * 100:.1f}%)")
            lines.append("Các sắc màu chủ đạo (đỉnh Histogram kênh H): <b>" + "; ".join(parts) + "</b>.")
        lines.append(f"{chroma_ratio:.1f}% pixel có màu rõ ràng (S ≥ {CHROMA_S_MIN * 100:.0f}%, "
                     f"V ≥ {CHROMA_V_MIN * 100:.0f}%); phần còn lại là vùng xám/đen/trắng.")
        lines.append(f"Độ bão hòa trung bình {s.mean():.1f}% → màu sắc "
                     f"<b>{_level(s.mean(), 25, 55, ('nhạt', 'vừa phải', 'rực rỡ'))}</b>; "
                     f"độ sáng trung bình {v.mean():.1f}% → ảnh "
                     f"<b>{_level(v.mean(), 35, 70, ('tối', 'sáng vừa', 'sáng'))}</b>.")
        lines.append("Kênh H tách biệt thông tin màu khỏi độ sáng (V), vì vậy phân đoạn theo H "
                     "ít bị ảnh hưởng bởi bóng đổ hơn so với RGB.")

    return "<ul style='margin-left:-20px'>" + "".join(f"<li>{t}</li>" for t in lines) + "</ul>"

