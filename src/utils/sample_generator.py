# ############################################################################
# PHÂN CÔNG: TV1 (Dữ liệu đầu vào). Xây dựng bộ ảnh thực tế (Real-world Dataset)
# từ ảnh chụp chuẩn của OpenCV (smarties, fruits, messi5, baboon) + ground truth
# cho CN3 và CN4; đồng thời giữ hàm sinh bộ ảnh mô phỏng hình học ở dataset_mo_phong/.
# Được gọi ở: MainWindow._ensure_dataset và regenerate_samples (menu Tệp).
# ############################################################################
"""
sample_generator.py
===================
Tạo bộ ảnh thực tế (Real-World Dataset) kèm mặt nạ chuẩn (ground truth) trong
``dataset/`` từ các ảnh chụp kinh điển của OpenCV (lưu sẵn trong ``src/utils/assets/``):

    01_keo_smarties_du_sang   – Ảnh chụp thực tế các viên kẹo Smarties (Đỏ, Xanh lá,
                                Xanh dương, Vàng, Cam) đủ sáng, có phản quang 3D.
    02_keo_smarties_bong_do   – Cùng ảnh chụp kẹo Smarties nhưng có bóng râm che một nửa bàn.
    03_trai_cay_tuoi_du_sang  – Ảnh chụp thực tế đĩa trái cây tươi (Cam, Chanh vàng,
                                Chanh xanh, Chuối, Kiwi, Bắp cải tím/đỏ, Đĩa xanh).
    04_trai_cay_bong_ram      – Cùng ảnh đĩa trái cây dưới bóng râm & ánh đèn ấm.
    05_cau_thu_bong_da        – Ảnh chụp thực tế cầu thủ bóng đá trên sân cỏ (Áo Đỏ-Xanh,
                                Cỏ Xanh lá, Bóng Vàng, Giày/Huy hiệu Cam).
    06_khi_mandrill_tu_nhien  – Ảnh chụp thực tế khỉ Mandrill kinh điển trong Xử lý ảnh
                                (Mũi Đỏ, Má Xanh dương, Mắt Cam, Lông Vàng-Lục).

Ngoài ra còn có hàm ``generate_synthetic_dataset`` tạo bộ ảnh hình học mô phỏng
trong ``dataset_mo_phong/`` nếu người dùng muốn đối chiếu thêm.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.core.color_conversions import hsv_to_rgb, rgb_to_hsv, to_float, to_uint8  # noqa: E402
from src.utils.image_io import GT_FOLDER_NAME, read_image, save_image  # noqa: E402

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
HEIGHT, WIDTH = 360, 480
BACKGROUND = np.array([200, 195, 185], dtype=np.float64)

# >>> [TV1] Dữ liệu mẫu
# >>> Mô tả: Màu gốc của các vật thể trong ảnh mẫu.
# >>> Được gọi bởi: _base_scene
COLORS = {
    "red": (215, 35, 40),
    "green": (50, 170, 70),
    "blue": (40, 90, 200),
    "yellow": (240, 210, 40),
    "orange": (245, 140, 30),
}

# >>> [TV1] Dữ liệu mẫu
# >>> Mô tả: Bố cục 6 vật thể (hình tròn/chữ nhật/elip/đa giác).
# >>> Được gọi bởi: _base_scene
OBJECTS = [
    ("red", "circle", ((100, 105), 55)),
    ("green", "rect", ((195, 45), (300, 160))),
    ("blue", "poly", [(370, 35), (455, 165), (325, 170)]),
    ("yellow", "ellipse", ((115, 265), (75, 45))),
    ("orange", "circle", ((255, 265), 50)),
    ("red", "rect", ((345, 225), (445, 320))),
]

SCENE_DESCRIPTIONS = {
    "01_keo_smarties_du_sang": "Ảnh thực tế kẹo Smarties (5 màu) – ánh sáng chuẩn, có phản quang",
    "02_keo_smarties_bong_do": "Ảnh thực tế kẹo Smarties – có bóng râm che một nửa bàn",
    "03_trai_cay_tuoi_du_sang": "Ảnh thực tế đĩa trái cây tươi (Cam, Chanh, Chuối, Kiwi) – đủ sáng",
    "04_trai_cay_bong_ram": "Ảnh thực tế đĩa trái cây – bóng râm & ánh sáng vàng không đều",
    "05_cau_thu_bong_da": "Ảnh thực tế cầu thủ trên sân cỏ (Áo Đỏ-Xanh, Cỏ Xanh, Bóng Vàng)",
    "06_khi_mandrill_tu_nhien": "Ảnh thực tế khỉ Mandrill chuẩn Xử lý ảnh (Mũi Đỏ, Má Xanh, Mắt Cam)",
}


# ---------------------------------------------------------------------------
# Xử lý & trích xuất Ground Truth trên bộ ảnh chụp thực tế
# ---------------------------------------------------------------------------
def _smooth_mask(mask: np.ndarray, k_open: int = 5, k_close: int = 11, min_area: int = 80) -> np.ndarray:
    """Làm mịn mặt nạ đối tượng thực: mở (bỏ nhiễu) -> đóng (lấp vùng chói) -> lọc diện tích."""
    m = mask.astype(np.uint8) * 255
    if k_open > 1:
        ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ko)
    if k_close > 1:
        kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kc)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros_like(mask, dtype=bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out |= labels == i
    return out


def _fill_convex_objects(mask: np.ndarray, min_area: int = 180) -> np.ndarray:
    """Lấp đầy vết phản quang trắng bên trong từng viên kẹo tròn bằng bao lồi (Convex Hull)."""
    m = _smooth_mask(mask, k_open=5, k_close=9, min_area=min_area).astype(np.uint8) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            hull = cv2.convexHull(cnt)
            cv2.drawContours(out, [hull], -1, 255, -1)
    return out > 0


def _prepare_smarties() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Đọc ảnh thực tế ``smarties.png``, chuyển 2 viên kẹo nâu sẫm sang màu Vàng tự nhiên
    (giữ nguyên độ nổi 3D và phản quang) để ảnh có đủ 5 màu: Đỏ, Xanh lá, Xanh dương, Vàng, Cam.
    """
    img = read_image(ASSETS_DIR / "smarties.png")
    hsv = rgb_to_hsv(to_float(img))
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    # Hai viên kẹo nâu sẫm có độ sáng thấp (V < 0.42) trên nền trắng
    brown_raw = (v > 0.05) & (v < 0.42) & (s > 0.12)
    yellow_mask = _fill_convex_objects(brown_raw, min_area=250)

    # Làm mềm biên (feather) để chuyển sắc sang màu Vàng mịn màng tự nhiên như chụp thật
    alpha = cv2.GaussianBlur(yellow_mask.astype(np.float64), (5, 5), 1.2)[..., None]
    luma = img.astype(np.float64).mean(axis=-1) / 255.0
    # Giữ nguyên độ nổi 3D và vết phản quang trắng trên mặt viên kẹo
    shade = np.clip((luma - 0.10) / 0.28, 0.0, 1.0)
    highlight = np.clip((luma - 0.32) / 0.25, 0.0, 1.0)
    yellow_rgb = (
        np.array([248.0, 215.0, 25.0]) * (0.72 + 0.28 * shade[..., None]) * (1.0 - highlight[..., None])
        + 250.0 * highlight[..., None]
    )
    img_5colors = np.clip(np.round(img.astype(np.float64) * (1.0 - alpha) + yellow_rgb * alpha), 0, 255).astype(
        np.uint8
    )

    # Trích xuất mặt nạ Ground Truth chuẩn (bao gồm cả vết phản quang và viền tối của viên kẹo)
    hsv2 = rgb_to_hsv(to_float(img_5colors))
    h2, s2, v2 = hsv2[..., 0], hsv2[..., 1] * 100.0, hsv2[..., 2] * 100.0
    labels = {
        "red": _fill_convex_objects(((h2 >= 338) | (h2 <= 14)) & (s2 >= 40) & (v2 >= 20), 220),
        "green": _fill_convex_objects((h2 >= 75) & (h2 <= 160) & (s2 >= 35) & (v2 >= 20), 220),
        "blue": _fill_convex_objects((h2 >= 195) & (h2 <= 260) & (s2 >= 40) & (v2 >= 20), 220),
        "yellow": yellow_mask,
        "orange": _fill_convex_objects((h2 >= 15) & (h2 <= 40) & (s2 >= 45) & (v2 >= 25), 220),
    }
    return img_5colors, labels


def _extract_photo_gt(img_rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Trích xuất mặt nạ Ground Truth mượt cho các vùng màu thực tế trên ảnh chụp đủ sáng."""
    hsv = rgb_to_hsv(to_float(img_rgb))
    h, s, v = hsv[..., 0], hsv[..., 1] * 100.0, hsv[..., 2] * 100.0
    raw = {
        "red": ((h >= 336) | (h <= 15)) & (s >= 35) & (v >= 16),
        "green": (h >= 72) & (h <= 165) & (s >= 30) & (v >= 15),
        "blue": (h >= 192) & (h <= 265) & (s >= 35) & (v >= 15),
        "yellow": (h >= 42) & (h <= 71) & (s >= 36) & (v >= 22),
        "orange": (h >= 16) & (h <= 41) & (s >= 42) & (v >= 22),
    }
    return {k: _smooth_mask(m, k_open=3, k_close=9, min_area=60) for k, m in raw.items()}


def _apply_shadow(img_rgb: np.ndarray, min_light: float = 0.38, warm: bool = False) -> np.ndarray:
    """Mô phỏng bóng râm thực tế đổ chéo qua ảnh chụp (và ánh đèn ấm nếu warm=True)."""
    h, w = img_rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    light = np.ones((h, w), dtype=np.float64)
    # Bóng râm chéo che nửa bên trái và góc dưới phải
    light[xx < w * 0.42 + 0.28 * (yy - h * 0.5)] = min_light
    light[((xx - w * 0.78) / (w * 0.24)) ** 2 + ((yy - h * 0.76) / (h * 0.24)) ** 2 < 1.0] = min_light + 0.05
    light = cv2.GaussianBlur(light, (45, 45), 0)
    out = img_rgb.astype(np.float64) * light[..., None]
    if warm:
        out = out * np.array([1.0, 0.90, 0.74])
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _build_real_scenes() -> list[tuple[str, np.ndarray, dict[str, np.ndarray]]]:
    """Tạo 6 cảnh ảnh chụp thực tế kèm Ground Truth chuẩn."""
    scenes: list[tuple[str, np.ndarray, dict[str, np.ndarray]]] = []

    # 1 & 2: Kẹo Smarties thực tế (đủ sáng & bóng đổ)
    smarties_img, smarties_gt = _prepare_smarties()
    scenes.append(("01_keo_smarties_du_sang", smarties_img, smarties_gt))
    scenes.append(("02_keo_smarties_bong_do", _apply_shadow(smarties_img, 0.38, warm=False), smarties_gt))

    # 3 & 4: Đĩa trái cây tươi thực tế (đủ sáng & bóng râm ấm)
    fruits_img = read_image(ASSETS_DIR / "fruits.jpg")
    fruits_gt = _extract_photo_gt(fruits_img)
    scenes.append(("03_trai_cay_tuoi_du_sang", fruits_img, fruits_gt))
    scenes.append(("04_trai_cay_bong_ram", _apply_shadow(fruits_img, 0.42, warm=True), fruits_gt))

    # 5: Cầu thủ bóng đá trên sân cỏ
    messi_img = read_image(ASSETS_DIR / "messi5.jpg")
    messi_gt = _extract_photo_gt(messi_img)
    scenes.append(("05_cau_thu_bong_da", messi_img, messi_gt))

    # 6: Khỉ Mandrill tự nhiên
    baboon_img = read_image(ASSETS_DIR / "baboon.jpg")
    baboon_gt = _extract_photo_gt(baboon_img)
    scenes.append(("06_khi_mandrill_tu_nhien", baboon_img, baboon_gt))

    return scenes


# ---------------------------------------------------------------------------
# Dựng cảnh hình học mô phỏng (dự phòng cho dataset_mo_phong/)
# ---------------------------------------------------------------------------
# >>> [TV1] Dữ liệu mẫu | Dựng cảnh
# >>> Mô tả: Vẽ 1 hình đặc và trả mask bool (cũng là ground truth).
# >>> Được gọi bởi: _base_scene
def _draw_mask(kind: str, params) -> np.ndarray:
    """Vẽ một hình (đặc) và trả về mặt nạ bool."""
    m = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    if kind == "circle":
        cv2.circle(m, params[0], params[1], 255, -1)
    elif kind == "rect":
        cv2.rectangle(m, params[0], params[1], 255, -1)
    elif kind == "ellipse":
        cv2.ellipse(m, params[0], params[1], 0, 0, 360, 255, -1)
    elif kind == "poly":
        cv2.fillPoly(m, [np.array(params, dtype=np.int32)], 255)
    return m > 0


# >>> [TV1] Dữ liệu mẫu | Dựng cảnh
# >>> Mô tả: Đổ bóng tự nhiên bên trong vật thể.
# >>> Được gọi bởi: _base_scene
def _object_shading(kind: str, params, mask: np.ndarray, yy, xx) -> np.ndarray:
    """Tạo độ sáng tối tự nhiên bên trong vật thể (hình cầu: tối dần ra mép)."""
    if kind == "circle":
        (cx, cy), r = params
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
        return 1.0 - 0.18 * np.clip(d, 0, 1) ** 2
    ys, xs = np.nonzero(mask)
    t = ((xx - xs.min()) + (yy - ys.min())) / max(1, (xs.max() - xs.min()) + (ys.max() - ys.min()))
    return 1.0 - 0.15 * np.clip(t, 0, 1)


# >>> [TV1] Dữ liệu mẫu | Dựng cảnh
# >>> Mô tả: Dựng cảnh gốc + mặt nạ chuẩn từng màu.
# >>> Được gọi bởi: các hàm _scene_*
def _base_scene() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Dựng cảnh gốc (float RGB 0-255) và mặt nạ chuẩn cho từng màu."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    img = BACKGROUND[None, None, :] * (0.95 + 0.05 * xx / WIDTH)[..., None]
    labels = {key: np.zeros((HEIGHT, WIDTH), dtype=bool) for key in COLORS}
    for key, kind, params in OBJECTS:
        mask = _draw_mask(kind, params)
        shade = _object_shading(kind, params, mask, yy, xx)
        img[mask] = np.array(COLORS[key], dtype=np.float64) * shade[mask][:, None]
        labels[key] |= mask
    return img, labels


# >>> [TV1] Dữ liệu mẫu | Dựng cảnh
# >>> Mô tả: Thêm nhiễu cảm biến, về uint8.
# >>> Được gọi bởi: các hàm _scene_*
def _finish(img: np.ndarray, rng: np.random.Generator, noise_sigma: float = 4.0) -> np.ndarray:
    """Thêm nhiễu cảm biến và chuyển về uint8."""
    img = img + rng.normal(0, noise_sigma, img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


# >>> [TV1] Dữ liệu mẫu | Điều kiện sáng
# >>> Mô tả: Ảnh 01: ánh sáng đều (lý tưởng).
# >>> Được gọi bởi: SCENES
def _scene_uniform(rng):
    img, labels = _base_scene()
    return _finish(img, rng), labels


# >>> [TV1] Dữ liệu mẫu | Điều kiện sáng
# >>> Mô tả: Ảnh 02: bóng đổ – RGB dễ mất vùng tối, HSV giữ nguyên Hue.
# >>> Được gọi bởi: SCENES
def _scene_shadow(rng):
    img, labels = _base_scene()
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    light = np.ones((HEIGHT, WIDTH))
    light[xx < 120 + 0.35 * (yy - 180)] = 0.40
    light[((xx - 410) / 85) ** 2 + ((yy - 300) / 70) ** 2 < 1] = 0.45
    light = cv2.GaussianBlur(light, (31, 31), 0)
    return _finish(img * light[..., None], rng), labels


# >>> [TV1] Dữ liệu mẫu | Điều kiện sáng
# >>> Mô tả: Ảnh 03: dư sáng + vệt chói.
# >>> Được gọi bởi: SCENES
def _scene_bright(rng):
    img, labels = _base_scene()
    img = img * 1.2 + 60
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    for cx, cy, r in [(85, 85, 18), (230, 75, 22), (395, 110, 15), (240, 250, 16), (380, 250, 20)]:
        glare = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2))
        img = img + glare[..., None] * 160
    return _finish(img, rng), labels


# >>> [TV1] Dữ liệu mẫu | Điều kiện sáng
# >>> Mô tả: Ảnh 04: nền có vân + hạt nhiễu màu + ánh sáng giảm dần.
# >>> Được gọi bởi: SCENES
def _scene_complex(rng):
    img, labels = _base_scene()
    objects = np.zeros((HEIGHT, WIDTH), dtype=bool)
    for m in labels.values():
        objects |= m
    noise = cv2.GaussianBlur(rng.random((HEIGHT, WIDTH)), (0, 0), 12)
    noise = (noise - noise.min()) / (noise.max() - noise.min())
    tone_a, tone_b = np.array([110, 130, 100.0]), np.array([150, 130, 115.0])
    texture = tone_a * noise[..., None] + tone_b * (1 - noise[..., None])
    img[~objects] = texture[~objects]
    for _ in range(70):
        x, y = int(rng.integers(0, WIDTH)), int(rng.integers(0, HEIGHT))
        color = np.array(list(COLORS.values())[rng.integers(0, len(COLORS))], dtype=np.float64)
        dot = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        cv2.circle(dot, (x, y), int(rng.integers(2, 5)), 255, -1)
        sel = (dot > 0) & ~objects
        img[sel] = color
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    light = 1.1 - 0.55 * (xx / WIDTH + yy / HEIGHT) / 2
    return _finish(img * light[..., None], rng, 6.0), labels


# >>> [TV1] Dữ liệu mẫu | Điều kiện sáng
# >>> Mô tả: Ảnh 05: thiếu sáng + ám vàng.
# >>> Được gọi bởi: SCENES
def _scene_dim_warm(rng):
    img, labels = _base_scene()
    img = img * np.array([1.0, 0.9, 0.75]) * 0.6
    return _finish(img, rng, 3.0), labels


SCENES = {
    "01_anh_sang_deu": _scene_uniform,
    "02_bong_do": _scene_shadow,
    "03_chieu_sang_manh": _scene_bright,
    "04_nen_phuc_tap": _scene_complex,
    "05_anh_sang_yeu_am": _scene_dim_warm,
}


# ---------------------------------------------------------------------------
# API công khai
# ---------------------------------------------------------------------------
# >>> [TV1] Dữ liệu mẫu | API công khai
# >>> Mô tả: Ghi bộ ảnh thực tế (hoặc mô phỏng nếu thiếu assets) + ground truth vào dataset/.
# >>> Được gọi bởi: MainWindow._ensure_dataset, regenerate_samples
def generate_dataset(out_dir: str | Path, overwrite: bool = False, seed: int = 2026) -> list[Path]:
    """
    Sinh bộ ảnh thực tế vào ``out_dir`` cùng thư mục ``ground_truth``.
    Nếu ``overwrite=True`` sẽ xóa các ảnh cũ trong ``out_dir`` và tạo lại bộ ảnh thực tế chuẩn.
    """
    out_dir = Path(out_dir)
    gt_dir = out_dir / GT_FOLDER_NAME
    gt_dir.mkdir(parents=True, exist_ok=True)

    # Nếu chưa có thư mục assets thì rơi về bộ ảnh hình học mô phỏng
    if not (ASSETS_DIR / "smarties.png").is_file():
        return generate_synthetic_dataset(out_dir, overwrite=overwrite, seed=seed)

    if overwrite:
        for old_png in out_dir.glob("*.png"):
            old_png.unlink(missing_ok=True)
        for old_gt in gt_dir.glob("*.png"):
            old_gt.unlink(missing_ok=True)

    paths: list[Path] = []
    for name, img, labels in _build_real_scenes():
        img_path = out_dir / f"{name}.png"
        if overwrite or not img_path.exists():
            save_image(img_path, img)
            for key, mask in labels.items():
                if mask.any():
                    save_image(gt_dir / f"{name}_{key}.png", mask.astype(np.uint8) * 255)
        paths.append(img_path)

    readme = out_dir / "README.txt"
    if overwrite or not readme.exists():
        lines = ["BỘ ẢNH THỰC TẾ (tạo bởi src/utils/sample_generator.py từ ảnh chuẩn OpenCV)", ""]
        lines += [f"{n}.png : {d}" for n, d in SCENE_DESCRIPTIONS.items()]
        lines += [
            "",
            "Thư mục ground_truth/ chứa mặt nạ chuẩn <tên ảnh>_<màu>.png",
            "(màu: red, green, blue, yellow, orange).",
            "",
            "Ngoài ra dự án còn có sẵn 2 thư mục tập ảnh khác (chọn qua menu Tệp -> Chọn thư mục tập ảnh):",
            "  - dataset_anh_tu_nhien_khac/ : Các ảnh thực tế khác (cam, bướm, nha đam, Lena...)",
            "  - dataset_mo_phong/          : Bộ 5 ảnh hình học mô phỏng dưới 5 điều kiện sáng",
        ]
        readme.write_text("\n".join(lines), encoding="utf-8")
    return paths


def generate_synthetic_dataset(out_dir: str | Path, overwrite: bool = False, seed: int = 2026) -> list[Path]:
    """Sinh bộ 5 ảnh hình học mô phỏng vào ``out_dir`` (ví dụ ``dataset_mo_phong/``)."""
    out_dir = Path(out_dir)
    gt_dir = out_dir / GT_FOLDER_NAME
    gt_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths = []
    for name, builder in SCENES.items():
        img_path = out_dir / f"{name}.png"
        img, labels = builder(rng)
        if overwrite or not img_path.exists():
            save_image(img_path, img)
            for key, mask in labels.items():
                save_image(gt_dir / f"{name}_{key}.png", mask.astype(np.uint8) * 255)
        paths.append(img_path)
    return paths


if __name__ == "__main__":
    import sys

    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "dataset"
    for p in generate_dataset(target, overwrite=True):
        print("Đã tạo ảnh thực tế:", p)
