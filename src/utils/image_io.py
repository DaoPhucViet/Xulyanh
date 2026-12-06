# ############################################################################
# PHÂN CÔNG: TV1 (Dữ liệu đầu vào). Đọc/ghi ảnh Unicode, thu nhỏ ảnh, liệt kê tập ảnh, tìm ground truth.
# Được dùng ở: MainWindow.load_image (mọi chức năng), run_batch (CN4), ground_truth (CN3/CN4).
# ############################################################################
"""
image_io.py
===========
Các hàm đọc/ghi ảnh hỗ trợ đường dẫn có ký tự Unicode (tiếng Việt) trên Windows,
liệt kê tập ảnh và tìm mặt nạ chuẩn (ground truth).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
GT_FOLDER_NAME = "ground_truth"


# >>> [TV1] Dữ liệu đầu vào
# >>> Mô tả: Đọc ảnh -> RGB uint8; dùng np.fromfile+imdecode để hỗ trợ đường dẫn tiếng Việt; xử lý ảnh xám/alpha/16-bit.
# >>> Được gọi bởi: MainWindow.load_image, run_batch
def read_image(path: str | Path) -> np.ndarray:
    """
    Đọc ảnh và trả về mảng RGB uint8.
    Dùng ``np.fromfile + cv2.imdecode`` thay cho ``cv2.imread`` để đọc được
    đường dẫn chứa ký tự tiếng Việt.
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {path}")
    if img.ndim == 2:                       # ảnh xám -> 3 kênh
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:                 # bỏ kênh alpha
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.dtype != np.uint8:               # ảnh 16 bit -> 8 bit
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# >>> [TV1] Dữ liệu đầu vào
# >>> Mô tả: Đọc mặt nạ ground truth -> mảng bool.
# >>> Được gọi bởi: MainWindow.ground_truth
def read_mask(path: str | Path) -> np.ndarray:
    """Đọc ảnh mặt nạ nhị phân, trả về mảng bool."""
    data = np.fromfile(str(path), dtype=np.uint8)
    m = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ValueError(f"Không đọc được mặt nạ: {path}")
    return m > 127


# >>> [TV1] Dữ liệu đầu ra
# >>> Mô tả: Lưu ảnh (hỗ trợ đường dẫn Unicode).
# >>> Được gọi bởi: MainWindow.save_segmentation, sample_generator
def save_image(path: str | Path, img: np.ndarray) -> None:
    """Lưu ảnh RGB (hoặc ảnh xám) ra file, hỗ trợ đường dẫn Unicode."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img
    ok, buf = cv2.imencode(path.suffix or ".png", out)
    if not ok:
        raise ValueError(f"Không ghi được ảnh: {path}")
    buf.tofile(str(path))


# >>> [TV1] Dữ liệu đầu vào
# >>> Mô tả: Thu nhỏ ảnh lớn (giữ tỷ lệ) để thao tác mượt.
# >>> Được gọi bởi: MainWindow.load_image, run_batch
def resize_max(img: np.ndarray, max_dim: int = 1024) -> tuple[np.ndarray, bool]:
    """Thu nhỏ ảnh (giữ tỷ lệ) nếu cạnh lớn nhất vượt ``max_dim``. Trả về (ảnh, có_thu_nhỏ)."""
    h, w = img.shape[:2]
    scale = max_dim / max(h, w)
    if scale >= 1.0:
        return img, False
    new_size = (int(round(w * scale)), int(round(h * scale)))
    return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA), True


# >>> [TV1] Dữ liệu đầu vào
# >>> Mô tả: Liệt kê file ảnh trong thư mục tập ảnh.
# >>> Được gọi bởi: MainWindow.reload_dataset, run_batch
def list_images(folder: str | Path) -> list[Path]:
    """Liệt kê các file ảnh trong thư mục (không đệ quy, bỏ qua thư mục ground_truth)."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


# >>> [TV1] Dữ liệu đầu vào
# >>> Mô tả: Tìm dataset/ground_truth/<tên ảnh>_<màu>.png.
# >>> Được gọi bởi: MainWindow.ground_truth
def find_ground_truth(image_path: str | Path, color_key: str | None) -> Path | None:
    """
    Tìm mặt nạ chuẩn của ảnh cho một màu mục tiêu theo quy ước:
        <thư mục ảnh>/ground_truth/<tên ảnh>_<color_key>.png
    """
    if not image_path or not color_key:
        return None
    image_path = Path(image_path)
    gt = image_path.parent / GT_FOLDER_NAME / f"{image_path.stem}_{color_key}.png"
    return gt if gt.is_file() else None

