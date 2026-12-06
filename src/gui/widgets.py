# ############################################################################
# PHÂN CÔNG: TV2 (Hạ tầng giao diện + Histogram)
# ImageLabel: khung ảnh dùng ở mọi trang (CN1, CN2, CN3, CN4). MplCanvas: khung biểu đồ Matplotlib
# (Histogram ở CN2, biểu đồ so sánh IoU ở CN4).
# ############################################################################
"""
widgets.py
==========
Các widget tùy biến dùng trong giao diện:

* ``ImageLabel`` – QLabel hiển thị ảnh NumPy, tự co giãn theo khung (giữ tỷ lệ)
  và phát tín hiệu tọa độ điểm ảnh khi rê/nhấp chuột. Widget này được
  "promote" trực tiếp trong file ``ui/main_window.ui``.
* ``MplCanvas``  – khung vẽ Matplotlib nhúng vào PyQt.
"""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import QPoint, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QLabel, QSizePolicy


# >>> [TV2] Hạ tầng GUI | Hiển thị ảnh
# >>> Mô tả: NumPy -> QPixmap (RGB888 hoặc Grayscale8).
# >>> Được gọi bởi: ImageLabel.set_image
def numpy_to_qpixmap(img: np.ndarray) -> QPixmap:
    """Chuyển ảnh NumPy (RGB uint8 hoặc ảnh xám uint8/bool) sang QPixmap."""
    if img.dtype == bool:
        img = img.astype(np.uint8) * 255
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    if img.ndim == 2:
        qimg = QImage(img.data, w, h, w, QImage.Format.Format_Grayscale8)
    else:
        qimg = QImage(img.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())  # copy() để QImage sở hữu vùng nhớ riêng


# >>> [TV2] Hạ tầng GUI | Khung ảnh (CN1-CN4)
# >>> Mô tả: QLabel tự co giãn giữ tỷ lệ, phát tín hiệu tọa độ pixel khi rê/nhấp chuột. Được 'promote' trong ui/main_window.ui.
# >>> Được gọi bởi: mọi trang
class ImageLabel(QLabel):
    """QLabel hiển thị ảnh tự co giãn, hỗ trợ tra cứu tọa độ điểm ảnh."""

    pixelHovered = pyqtSignal(int, int)   # (x, y) trên ảnh gốc khi rê chuột
    pixelClicked = pyqtSignal(int, int)   # (x, y) trên ảnh gốc khi nhấp chuột
    PLACEHOLDER = "Chưa có ảnh"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap: QPixmap | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(110, 80)
        # Expanding + stretch=1 để khung ảnh chiếm toàn bộ diện tích còn lại trong thẻ (card);
        # ghi đè sizeHint() cố định để tránh vòng lặp co giãn do QLabel trả về kích thước pixmap.
        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        policy.setHorizontalStretch(1)
        policy.setVerticalStretch(1)
        self.setSizePolicy(policy)
        self.setMouseTracking(True)
        self.setText(self.PLACEHOLDER)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(160, 120)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(110, 80)

    # ----- Hiển thị ảnh -------------------------------------------------
    # >>> [TV2] Hạ tầng GUI | Hiển thị ảnh
    # >>> Mô tả: Đặt ảnh NumPy lên khung (None = xóa).
    # >>> Được gọi bởi: MainWindow.update_*
    def set_image(self, img: np.ndarray | None) -> None:
        """Đặt ảnh NumPy cần hiển thị (None để xóa)."""
        if img is None:
            self._pixmap = None
            self.clear()
            self.setText(self.PLACEHOLDER)
            return
        self._pixmap = numpy_to_qpixmap(img)
        self._refresh()

    def has_image(self) -> bool:
        return self._pixmap is not None

    # >>> [TV2] Hạ tầng GUI | Hiển thị ảnh
    # >>> Mô tả: Co giãn pixmap vừa khung mỗi khi đổi kích thước.
    # >>> Được gọi bởi: set_image, resizeEvent
    def _refresh(self) -> None:
        if self._pixmap is None:
            return
        target = self.contentsRect().size()
        if target.width() < 2 or target.height() < 2:
            return
        scaled = self._pixmap.scaled(target, Qt.AspectRatioMode.KeepAspectRatio,
                                     Qt.TransformationMode.SmoothTransformation)
        super().setPixmap(scaled)

    def resizeEvent(self, event):  # noqa: N802 (tên hàm theo Qt)
        super().resizeEvent(event)
        self._refresh()

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        self._refresh()

    # ----- Chuyển tọa độ chuột -> tọa độ ảnh -----------------------------
    # >>> [TV2] Hạ tầng GUI | Tọa độ chuột
    # >>> Mô tả: Đổi tọa độ chuột trên khung -> tọa độ pixel ảnh gốc (bù phần viền do KeepAspectRatio).
    # >>> Được gọi bởi: mouseMoveEvent, mousePressEvent
    def _to_image_coords(self, pos: QPoint) -> tuple[int, int] | None:
        shown = self.pixmap()
        if self._pixmap is None or shown is None or shown.isNull():
            return None
        rect = self.contentsRect()
        off_x = rect.x() + (rect.width() - shown.width()) / 2
        off_y = rect.y() + (rect.height() - shown.height()) / 2
        x = (pos.x() - off_x) * self._pixmap.width() / shown.width()
        y = (pos.y() - off_y) * self._pixmap.height() / shown.height()
        if 0 <= x < self._pixmap.width() and 0 <= y < self._pixmap.height():
            return int(x), int(y)
        return None

    # >>> [TV2] CN1 | Tra cứu pixel
    # >>> Mô tả: Phát pixelHovered(x,y) -> MainWindow.show_pixel_info.
    def mouseMoveEvent(self, event):  # noqa: N802
        coords = self._to_image_coords(event.position().toPoint())
        if coords:
            self.pixelHovered.emit(*coords)
        super().mouseMoveEvent(event)

    # >>> [TV2] CN3 | Click chọn màu
    # >>> Mô tả: Phát pixelClicked(x,y) -> MainWindow.pick_color_from_image.
    def mousePressEvent(self, event):  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            coords = self._to_image_coords(event.position().toPoint())
            if coords:
                self.pixelClicked.emit(*coords)
        super().mousePressEvent(event)


# >>> [TV2] CN2 + CN4 | Biểu đồ
# >>> Mô tả: Khung Matplotlib nhúng PyQt: Histogram (CN2) và biểu đồ cột IoU (CN4).
# >>> Được gọi bởi: MainWindow._setup_widgets
class MplCanvas(FigureCanvasQTAgg):
    """Khung vẽ Matplotlib có thể đặt vào bất kỳ layout PyQt nào."""

    def __init__(self, parent=None, width=6, height=3, dpi=100):
        self.figure = Figure(figsize=(width, height), dpi=dpi, facecolor="#ffffff")
        super().__init__(self.figure)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(160)

    def show_message(self, text: str) -> None:
        """Xóa biểu đồ và hiển thị một dòng thông báo ở giữa."""
        self.figure.clear()
        self.figure.text(0.5, 0.5, text, ha="center", va="center", color="#64748b", fontsize=11)
        self.draw_idle()

