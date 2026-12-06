# ############################################################################
# PHÂN CÔNG FILE NÀY (3 người cùng sửa, mỗi người một vùng riêng – xem thẻ '# >>>' trên từng hàm):
#   TV1: trang 1 'Chuyển đổi mô hình màu'  -> update_conversion, _fill_verify_table, show_pixel_info
#   TV2: hạ tầng (khởi tạo, điều hướng, mở ảnh) + trang 2 'Phân tích kênh' -> update_channels, _fill_stats_table, _plot_histograms
#   TV3: trang 3 'Phân đoạn' + trang 4 'So sánh tập ảnh' -> các hàm từ current_rgb_threshold đến export_csv
# Luồng chung: chọn ảnh -> load_image -> mark_all_dirty -> refresh_page(trang hiện tại) -> update_* tương ứng.
# ############################################################################
"""
main_window.py
==============
Lớp điều khiển cửa sổ chính: nạp giao diện từ ``ui/main_window.ui`` và kết nối
các sự kiện (signals/slots) với các thuật toán trong ``src/core``.

Bố cục 4 trang (QStackedWidget), tương ứng 4 yêu cầu của đề tài:
    0. Chuyển đổi mô hình màu
    1. Phân tích kênh màu
    2. Phân đoạn theo ngưỡng màu (RGB vs HSV)
    3. So sánh kết quả phân đoạn trên cùng tập ảnh
"""

from __future__ import annotations

import csv
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PyQt6 import uic
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QFileDialog, QFrame, QHeaderView,
                             QLabel, QMainWindow, QMessageBox, QSizePolicy, QTableWidget, QTableWidgetItem,
                             QTextBrowser, QVBoxLayout)

from src.core import channel_analysis as ca
from src.core import segmentation as seg
from src.core.color_conversions import (compare_hsv_with_opencv, pixel_in_all_spaces,
                                        rgb_to_hsv, round_trip_error, to_float, to_uint8,
                                        hsv_to_rgb)
from src.gui import help_texts as txt
from src.gui.widgets import ImageLabel, MplCanvas
from src.utils.image_io import (find_ground_truth, list_images, read_image, read_mask,
                                resize_max, save_image)
from src.utils.sample_generator import generate_dataset

# Các hằng số cấu hình
MAX_IMAGE_DIM = 1024        # Cạnh lớn nhất khi xử lý tương tác (ảnh lớn hơn sẽ được thu nhỏ)
MAX_BATCH_DIM = 800         # Cạnh lớn nhất khi chạy so sánh hàng loạt
SEG_DEBOUNCE_MS = 60        # Thời gian chờ trước khi cập nhật phân đoạn khi kéo thanh trượt
CONVERT_SPACES = ["CMY", "CMYK", "HSV"]
CHANNEL_SPACES = ["RGB", "CMY", "CMYK", "HSV"]
RGB_KEYS = ["r_min", "r_max", "g_min", "g_max", "b_min", "b_max"]
HSV_KEYS = ["h_min", "h_max", "s_min", "s_max", "v_min", "v_max"]
PAGE_CONVERT, PAGE_CHANNELS, PAGE_SEGMENT, PAGE_COMPARE = range(4)


# >>> [TV2] Hạ tầng GUI
# >>> Mô tả: Lớp điều khiển: nạp ui/main_window.ui bằng uic.loadUi, giữ trạng thái ảnh/HSV/kết quả phân đoạn.
# >>> Được gọi bởi: main.create_app
class MainWindow(QMainWindow):
    """Cửa sổ chính của ứng dụng Color Lab."""

    # >>> [TV2] Hạ tầng GUI | Khởi tạo
    # >>> Mô tả: Nạp .ui, khai báo trạng thái (ảnh, hsv, cờ _dirty từng trang), dựng widget, nối signal, nạp dataset.
    def __init__(self, project_root: Path):
        super().__init__()
        self.root = Path(project_root)
        uic.loadUi(str(self.root / "ui" / "main_window.ui"), self)

        # ----- Trạng thái ứng dụng -----
        self.dataset_dir = self.root / "dataset"
        self.output_dir = self.root / "output"
        self.image: np.ndarray | None = None       # ảnh RGB uint8 đang xử lý
        self.image_path: Path | None = None
        self.hsv: np.ndarray | None = None         # cache HSV của ảnh hiện tại
        self.hsv_time_ms = 0.0
        self.target_key: str | None = "red"        # màu mục tiêu dùng để tra ground truth
        self.seg_result: seg.SegmentationResult | None = None
        self.batch_rows: list[dict] = []
        self._gt_cache: dict[str, np.ndarray | None] = {}
        self._verify_cache: list | None = None
        self._dirty = [True] * 4                    # trang nào cần vẽ lại khi được mở
        self._applying_thresholds = False

        self._setup_widgets()
        self._connect_signals()
        self._ensure_dataset()
        self.reload_dataset()
        self.list_nav.setCurrentRow(PAGE_CONVERT)

    # ======================================================================
    # KHỞI TẠO GIAO DIỆN
    # ======================================================================
    # >>> [TV2] Hạ tầng GUI | Khởi tạo
    # >>> Mô tả: Chỉnh bảng, nhúng MplCanvas (CN2, CN4), nạp preset (CN3), gom cặp slider-spinbox, tạo timer debounce.
    # >>> Được gọi bởi: __init__
    def _setup_widgets(self) -> None:
        # Bảng: co giãn cột, ẩn số thứ tự dòng
        for table in (self.table_verify, self.table_stats, self.table_seg_metrics, self.table_batch):
            table.verticalHeader().setVisible(False)
            table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for col in range(3):
            self.table_verify.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.table_seg_metrics.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)

        # Cố định chiều cao nhãn tiêu đề thẻ (cardTitle) để khung ảnh (ImageLabel) chiếm trọn diện tích thẻ
        for lbl in self.findChildren(QLabel):
            if lbl.property("cardTitle"):
                lbl.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        for frame in self.findChildren(QFrame):
            if frame.property("card") and frame.layout() is not None:
                frame.layout().setContentsMargins(8, 6, 8, 8)
                frame.layout().setSpacing(4)

        # Biểu đồ Matplotlib nhúng vào giao diện
        self.hist_canvas = MplCanvas(self, 8, 3)
        self.layout_hist.addWidget(self.hist_canvas)
        self.chart_canvas = MplCanvas(self, 5, 3)
        self.layout_chart.addWidget(self.chart_canvas)

        # Danh sách preset màu
        self.combo_preset.addItem("— Tùy chỉnh —", None)
        for p in seg.PRESETS:
            self.combo_preset.addItem(f"Màu {p.name}", p.key)

        # Gom các cặp (thanh trượt, ô số) theo tên ngưỡng
        self.controls = {k: (getattr(self, f"slider_{k}"), getattr(self, f"spin_{k}"))
                         for k in RGB_KEYS + HSV_KEYS}

        # Bộ hẹn giờ chống giật khi kéo thanh trượt
        self.seg_timer = QTimer(self)
        self.seg_timer.setSingleShot(True)
        self.seg_timer.setInterval(SEG_DEBOUNCE_MS)
        self.seg_timer.timeout.connect(self.update_segmentation)

        self.lbl_diff_legend.setText(txt.DIFF_LEGEND)
        self.lbl_status_image = QLabel("Chưa có ảnh")
        self.statusbar.addPermanentWidget(self.lbl_status_image)

        self.splitter_channels.setStretchFactor(0, 3)
        self.splitter_channels.setStretchFactor(1, 2)
        self.splitter_channels.setSizes([420, 260])
        self.card_seg_metrics.setMaximumHeight(195)
        self.splitter_seg.setStretchFactor(0, 4)
        self.splitter_seg.setStretchFactor(1, 1)
        self.splitter_seg.setSizes([600, 175])
        self.splitter_compare.setSizes([220, 460])
        self.splitter_compare_bottom.setSizes([800, 420])
        self.hist_canvas.show_message("Chưa có ảnh")
        self.chart_canvas.show_message("Nhấn “Chạy so sánh” để xem biểu đồ")

    # >>> [TV2] Hạ tầng GUI | Nối sự kiện
    # >>> Mô tả: Nối toàn bộ signal->slot của 4 trang, menu, nút (nhóm theo trang, có chú thích 'Trang N').
    # >>> Được gọi bởi: __init__
    def _connect_signals(self) -> None:
        # Điều hướng
        self.list_nav.currentRowChanged.connect(self.switch_page)
        for i, action in enumerate([self.action_page_convert, self.action_page_channels,
                                    self.action_page_segment, self.action_page_compare]):
            action.triggered.connect(lambda _=False, row=i: self.list_nav.setCurrentRow(row))
        self.btn_goto_segment.clicked.connect(lambda: self.list_nav.setCurrentRow(PAGE_SEGMENT))

        # Tệp & ảnh
        self.combo_images.currentIndexChanged.connect(self.on_image_selected)
        self.btn_open_image.clicked.connect(self.open_image_dialog)
        self.action_open_image.triggered.connect(self.open_image_dialog)
        self.btn_reload_dataset.clicked.connect(self.reload_dataset)
        self.action_open_folder.triggered.connect(self.choose_dataset_folder)
        self.action_generate_samples.triggered.connect(self.regenerate_samples)
        self.action_save_results.triggered.connect(self.save_segmentation)
        self.btn_save_seg.clicked.connect(self.save_segmentation)
        self.action_export_csv.triggered.connect(self.export_csv)
        self.btn_export_csv.clicked.connect(self.export_csv)
        self.action_exit.triggered.connect(self.close)

        # Trợ giúp
        self.action_guide.triggered.connect(lambda: self.show_html_dialog("Hướng dẫn sử dụng", txt.GUIDE))
        self.action_formulas.triggered.connect(
            lambda: self.show_html_dialog("Công thức chuyển đổi", txt.FORMULAS_FULL))
        self.action_about.triggered.connect(lambda: self.show_html_dialog("Giới thiệu", txt.ABOUT, 560, 360))

        # Trang 1 – Chuyển đổi
        self.combo_target_space.currentIndexChanged.connect(self.update_conversion)
        self.img_conv_original.pixelHovered.connect(self.show_pixel_info)

        # Trang 2 – Phân tích kênh
        self.combo_channel_space.currentIndexChanged.connect(self.update_channels)
        self.radio_colormap.toggled.connect(self.update_channels)

        # Trang 3 – Phân đoạn
        self.combo_preset.currentIndexChanged.connect(self.on_preset_changed)
        for slider, spin in self.controls.values():
            slider.valueChanged.connect(spin.setValue)
            spin.valueChanged.connect(slider.setValue)
            spin.valueChanged.connect(self.on_threshold_edited)
        self.chk_morph.toggled.connect(self.schedule_segmentation)
        self.spin_kernel.valueChanged.connect(self.schedule_segmentation)
        self.btn_reset_thresholds.clicked.connect(self.reset_thresholds)
        self.img_seg_original.pixelClicked.connect(self.pick_color_from_image)

        # Trang 4 – So sánh tập ảnh
        self.btn_run_batch.clicked.connect(self.run_batch)
        self.action_run_batch.triggered.connect(self.run_batch)
        self.table_batch.cellDoubleClicked.connect(self.open_batch_row)

        # Áp dụng preset mặc định (Đỏ)
        self.combo_preset.setCurrentIndex(1)

    # ======================================================================
    # ĐIỀU HƯỚNG
    # ======================================================================
    # >>> [TV2] Hạ tầng GUI | Điều hướng
    # >>> Mô tả: Đổi trang trong QStackedWidget + cập nhật tiêu đề/mô tả (help_texts.PAGES).
    # >>> Được gọi bởi: list_nav.currentRowChanged
    def switch_page(self, index: int) -> None:
        """Chuyển trang và chỉ tính toán lại khi dữ liệu của trang đã cũ."""
        if index < 0:
            return
        self.stack_pages.setCurrentIndex(index)
        title, desc = txt.PAGES[index]
        self.lbl_page_title.setText(title)
        self.lbl_page_desc.setText(desc)
        self.refresh_page(index)

    # >>> [TV2] Hạ tầng GUI | Điều hướng
    # >>> Mô tả: Chỉ tính lại trang khi cờ _dirty bật (tránh tính thừa); gọi update_conversion/channels/segmentation tương ứng.
    # >>> Được gọi bởi: switch_page, mark_all_dirty
    def refresh_page(self, index: int, force: bool = False) -> None:
        if not (force or self._dirty[index]) or self.image is None:
            if index == PAGE_COMPARE:
                self.update_batch_config_label()
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            [self.update_conversion, self.update_channels,
             self.update_segmentation, self.update_batch_config_label][index]()
            self._dirty[index] = False
        finally:
            QApplication.restoreOverrideCursor()

    # >>> [TV2] Hạ tầng GUI | Điều hướng
    # >>> Mô tả: Đánh dấu cả 4 trang cần vẽ lại khi đổi ảnh.
    # >>> Được gọi bởi: load_image
    def mark_all_dirty(self) -> None:
        self._dirty = [True] * 4
        self.refresh_page(self.stack_pages.currentIndex())

    # ======================================================================
    # QUẢN LÝ ẢNH & TẬP ẢNH
    # ======================================================================
    # >>> [TV2] Hạ tầng GUI | Quản lý ảnh
    # >>> Mô tả: Tự sinh bộ ảnh mẫu (TV1) nếu dataset/ trống.
    # >>> Được gọi bởi: __init__
    def _ensure_dataset(self) -> None:
        """Tự sinh bộ ảnh mẫu nếu thư mục dataset chưa có ảnh nào."""
        if not list_images(self.dataset_dir):
            generate_dataset(self.dataset_dir)
            self.statusbar.showMessage("Đã tự động tạo bộ ảnh mẫu trong thư mục dataset/", 5000)

    # >>> [TV2] Hạ tầng GUI | Quản lý ảnh
    # >>> Mô tả: Nạp danh sách ảnh vào combo_images.
    # >>> Được gọi bởi: __init__, btn_reload_dataset
    def reload_dataset(self) -> None:
        """Nạp lại danh sách ảnh trong thư mục tập ảnh vào ô chọn ảnh."""
        current = self.combo_images.currentData()
        self.combo_images.blockSignals(True)
        self.combo_images.clear()
        for path in list_images(self.dataset_dir):
            self.combo_images.addItem(path.name, str(path))
        self.combo_images.blockSignals(False)
        if self.combo_images.count() == 0:
            self.statusbar.showMessage(f"Thư mục {self.dataset_dir} không có ảnh.", 5000)
            return
        idx = max(0, self.combo_images.findData(current)) if current else 0
        self.combo_images.setCurrentIndex(idx)
        self.on_image_selected(idx)

    # >>> [TV2] Hạ tầng GUI | Quản lý ảnh
    # >>> Mô tả: Chọn ảnh từ combo -> load_image.
    # >>> Được gọi bởi: combo_images
    def on_image_selected(self, index: int) -> None:
        path = self.combo_images.itemData(index)
        if path:
            self.load_image(Path(path))

    # >>> [TV2] Hạ tầng GUI | Quản lý ảnh
    # >>> Mô tả: Mở ảnh bất kỳ từ máy (Ctrl+O).
    # >>> Được gọi bởi: btn_open_image, action_open_image
    def open_image_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn ảnh", str(self.dataset_dir),
            "Ảnh (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;Tất cả (*.*)")
        if not path:
            return
        idx = self.combo_images.findData(path)
        if idx < 0:  # ảnh ngoài tập: thêm tạm vào đầu danh sách
            self.combo_images.blockSignals(True)
            self.combo_images.insertItem(0, f"📷 {Path(path).name}", path)
            self.combo_images.blockSignals(False)
            idx = 0
        self.combo_images.setCurrentIndex(idx)
        self.load_image(Path(path))

    # >>> [TV2] Hạ tầng GUI | Quản lý ảnh
    # >>> Mô tả: Đọc ảnh, thu nhỏ, tính sẵn HSV (cache dùng cho CN2 và CN3), xóa cache, cập nhật thanh trạng thái.
    # >>> Được gọi bởi: on_image_selected, open_image_dialog
    def load_image(self, path: Path) -> None:
        """Đọc ảnh, thu nhỏ nếu cần, tính sẵn HSV và làm mới trang hiện tại."""
        try:
            img = read_image(path)
        except Exception as exc:  # noqa: BLE001 – báo lỗi thân thiện cho người dùng
            QMessageBox.warning(self, "Lỗi đọc ảnh", str(exc))
            return
        h0, w0 = img.shape[:2]
        img, resized = resize_max(img, MAX_IMAGE_DIM)
        self.image, self.image_path = img, path

        t0 = time.perf_counter()
        self.hsv = rgb_to_hsv(to_float(img))
        self.hsv_time_ms = (time.perf_counter() - t0) * 1000
        self._gt_cache.clear()
        self._verify_cache = None

        h, w = img.shape[:2]
        info = f"🖼 {path.name}  |  {w} × {h} px  |  3 kênh RGB"
        if resized:
            info += f"  (thu nhỏ từ {w0} × {h0})"
        self.lbl_status_image.setText(info)
        self.statusbar.showMessage(f"Đã mở ảnh {path}", 4000)
        self.mark_all_dirty()

    # >>> [TV2] Hạ tầng GUI | Quản lý ảnh
    # >>> Mô tả: Đổi thư mục tập ảnh dùng cho CN4.
    # >>> Được gọi bởi: action_open_folder
    def choose_dataset_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục tập ảnh", str(self.dataset_dir))
        if folder:
            self.dataset_dir = Path(folder)
            self.reload_dataset()
            self.update_batch_config_label()

    # >>> [TV2] Hạ tầng GUI | Quản lý ảnh
    # >>> Mô tả: Tạo lại ảnh mẫu (ghi đè) sau khi hỏi xác nhận.
    # >>> Được gọi bởi: action_generate_samples
    def regenerate_samples(self) -> None:
        answer = QMessageBox.question(
            self, "Tạo lại bộ ảnh mẫu",
            f"Tạo lại 5 ảnh mẫu và ground truth trong thư mục:\n{self.root / 'dataset'}\n\n"
            "Các ảnh mẫu cũ cùng tên sẽ bị ghi đè. Tiếp tục?")
        if answer != QMessageBox.StandardButton.Yes:
            return
        generate_dataset(self.root / "dataset", overwrite=True)
        self.dataset_dir = self.root / "dataset"
        self.reload_dataset()
        self.statusbar.showMessage("Đã tạo lại bộ ảnh mẫu.", 4000)

    # >>> [TV3] CN3+CN4 | Ground truth
    # >>> Mô tả: Đọc mask chuẩn cho (ảnh, màu) và resize cho khớp ảnh đang xử lý.
    # >>> Được gọi bởi: current_gt, run_batch, pick_color_from_image
    def ground_truth(self, path: Path | None, key: str | None, shape) -> np.ndarray | None:
        """Đọc mặt nạ chuẩn (nếu có) và đưa về đúng kích thước ảnh đang xử lý."""
        gt_path = find_ground_truth(path, key)
        if gt_path is None:
            return None
        gt = read_mask(gt_path)
        if gt.shape != tuple(shape[:2]):
            gt = cv2.resize(gt.astype(np.uint8), (shape[1], shape[0]),
                            interpolation=cv2.INTER_NEAREST) > 0
        return gt

    # >>> [TV3] CN3 | Ground truth
    # >>> Mô tả: Ground truth của ảnh hiện tại (có cache).
    # >>> Được gọi bởi: update_segmentation
    def current_gt(self) -> np.ndarray | None:
        key = self.target_key or ""
        if key not in self._gt_cache:
            self._gt_cache[key] = self.ground_truth(self.image_path, self.target_key, self.image.shape)
        return self._gt_cache[key]

    # ======================================================================
    # TRANG 1 – CHUYỂN ĐỔI MÔ HÌNH MÀU
    # ======================================================================
    # >>> [TV1] CN1 – Chuyển đổi mô hình màu | Vẽ trang 1
    # >>> Mô tả: Gọi round_trip_error -> hiện 4 ảnh (gốc, giả màu, khôi phục, sai số x50), cập nhật tiêu đề + công thức + bảng kiểm chứng.
    # >>> Được gọi bởi: refresh_page, combo_target_space
    def update_conversion(self) -> None:
        if self.image is None:
            return
        space = CONVERT_SPACES[self.combo_target_space.currentIndex()]
        res = round_trip_error(self.image, space)
        conv = res["converted"]

        # Biểu diễn giả màu: gán 3 kênh đầu của mô hình đích vào R, G, B để hiển thị
        if space == "HSV":
            false_color = np.dstack([conv[..., 0] / 360.0, conv[..., 1], conv[..., 2]])
        else:
            false_color = conv[..., :3]
        names = [c.key for c in ca.CHANNELS[space]][:3]

        self.img_conv_original.set_image(self.image)
        self.img_conv_target.set_image(to_uint8(false_color))
        self.img_conv_restored.set_image(res["restored"])
        self.img_conv_error.set_image(np.clip(res["diff"].astype(np.int32) * 50, 0, 255).astype(np.uint8))
        self.title_conv_target.setText(
            f"Biểu diễn giả màu {space}  ({names[0]}→R, {names[1]}→G, {names[2]}→B)")
        self.title_conv_restored.setText(f"Ảnh khôi phục {space} → RGB  (MAE = {res['mae']:.4f})")
        self.lbl_conv_formula.setText(txt.FORMULAS[space])
        self._fill_verify_table()

    # >>> [TV1] CN1 | Bảng kiểm chứng
    # >>> Mô tả: Tính MAE/sai số max cho cả CMY, CMYK, HSV (cache theo ảnh) + dòng đối chiếu OpenCV.
    # >>> Được gọi bởi: update_conversion
    def _fill_verify_table(self) -> None:
        """Kiểm chứng sai số cho cả 3 mô hình (tính 1 lần cho mỗi ảnh)."""
        if self._verify_cache is None:
            rows = []
            for space in CONVERT_SPACES:
                r = round_trip_error(self.image, space)
                rows.append((space, r["mae"], r["max_error"]))
            self._verify_cache = [rows, compare_hsv_with_opencv(self.image)]
        rows, cv_check = self._verify_cache

        self.table_verify.setRowCount(len(rows))
        for i, (space, mae, max_err) in enumerate(rows):
            ok = max_err <= 1
            values = [space, f"{mae:.4f}", str(max_err), "✔ Chính xác" if ok else "✘ Sai lệch"]
            for j, v in enumerate(values):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if j == 3:
                    item.setForeground(QColor("#16a34a" if ok else "#dc2626"))
                self.table_verify.setItem(i, j, item)
        self.lbl_opencv_check.setText(
            "Đối chiếu HSV tự cài đặt với <b>cv2.cvtColor</b>: lệch tối đa "
            f"H = {cv_check['max_dh_deg']:.4f}°, S = {cv_check['max_ds']:.2e}, V = {cv_check['max_dv']:.2e}.")

    # >>> [TV1] CN1 | Tra cứu pixel
    # >>> Mô tả: Rê chuột -> hiện giá trị điểm ảnh ở RGB/CMY/CMYK/HSV + tên màu.
    # >>> Được gọi bởi: img_conv_original.pixelHovered
    def show_pixel_info(self, x: int, y: int) -> None:
        """Hiển thị giá trị điểm ảnh (x, y) ở cả 4 mô hình màu."""
        if self.image is None:
            return
        v = pixel_in_all_spaces(self.image[y, x])
        r, g, b = v["RGB"]
        c, m, yy = v["CMY"]
        c2, m2, y2, k2 = v["CMYK"]
        h, s, val = v["HSV"]
        self.lbl_pixel_info.setText(
            f"<table cellspacing='3'>"
            f"<tr><td colspan='2'><span style='background:rgb({r},{g},{b}); color:rgb({r},{g},{b});"
            f" font-size:16pt'>████</span> &nbsp;Vị trí (x={x}, y={y})</td></tr>"
            f"<tr><td><b>RGB</b></td><td>({r}, {g}, {b})</td></tr>"
            f"<tr><td><b>CMY</b></td><td>({c:.3f}, {m:.3f}, {yy:.3f})</td></tr>"
            f"<tr><td><b>CMYK</b></td><td>({c2:.3f}, {m2:.3f}, {y2:.3f}, {k2:.3f})</td></tr>"
            f"<tr><td><b>HSV</b></td><td>({h:.1f}°, {s * 100:.1f}%, {val * 100:.1f}%)</td></tr>"
            f"<tr><td><b>Màu</b></td><td>{ca.hue_to_name(h) if s > ca.CHROMA_S_MIN else 'Xám / trắng / đen'}</td></tr>"
            f"</table>")

    # ======================================================================
    # TRANG 2 – PHÂN TÍCH KÊNH MÀU
    # ======================================================================
    # >>> [TV2] CN2 – Phân tích kênh màu | Vẽ trang 2
    # >>> Mô tả: decompose -> hiện ảnh gốc + 3-4 kênh (ẩn card_ch4 nếu không phải CMYK) -> bảng thống kê -> nhận xét -> Histogram.
    # >>> Được gọi bởi: refresh_page, combo_channel_space, radio_colormap
    def update_channels(self) -> None:
        if self.image is None:
            return
        space = CHANNEL_SPACES[self.combo_channel_space.currentIndex()]
        _, channels = ca.decompose(self.image, space)
        use_cmap = self.radio_colormap.isChecked()

        self.img_ch_original.set_image(self.image)
        cards = [(self.card_ch1, self.title_ch1, self.img_ch1), (self.card_ch2, self.title_ch2, self.img_ch2),
                 (self.card_ch3, self.title_ch3, self.img_ch3), (self.card_ch4, self.title_ch4, self.img_ch4)]
        for i, (card, title, label) in enumerate(cards):
            if i < len(channels):
                ch = channels[i]
                card.show()
                title.setText(f"Kênh {ch.info.key} – {ch.info.name}")
                label.set_image(ca.channel_to_image(ch, use_cmap))
            else:
                card.hide()

        stats = ca.compute_stats(channels, self.hsv)
        self._fill_stats_table(channels, stats)
        self.text_comments.setHtml(ca.generate_comments(space, self.image, channels, stats, self.hsv))
        self._plot_histograms(channels, stats)

    # >>> [TV2] CN2 | Bảng thống kê
    # >>> Mô tả: Điền Mean/Std/Min/Max, tô màu tên kênh, chú thích H dùng thống kê vòng tròn.
    # >>> Được gọi bởi: update_channels
    def _fill_stats_table(self, channels, stats) -> None:
        self.table_stats.setRowCount(len(stats))
        for i, (ch, st) in enumerate(zip(channels, stats)):
            unit = ch.info.unit
            name = ch.info.key + (" *" if ch.info.key == "H" else "")
            values = [name] + [f"{st[k]:.1f}{unit}" for k in ("mean", "std", "min", "max")]
            for j, v in enumerate(values):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if j == 0:
                    item.setForeground(QColor(ch.info.color))
                    item.setToolTip(ch.info.name)
                self.table_stats.setItem(i, j, item)
        has_h = any(c.info.key == "H" for c in channels)
        self.grp_stats.setTitle("③ Thống kê các kênh" + ("  (* H: thống kê vòng tròn)" if has_h else ""))

    # >>> [TV2] CN2 | Histogram
    # >>> Mô tả: Vẽ 1 đồ thị/kênh trên MplCanvas, đường nét đứt = Mean; Hue tô bằng chính màu sắc.
    # >>> Được gọi bởi: update_channels
    def _plot_histograms(self, channels, stats) -> None:
        fig = self.hist_canvas.figure
        fig.clear()
        axes = np.atleast_1d(fig.subplots(1, len(channels)))
        for ax, ch, st in zip(axes, channels, stats):
            x, y = ca.histogram(ch, self.hsv)
            color = ch.info.color
            if ch.info.key == "H":   # tô mỗi cột Hue bằng chính màu của nó
                hue_colors = hsv_to_rgb(np.dstack([x, np.ones_like(x), np.ones_like(x)]))[0]
                ax.bar(x, y, width=x[1] - x[0], color=hue_colors)
                ax.set_title("H – Hue (bỏ qua pixel xám)", fontsize=9)
            else:
                ax.fill_between(x, y, color=color, alpha=0.35, linewidth=0)
                ax.plot(x, y, color=color, linewidth=1.2)
                ax.set_title(f"{ch.info.key} – {ch.info.name}", fontsize=9)
            ax.axvline(st["mean"], color="#0f172a", linestyle="--", linewidth=1,
                       label=f"Mean = {st['mean']:.1f}")
            ax.set_xlim(0, ch.info.max_value)
            ax.set_ylim(bottom=0)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7, loc="upper right", frameon=False)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        fig.tight_layout()
        self.hist_canvas.draw_idle()

    # ======================================================================
    # TRANG 3 – PHÂN ĐOẠN THEO NGƯỠNG MÀU
    # ======================================================================
    # >>> [TV3] CN3 | Đọc ngưỡng từ UI
    # >>> Mô tả: Gom 6 spinbox RGB thành RGBThreshold.
    # >>> Được gọi bởi: update_segmentation, run_batch
    def current_rgb_threshold(self) -> seg.RGBThreshold:
        return seg.RGBThreshold(*[self.controls[k][1].value() for k in RGB_KEYS])

    # >>> [TV3] CN3 | Đọc ngưỡng từ UI
    # >>> Mô tả: Gom 6 spinbox HSV thành HSVThreshold.
    # >>> Được gọi bởi: update_segmentation, run_batch
    def current_hsv_threshold(self) -> seg.HSVThreshold:
        return seg.HSVThreshold(*[self.controls[k][1].value() for k in HSV_KEYS])

    # >>> [TV3] CN3 | Ghi ngưỡng lên UI
    # >>> Mô tả: Gán bộ ngưỡng lên 12 control, chặn cập nhật lặp bằng cờ _applying_thresholds.
    # >>> Được gọi bởi: on_preset_changed, pick_color_from_image
    def set_thresholds(self, rgb_thr: seg.RGBThreshold, hsv_thr: seg.HSVThreshold) -> None:
        """Gán bộ ngưỡng lên giao diện (không kích hoạt cập nhật nhiều lần)."""
        self._applying_thresholds = True
        for k in RGB_KEYS:
            self.controls[k][1].setValue(getattr(rgb_thr, k))
        for k in HSV_KEYS:
            self.controls[k][1].setValue(getattr(hsv_thr, k))
        self._applying_thresholds = False
        self.schedule_segmentation()

    # >>> [TV3] CN3 | Preset màu
    # >>> Mô tả: Chọn preset -> đặt target_key (để tra ground truth) và áp ngưỡng.
    # >>> Được gọi bởi: combo_preset
    def on_preset_changed(self, index: int) -> None:
        key = self.combo_preset.itemData(index)
        if key is None:          # "Tùy chỉnh": giữ nguyên ngưỡng hiện tại
            return
        preset = seg.PRESET_BY_KEY[key]
        self.target_key = key
        self.set_thresholds(preset.rgb, preset.hsv)
        self.statusbar.showMessage(f"Đã áp dụng bộ ngưỡng mẫu cho màu {preset.name}", 3000)

    # >>> [TV3] CN3 | Chỉnh tay ngưỡng
    # >>> Mô tả: Người dùng kéo thanh trượt -> chuyển preset về 'Tùy chỉnh' rồi lên lịch phân đoạn.
    # >>> Được gọi bởi: spin_* valueChanged
    def on_threshold_edited(self) -> None:
        """Người dùng tự chỉnh ngưỡng -> chuyển ô preset sang 'Tùy chỉnh'."""
        if self._applying_thresholds:
            return
        if self.combo_preset.currentIndex() != 0:
            self.combo_preset.blockSignals(True)
            self.combo_preset.setCurrentIndex(0)
            self.combo_preset.blockSignals(False)
        self.schedule_segmentation()

    # >>> [TV3] CN3 | Đặt lại
    # >>> Mô tả: Áp lại preset đang chọn.
    # >>> Được gọi bởi: btn_reset_thresholds
    def reset_thresholds(self) -> None:
        key = self.combo_preset.currentData() or self.target_key or seg.PRESETS[0].key
        idx = self.combo_preset.findData(key)
        if self.combo_preset.currentIndex() == idx:
            self.on_preset_changed(idx)
        else:
            self.combo_preset.setCurrentIndex(idx)

    # >>> [TV3] CN3 | Click chọn màu
    # >>> Mô tả: Nhấp ảnh gốc -> threshold_from_pixel; tự dò vật thể bị nhấp để biết ground truth.
    # >>> Được gọi bởi: img_seg_original.pixelClicked
    def pick_color_from_image(self, x: int, y: int) -> None:
        """Nhấp lên ảnh gốc: tạo bộ ngưỡng quanh màu của điểm ảnh được chọn."""
        if self.image is None:
            return
        pixel = self.image[y, x]
        rgb_thr, hsv_thr = seg.threshold_from_pixel(pixel)
        # Nếu điểm nhấp nằm trong một vật thể có ground truth -> dùng màu đó để đánh giá
        self.target_key = None
        for p in seg.PRESETS:
            gt = self.ground_truth(self.image_path, p.key, self.image.shape)
            if gt is not None and gt[y, x]:
                self.target_key = p.key
                break
        self._gt_cache.clear()
        self.combo_preset.blockSignals(True)
        self.combo_preset.setCurrentIndex(0)
        self.combo_preset.blockSignals(False)
        self.set_thresholds(rgb_thr, hsv_thr)
        h, s, v = pixel_in_all_spaces(pixel)["HSV"]
        self.statusbar.showMessage(
            f"Đã chọn màu tại ({x}, {y}): RGB{tuple(int(c) for c in pixel)}, "
            f"HSV({h:.0f}°, {s * 100:.0f}%, {v * 100:.0f}%) – {ca.hue_to_name(h)}", 6000)

    # >>> [TV3] CN3 | Debounce
    # >>> Mô tả: Hẹn 60 ms mới phân đoạn để kéo thanh trượt không bị giật; đánh dấu trang 3-4 cần cập nhật.
    # >>> Được gọi bởi: set_thresholds, chk_morph, spin_kernel
    def schedule_segmentation(self) -> None:
        """Hẹn giờ cập nhật để tránh tính toán liên tục khi đang kéo thanh trượt."""
        self._dirty[PAGE_SEGMENT] = True
        self._dirty[PAGE_COMPARE] = True
        if self.stack_pages.currentIndex() == PAGE_SEGMENT:
            self.seg_timer.start()
        elif self.stack_pages.currentIndex() == PAGE_COMPARE:
            self.update_batch_config_label()

    # >>> [TV3] CN3 – Phân đoạn theo ngưỡng | Vẽ trang 3
    # >>> Mô tả: Gọi run_segmentation -> hiện 6 ảnh (gốc, 2 mask, 2 kết quả tách nền, bản đồ sai khác) + bảng chỉ số.
    # >>> Được gọi bởi: refresh_page, seg_timer
    def update_segmentation(self) -> None:
        if self.image is None:
            return
        res = seg.run_segmentation(self.image, self.current_rgb_threshold(), self.current_hsv_threshold(),
                                   self.chk_morph.isChecked(), self.spin_kernel.value(),
                                   hsv=self.hsv, gt=self.current_gt())
        self.seg_result = res
        self._dirty[PAGE_SEGMENT] = False

        self.img_seg_original.set_image(self.image)
        self.img_mask_rgb.set_image(seg.mask_to_image(res.mask_rgb))
        self.img_mask_hsv.set_image(seg.mask_to_image(res.mask_hsv))
        self.img_result_rgb.set_image(seg.apply_mask(self.image, res.mask_rgb))
        self.img_result_hsv.set_image(seg.apply_mask(self.image, res.mask_hsv))
        self.img_seg_diff.set_image(seg.diff_map(res.mask_rgb, res.mask_hsv))
        self.title_mask_rgb.setText(f"Mặt nạ RGB – {res.ratio_rgb:.1f}% pixel")
        self.title_mask_hsv.setText(f"Mặt nạ HSV – {res.ratio_hsv:.1f}% pixel")
        self._fill_seg_metrics(res)

    # >>> [TV3] CN3 | Bảng chỉ số
    # >>> Mô tả: Điền % pixel, số vùng, IoU, Precision/Recall, thời gian; tô xanh bên có IoU cao hơn.
    # >>> Được gọi bởi: update_segmentation
    def _fill_seg_metrics(self, res: seg.SegmentationResult) -> None:
        def fmt(v, pattern="{:.3f}"):
            return "—" if v is None else pattern.format(v)

        pr = lambda p: "—" if p is None else f"{p[0]:.2f} / {p[1]:.2f}"  # noqa: E731
        rows = [
            ("Tỷ lệ pixel được chọn", f"{res.ratio_rgb:.2f} %", f"{res.ratio_hsv:.2f} %"),
            ("Số vùng liên thông (≥ 15 px)", str(res.regions_rgb), str(res.regions_hsv)),
            ("IoU so với ground truth", fmt(res.iou_rgb_gt), fmt(res.iou_hsv_gt)),
            ("Precision / Recall", pr(res.pr_rgb), pr(res.pr_hsv)),
            ("Thời gian phân đoạn (ms)", f"{res.time_rgb_ms:.1f}",
             f"{res.time_hsv_ms:.1f}  (+{self.hsv_time_ms:.0f} chuyển đổi)"),
            ("IoU giữa RGB và HSV", f"{res.iou_rgb_hsv:.3f}", f"{res.iou_rgb_hsv:.3f}"),
        ]
        self.table_seg_metrics.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                item = QTableWidgetItem(v)
                if j:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table_seg_metrics.setItem(i, j, item)
        # Tô xanh phương pháp có IoU cao hơn
        if res.iou_rgb_gt is not None and abs(res.iou_rgb_gt - res.iou_hsv_gt) >= 0.02:
            better = 1 if res.iou_rgb_gt > res.iou_hsv_gt else 2
            self.table_seg_metrics.item(2, better).setBackground(QColor("#dcfce7"))

    # >>> [TV3] CN3 | Lưu kết quả
    # >>> Mô tả: Lưu 6 ảnh + thong_tin.json (ngưỡng + chỉ số) vào output/.
    # >>> Được gọi bởi: btn_save_seg, Ctrl+S
    def save_segmentation(self) -> None:
        """Lưu ảnh gốc, mặt nạ, ảnh tách nền, bản đồ sai khác và bộ ngưỡng (JSON)."""
        if self.image is None:
            return
        if self.seg_result is None or self._dirty[PAGE_SEGMENT]:
            self.update_segmentation()
        self.output_dir.mkdir(exist_ok=True)
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu kết quả", str(self.output_dir))
        if not folder:
            return
        res = self.seg_result
        out = Path(folder) / f"{self.image_path.stem}_{datetime.now():%Y%m%d_%H%M%S}"
        files = {
            "00_anh_goc.png": self.image,
            "01_mask_rgb.png": seg.mask_to_image(res.mask_rgb),
            "02_mask_hsv.png": seg.mask_to_image(res.mask_hsv),
            "03_ket_qua_rgb.png": seg.apply_mask(self.image, res.mask_rgb),
            "04_ket_qua_hsv.png": seg.apply_mask(self.image, res.mask_hsv),
            "05_ban_do_sai_khac.png": seg.diff_map(res.mask_rgb, res.mask_hsv),
        }
        for name, img in files.items():
            save_image(out / name, img)
        info = {
            "anh": str(self.image_path),
            "nguong": seg.thresholds_to_dict(self.current_rgb_threshold(), self.current_hsv_threshold()),
            "loc_nhieu": {"bat": self.chk_morph.isChecked(), "kernel": self.spin_kernel.value()},
            "chi_so": {"ty_le_rgb": res.ratio_rgb, "ty_le_hsv": res.ratio_hsv,
                       "so_vung_rgb": res.regions_rgb, "so_vung_hsv": res.regions_hsv,
                       "iou_rgb_gt": res.iou_rgb_gt, "iou_hsv_gt": res.iou_hsv_gt,
                       "iou_rgb_hsv": res.iou_rgb_hsv},
        }
        (out / "thong_tin.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        QMessageBox.information(self, "Đã lưu", f"Đã lưu {len(files)} ảnh và file thong_tin.json vào:\n{out}")

    # ======================================================================
    # TRANG 4 – SO SÁNH TRÊN TẬP ẢNH
    # ======================================================================
    # >>> [TV3] CN4 – So sánh trên tập ảnh | Cấu hình
    # >>> Mô tả: Hiển thị bộ ngưỡng, màu mục tiêu, số ảnh đang dùng cho so sánh.
    # >>> Được gọi bởi: refresh_page, run_batch
    def update_batch_config_label(self) -> None:
        preset = seg.PRESET_BY_KEY.get(self.target_key)
        target = f"Màu {preset.name}" if preset else "Tùy chỉnh (không có ground truth)"
        morph = f"bật (kernel {self.spin_kernel.value()})" if self.chk_morph.isChecked() else "tắt"
        n = len(list_images(self.dataset_dir))
        self.lbl_batch_config.setText(
            f"<b>Tập ảnh:</b> {self.dataset_dir} ({n} ảnh) &nbsp;•&nbsp; <b>Mục tiêu:</b> {target}"
            f" &nbsp;•&nbsp; <b>Lọc nhiễu:</b> {morph}<br>"
            f"<b style='color:#dc2626'>RGB</b> {self.current_rgb_threshold().describe()} &nbsp;&nbsp; "
            f"<b style='color:#2563eb'>HSV</b> {self.current_hsv_threshold().describe()}")

    # >>> [TV3] CN4 | Chạy so sánh
    # >>> Mô tả: Với từng ảnh trong dataset: đọc -> ground truth -> run_segmentation -> thêm hàng thư viện; cuối cùng điền bảng, biểu đồ, tổng kết.
    # >>> Được gọi bởi: btn_run_batch, F5
    def run_batch(self) -> None:
        """Chạy phân đoạn RGB và HSV trên toàn bộ tập ảnh với cùng một bộ ngưỡng."""
        paths = list_images(self.dataset_dir)
        if not paths:
            QMessageBox.warning(self, "Không có ảnh", f"Thư mục {self.dataset_dir} không có ảnh nào.")
            return
        self.list_nav.setCurrentRow(PAGE_COMPARE)
        self.update_batch_config_label()
        rgb_thr, hsv_thr = self.current_rgb_threshold(), self.current_hsv_threshold()
        use_morph, kernel = self.chk_morph.isChecked(), self.spin_kernel.value()

        self._clear_gallery()
        self.btn_run_batch.setEnabled(False)
        self.progress_batch.setMaximum(len(paths))
        self.batch_rows = []
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for i, path in enumerate(paths):
                try:
                    img, _ = resize_max(read_image(path), MAX_BATCH_DIM)
                except ValueError:
                    continue
                gt = self.ground_truth(path, self.target_key, img.shape)
                # hsv=None: thời gian HSV bao gồm cả bước chuyển đổi RGB -> HSV
                res = seg.run_segmentation(img, rgb_thr, hsv_thr, use_morph, kernel, hsv=None, gt=gt)
                self.batch_rows.append({"path": path, "result": res})
                self._add_gallery_row(len(self.batch_rows), path, img, res)
                self.progress_batch.setValue(i + 1)
                QApplication.processEvents()   # giữ giao diện phản hồi trong lúc xử lý
        finally:
            QApplication.restoreOverrideCursor()
            self.btn_run_batch.setEnabled(True)

        self._fill_batch_table()
        self._plot_batch_chart()
        self._write_batch_summary()
        self.statusbar.showMessage(f"Đã so sánh {len(self.batch_rows)} ảnh.", 5000)

    # ----- Thư viện ảnh kết quả -----
    # >>> [TV3] CN4 | Thư viện ảnh
    # >>> Mô tả: Xóa lưới ảnh cũ và vẽ lại hàng tiêu đề cột.
    # >>> Được gọi bởi: run_batch
    def _clear_gallery(self) -> None:
        while self.grid_batch.count():
            widget = self.grid_batch.takeAt(0).widget()
            if widget:
                widget.deleteLater()
        headers = ["Ảnh", "Ảnh gốc", "Ground truth", "Mặt nạ RGB", "Tách nền RGB", "Mặt nạ HSV", "Tách nền HSV"]
        for col, text in enumerate(headers):
            lbl = QLabel(f"<b>{text}</b>")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.grid_batch.addWidget(lbl, 0, col)

    # >>> [TV3] CN4 | Thư viện ảnh
    # >>> Mô tả: Thêm 1 hàng: tên + kết luận, ảnh gốc, ground truth, mask/kết quả RGB, mask/kết quả HSV.
    # >>> Được gọi bởi: run_batch
    def _add_gallery_row(self, row: int, path: Path, img: np.ndarray, res: seg.SegmentationResult) -> None:
        name = QLabel(f"<b>{path.stem}</b><br><span style='color:#64748b'>{res.verdict()}</span>")
        name.setWordWrap(True)
        name.setFixedWidth(130)
        self.grid_batch.addWidget(name, row, 0)
        images = [img,
                  seg.mask_to_image(res.gt) if res.gt is not None else None,
                  seg.mask_to_image(res.mask_rgb), seg.apply_mask(img, res.mask_rgb),
                  seg.mask_to_image(res.mask_hsv), seg.apply_mask(img, res.mask_hsv)]
        for col, im in enumerate(images, start=1):
            view = ImageLabel()
            view.setFixedSize(150, 112)
            if im is None:
                view.setText("Không có")
            else:
                view.set_image(im)
            self.grid_batch.addWidget(view, row, col)

    # ----- Bảng & biểu đồ -----
    BATCH_HEADERS = ["Ảnh", "% pixel RGB", "% pixel HSV", "Số vùng RGB", "Số vùng HSV",
                     "IoU RGB–GT", "IoU HSV–GT", "IoU RGB–HSV", "t RGB (ms)", "t HSV (ms)", "Kết luận"]

    # >>> [TV3] CN4 | Bảng so sánh
    # >>> Mô tả: Đổi 1 SegmentationResult thành danh sách chuỗi cho bảng/CSV.
    # >>> Được gọi bởi: _fill_batch_table, export_csv
    def _batch_values(self, r: seg.SegmentationResult) -> list[str]:
        f = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
        return [f"{r.ratio_rgb:.2f}", f"{r.ratio_hsv:.2f}", str(r.regions_rgb), str(r.regions_hsv),
                f(r.iou_rgb_gt), f(r.iou_hsv_gt), f"{r.iou_rgb_hsv:.3f}",
                f"{r.time_rgb_ms:.1f}", f"{r.time_hsv_ms:.1f}", r.verdict()]

    # >>> [TV3] CN4 | Bảng so sánh
    # >>> Mô tả: Điền bảng table_batch; tô xanh bên thắng theo IoU.
    # >>> Được gọi bởi: run_batch
    def _fill_batch_table(self) -> None:
        t: QTableWidget = self.table_batch
        t.clear()
        t.setColumnCount(len(self.BATCH_HEADERS))
        t.setHorizontalHeaderLabels(self.BATCH_HEADERS)
        t.setRowCount(len(self.batch_rows))
        t.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        t.horizontalHeader().setSectionResizeMode(len(self.BATCH_HEADERS) - 1,
                                                  QHeaderView.ResizeMode.ResizeToContents)
        for i, row in enumerate(self.batch_rows):
            r = row["result"]
            for j, v in enumerate([row["path"].name] + self._batch_values(r)):
                item = QTableWidgetItem(v)
                if j:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                t.setItem(i, j, item)
            if r.gt is not None and abs(r.iou_rgb_gt - r.iou_hsv_gt) >= 0.02:
                col = 5 if r.iou_rgb_gt > r.iou_hsv_gt else 6
                t.item(i, col).setBackground(QColor("#dcfce7"))

    # >>> [TV3] CN4 | Biểu đồ
    # >>> Mô tả: Cột RGB đỏ / HSV xanh: IoU (nếu có GT) hoặc % diện tích.
    # >>> Được gọi bởi: run_batch
    def _plot_batch_chart(self) -> None:
        fig = self.chart_canvas.figure
        fig.clear()
        if not self.batch_rows:
            self.chart_canvas.show_message("Không có dữ liệu")
            return
        results = [r["result"] for r in self.batch_rows]
        labels = [r["path"].stem[:16] for r in self.batch_rows]
        has_gt = any(r.gt is not None for r in results)
        if has_gt:
            a = [0.0 if r.iou_rgb_gt is None else r.iou_rgb_gt for r in results]
            b = [0.0 if r.iou_hsv_gt is None else r.iou_hsv_gt for r in results]
            ylabel, title = "IoU so với ground truth", "IoU của RGB và HSV trên từng ảnh"
        else:
            a, b = [r.ratio_rgb for r in results], [r.ratio_hsv for r in results]
            ylabel, title = "% pixel được chọn", "Diện tích phân đoạn trên từng ảnh"
        ax = fig.add_subplot(111)
        x = np.arange(len(results))
        ax.bar(x - 0.2, a, 0.4, label="RGB", color="#ef4444")
        ax.bar(x + 0.2, b, 0.4, label="HSV", color="#3b82f6")
        ax.set_xticks(x, labels, rotation=25, ha="right", fontsize=7)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_title(title, fontsize=9)
        if has_gt:
            ax.set_ylim(0, 1.05)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        self.chart_canvas.draw_idle()

    # >>> [TV3] CN4 | Tổng kết
    # >>> Mô tả: IoU trung bình, số ảnh mỗi bên thắng, thời gian TB, kết luận RGB hay HSV ổn định hơn.
    # >>> Được gọi bởi: run_batch
    def _write_batch_summary(self) -> None:
        results = [r["result"] for r in self.batch_rows]
        if not results:
            return
        t_rgb = np.mean([r.time_rgb_ms for r in results])
        t_hsv = np.mean([r.time_hsv_ms for r in results])
        with_gt = [r for r in results if r.gt is not None]
        if with_gt:
            m_rgb = np.mean([r.iou_rgb_gt for r in with_gt])
            m_hsv = np.mean([r.iou_hsv_gt for r in with_gt])
            hsv_wins = sum(r.iou_hsv_gt - r.iou_rgb_gt >= 0.02 for r in with_gt)
            rgb_wins = sum(r.iou_rgb_gt - r.iou_hsv_gt >= 0.02 for r in with_gt)
            best = "HSV" if m_hsv > m_rgb else "RGB"
            text = (f"<b>Tổng kết ({len(with_gt)} ảnh có ground truth):</b> IoU trung bình "
                    f"<b style='color:#dc2626'>RGB = {m_rgb:.3f}</b>, "
                    f"<b style='color:#2563eb'>HSV = {m_hsv:.3f}</b>. HSV tốt hơn ở {hsv_wins} ảnh, "
                    f"RGB tốt hơn ở {rgb_wins} ảnh. ⇒ <b>{best}</b> cho kết quả phân đoạn ổn định hơn.")
        else:
            m_iou = np.mean([r.iou_rgb_hsv for r in results])
            text = (f"<b>Tổng kết ({len(results)} ảnh, không có ground truth):</b> độ trùng khớp trung bình "
                    f"giữa hai mặt nạ IoU(RGB, HSV) = {m_iou:.3f}. Quan sát thư viện ảnh để đánh giá trực quan.")
        text += (f"<br>Thời gian trung bình: RGB {t_rgb:.1f} ms, HSV {t_hsv:.1f} ms "
                 "(HSV gồm cả bước chuyển đổi không gian màu).")
        self.lbl_batch_summary.setText(text)

    # >>> [TV3] CN4 | Điều hướng nhanh
    # >>> Mô tả: Nhấp đúp 1 dòng -> mở ảnh đó ở trang Phân đoạn.
    # >>> Được gọi bởi: table_batch.cellDoubleClicked
    def open_batch_row(self, row: int, _col: int) -> None:
        """Nhấp đúp vào một dòng kết quả: mở ảnh đó ở trang Phân đoạn."""
        if 0 <= row < len(self.batch_rows):
            path = str(self.batch_rows[row]["path"])
            idx = self.combo_images.findData(path)
            if idx >= 0:
                self.combo_images.setCurrentIndex(idx)
            else:
                self.load_image(Path(path))
            self.list_nav.setCurrentRow(PAGE_SEGMENT)

    # >>> [TV3] CN4 | Xuất báo cáo
    # >>> Mô tả: Ghi bảng so sánh ra CSV (utf-8-sig để Excel đọc đúng tiếng Việt).
    # >>> Được gọi bởi: btn_export_csv, Ctrl+E
    def export_csv(self) -> None:
        if not self.batch_rows:
            QMessageBox.information(self, "Chưa có dữ liệu", "Hãy chạy so sánh trên tập ảnh trước (F5).")
            return
        self.output_dir.mkdir(exist_ok=True)
        default = self.output_dir / f"so_sanh_rgb_hsv_{datetime.now():%Y%m%d_%H%M%S}.csv"
        path, _ = QFileDialog.getSaveFileName(self, "Xuất CSV", str(default), "CSV (*.csv)")
        if not path:
            return
        # utf-8-sig để Excel hiển thị đúng tiếng Việt
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["# RGB", self.current_rgb_threshold().describe()])
            writer.writerow(["# HSV", self.current_hsv_threshold().describe()])
            writer.writerow(self.BATCH_HEADERS)
            for row in self.batch_rows:
                writer.writerow([row["path"].name] + self._batch_values(row["result"]))
        self.statusbar.showMessage(f"Đã xuất CSV: {path}", 6000)

    # ======================================================================
    # HỘP THOẠI TRỢ GIÚP
    # ======================================================================
    # >>> [TV2] Hạ tầng GUI | Trợ giúp
    # >>> Mô tả: Hộp thoại hiển thị HTML (hướng dẫn, công thức, giới thiệu).
    # >>> Được gọi bởi: action_guide, action_formulas, action_about
    def show_html_dialog(self, title: str, html: str, width: int = 760, height: int = 600) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        dlg.resize(width, height)
        layout = QVBoxLayout(dlg)
        browser = QTextBrowser(dlg)
        browser.setHtml(html)
        browser.setOpenExternalLinks(True)
        layout.addWidget(browser)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, dlg)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)
        dlg.exec()

