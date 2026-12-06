"""
Kiểm thử tích hợp giao diện PyQt6 + file ui/main_window.ui ở chế độ offscreen.
Chạy:
    python tests/test_gui.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from main import create_app  # noqa: E402


def test_gui_workflow():
    app, win = create_app([])
    win.show()
    app.processEvents()

    # 1. Đảm bảo tập ảnh mẫu đã được nạp
    assert win.image is not None, "Ảnh mặc định chưa được nạp"
    assert win.combo_images.count() >= 5, "Thiếu bộ ảnh mẫu trong combo_images"

    # 2. Trang 1: Chuyển đổi mô hình màu (CMY, CMYK, HSV)
    win.list_nav.setCurrentRow(0)
    for idx in range(3):
        win.combo_target_space.setCurrentIndex(idx)
        app.processEvents()
        assert win.img_conv_target.has_image()
        assert win.img_conv_restored.has_image()
    # Kiểm tra khung ảnh chiếm phần lớn chiều cao của thẻ (> 80%), không bị tiêu đề chiếm chỗ
    assert win.img_conv_original.height() > win.title_conv_original.height() * 6
    win.show_pixel_info(100, 105)

    # 3. Trang 2: Phân tích kênh màu (RGB, CMY, CMYK, HSV & chế độ mức xám)
    win.list_nav.setCurrentRow(1)
    for idx in range(4):
        win.combo_channel_space.setCurrentIndex(idx)
        app.processEvents()
        expected_rows = 4 if idx == 2 else 3
        assert win.table_stats.rowCount() == expected_rows
    win.radio_gray.setChecked(True)
    app.processEvents()

    # 4. Trang 3: Phân đoạn theo ngưỡng màu & click chọn màu
    win.list_nav.setCurrentRow(2)
    win.combo_preset.setCurrentIndex(1)  # Màu Đỏ
    win.update_segmentation()
    assert win.seg_result is not None
    assert win.img_mask_rgb.has_image() and win.img_mask_hsv.has_image()
    win.pick_color_from_image(100, 105)
    win.update_segmentation()

    # 5. Trang 4: So sánh trên tập ảnh
    win.combo_preset.setCurrentIndex(1)  # Màu Đỏ
    win.run_batch()
    assert len(win.batch_rows) >= 5
    assert win.table_batch.rowCount() == len(win.batch_rows)

    win.close()
    print("OK  test_gui_workflow (nạp ui/main_window.ui & kiểm tra 4 trang chức năng thành công)")


if __name__ == "__main__":
    test_gui_workflow()

