[README.md](https://github.com/user-attachments/files/35939463/README.md)
# Color Lab – Chuyển đổi và Phân tích Ảnh theo các Mô hình Màu RGB, CMY, CMYK và HSV

Ứng dụng Desktop phục vụ bài tập lớn môn **Xử lý ảnh và Thị giác máy tính**, được xây dựng bằng **Python + PyQt6** với giao diện thiết kế chuẩn **Qt Designer (`.ui`)**.

---

## 1. Các Chức năng Chính (Bám sát Yêu cầu Đề tài)

Giao diện ứng dụng có menu điều hướng bên trái và thanh menu trên cùng, chia thành **4 trang chức năng rõ ràng**:

1. **🔄 Chuyển đổi mô hình màu (`Ctrl+1`):**
   - Tự cài đặt (From Scratch) các công thức toán học chuyển đổi qua lại **RGB ↔ CMY**, **RGB ↔ CMYK**, **RGB ↔ HSV** bằng tính toán ma trận `NumPy` ([color_conversions.py](file:///c:/Users/PC/OneDrive/Desktop/BTLXLATGMT/src/core/color_conversions.py)).
   - Hiển thị trực quan: Ảnh gốc RGB, biểu diễn giả màu trên không gian đích, ảnh khôi phục ngược về RGB và bản đồ sai số `|gốc − khôi phục| × 50`.
   - Bảng kiểm chứng độ chính xác (**MAE**, sai số lớn nhất) và đối chiếu trực tiếp với `cv2.cvtColor`.
   - Tra cứu giá trị điểm ảnh theo thời gian thực khi rê chuột lên ảnh gốc.

2. **📊 Phân tích kênh màu (`Ctrl+2`):**
   - Tách và hiển thị từng kênh đơn lẻ: `R, G, B` | `C, M, Y` | `C, M, Y, K` | `H, S, V` ([channel_analysis.py](file:///c:/Users/PC/OneDrive/Desktop/BTLXLATGMT/src/core/channel_analysis.py)).
   - Hỗ trợ 2 chế độ xem: **Giả màu trực quan** (theo ý nghĩa vật lý của kênh) và **Mức xám (Grayscale)**.
   - Vẽ biểu đồ tần suất **Histogram** cho từng kênh ngay trên giao diện bằng `Matplotlib`.
   - Tính bảng thống kê (`Mean`, `Std`, `Min`, `Max`) và sinh **nhận xét tự động** dựa trên dữ liệu thực tế của ảnh.

3. **✂️ Phân đoạn theo ngưỡng màu RGB vs HSV (`Ctrl+3`):**
   - Điều chỉnh bộ ngưỡng `[Min, Max]` cho cả 3 kênh **RGB** và **HSV** (hỗ trợ dải Hue vòng qua $0^\circ$ khi $H_{\min} > H_{\max}$ cho màu Đỏ) ([segmentation.py](file:///c:/Users/PC/OneDrive/Desktop/BTLXLATGMT/src/core/segmentation.py)).
   - Chọn nhanh **Preset màu mẫu** (*Đỏ, Xanh lá, Xanh dương, Vàng, Cam*) hoặc **nhấp chuột trực tiếp lên ảnh gốc** để tự động tạo ngưỡng quanh màu tại vị trí nhấp.
   - Tùy chọn lọc nhiễu hình thái học (Morphological Opening + Closing).
   - So sánh trực quan song song: Mặt nạ RGB, Mặt nạ HSV, Kết quả tách nền RGB, Kết quả tách nền HSV, Bản đồ sai khác và bảng chỉ số (`% diện tích`, `số vùng liên thông`, `IoU`, `Precision/Recall`, `thời gian xử lý`).

4. **⚖️ So sánh trên cùng tập ảnh (`Ctrl+4` / `F5`):**
   - Chạy phân đoạn đồng thời bằng RGB và HSV trên toàn bộ ảnh trong thư mục [dataset/](file:///c:/Users/PC/OneDrive/Desktop/BTLXLATGMT/dataset) (gồm 5 kịch bản chiếu sáng: *Ánh sáng đều, Bóng đổ, Chiếu sáng mạnh/chói, Nền phức tạp, Thiếu sáng & ám vàng*).
   - Tổng hợp bảng so sánh định lượng, biểu đồ cột đối chiếu `IoU` và thư viện ảnh kết quả trực quan.
   - Hỗ trợ xuất bảng kết quả ra file **CSV** (`Ctrl+E`) để đưa trực tiếp vào báo cáo.

---

## 2. Cấu trúc Thư mục Dự án

```text
BTLXLATGMT/
├── dataset/                        # Bộ ảnh thực tế mặc định (kèm mặt nạ chuẩn ground_truth/)
│   ├── 01_keo_smarties_du_sang.png # Ảnh thực tế kẹo Smarties (5 màu) đủ sáng
│   ├── 02_keo_smarties_bong_do.png # Ảnh thực tế kẹo Smarties có bóng râm che khuất
│   ├── 03_trai_cay_tuoi_du_sang.png# Ảnh thực tế đĩa trái cây tươi (Cam, Chanh, Chuối, Kiwi)
│   ├── 04_trai_cay_bong_ram.png    # Ảnh thực tế đĩa trái cây dưới bóng râm & ánh sáng ấm
│   ├── 05_cau_thu_bong_da.png      # Ảnh thực tế cầu thủ trên sân cỏ (Áo Đỏ-Xanh, Bóng Vàng)
│   ├── 06_khi_mandrill_tu_nhien.png# Ảnh thực tế khỉ Mandrill chuẩn Xử lý ảnh
│   └── ground_truth/               # Mặt nạ chuẩn (Ground Truth) cho từng màu
├── dataset_anh_tu_nhien_khac/      # Bộ ảnh thực tế mở rộng (Cam ngược sáng, Bướm, Nha đam, Lena...)
├── dataset_mo_phong/               # Bộ 5 ảnh hình học mô phỏng đa điều kiện sáng (kèm ground_truth/)
├── ui/
│   ├── main_window.ui              # File thiết kế giao diện chuẩn Qt Designer (XML)
│   └── style.qss                   # Stylesheet giao diện sáng hiện đại
├── src/
│   ├── core/                       # Thuật toán xử lý ảnh cốt lõi
│   │   ├── color_conversions.py    # Công thức RGB <-> CMY, CMYK, HSV bằng NumPy
│   │   ├── channel_analysis.py     # Tách kênh, Histogram, thống kê & nhận xét tự động
│   │   └── segmentation.py         # Phân đoạn ngưỡng màu RGB/HSV & chỉ số đánh giá
│   ├── gui/                        # Tầng điều khiển giao diện PyQt6
│   │   ├── main_window.py          # Nạp ui/main_window.ui và xử lý sự kiện (Signals/Slots)
│   │   ├── widgets.py              # ImageLabel (tự co giãn, bắt tọa độ chuột) & MplCanvas
│   │   └── help_texts.py           # Nội dung công thức và hướng dẫn hiển thị trên UI
│   └── utils/                      # Tiện ích đọc/ghi ảnh & sinh dữ liệu mẫu
│       ├── image_io.py             # Đọc/ghi ảnh hỗ trợ đường dẫn tiếng Việt (Unicode)
│       └── sample_generator.py     # Tự động tạo bộ ảnh mẫu và Ground Truth
├── tests/
│   ├── test_core.py                # Kiểm thử đơn vị cho các thuật toán lõi
│   └── test_gui.py                 # Kiểm thử nạp giao diện .ui và các luồng chức năng
├── main.py                         # Điểm khởi chạy chính của chương trình
├── requirements.txt                # Danh sách thư viện cần thiết
├── PHAN_TICH_DE_TAI.md             # Tài liệu phân tích đề tài và cơ sở lý thuyết
└── README.md                       # Hướng dẫn cài đặt và sử dụng
```

---

## 3. Hướng dẫn Cài đặt & Chạy Chương trình

### Bước 1: Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Bước 2: Khởi chạy ứng dụng
```bash
python main.py
```

### Bước 3: Chạy kiểm thử tự động (Tùy chọn)
```bash
python tests/test_core.py
python tests/test_gui.py
```

