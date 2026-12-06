# ############################################################################
# PHÂN CÔNG: TV2 (Hạ tầng giao diện). Văn bản công thức/hướng dẫn hiển thị trong menu Trợ giúp và trang 1.
# ############################################################################
"""
help_texts.py
=============
Các đoạn văn bản (HTML) hiển thị trên giao diện: mô tả trang, công thức,
hướng dẫn sử dụng và thông tin giới thiệu. Tách riêng để mã điều khiển gọn gàng.
"""

# (Tiêu đề, mô tả ngắn) của 4 trang chức năng – theo thứ tự trong menu bên trái
PAGES = [
    ("Chuyển đổi mô hình màu",
     "Chuyển ảnh RGB sang CMY / CMYK / HSV bằng công thức tự cài đặt và kiểm chứng khi chuyển ngược về RGB."),
    ("Phân tích kênh màu",
     "Tách và hiển thị từng kênh màu, xem Histogram, bảng thống kê và nhận xét tự động."),
    ("Phân đoạn theo ngưỡng màu",
     "Đặt ngưỡng trên RGB và HSV, so sánh trực tiếp mặt nạ và kết quả tách nền của hai phương pháp."),
    ("So sánh trên tập ảnh",
     "Áp dụng cùng một bộ ngưỡng cho toàn bộ tập ảnh và đánh giá định lượng RGB so với HSV."),
]

# Công thức hiển thị ở trang Chuyển đổi
FORMULAS = {
    "CMY": "<b>RGB → CMY:</b> C = 1 − R, M = 1 − G, Y = 1 − B<br>"
           "<b>CMY → RGB:</b> R = 1 − C, G = 1 − M, B = 1 − Y<br>"
           "<i>(R, G, B đã chuẩn hóa về [0, 1])</i>",
    "CMYK": "<b>RGB → CMYK:</b> K = 1 − max(R, G, B)<br>"
            "C = (1 − R − K) / (1 − K) &nbsp;(tương tự M, Y)<br>"
            "<b>CMYK → RGB:</b> R = (1 − C)(1 − K) ...",
    "HSV": "<b>RGB → HSV:</b> V = Cmax, S = Δ / Cmax<br>"
           "H = 60°·((G−B)/Δ mod 6) nếu Cmax = R;<br>"
           "60°·((B−R)/Δ + 2) nếu Cmax = G; 60°·((R−G)/Δ + 4) nếu Cmax = B",
}

DIFF_LEGEND = """
<b>Chú thích bản đồ sai khác</b><br>
<span style='color:#2ecc71; font-size:14pt'>■</span> Cả RGB và HSV cùng chọn<br>
<span style='color:#e74c3c; font-size:14pt'>■</span> Chỉ RGB chọn<br>
<span style='color:#3498db; font-size:14pt'>■</span> Chỉ HSV chọn<br>
<span style='color:#000000; font-size:14pt'>■</span> Không phương pháp nào chọn<br><br>
<span style='color:#64748b'>IoU = |A ∩ B| / |A ∪ B| (1.0 là trùng khớp hoàn toàn).
Ground truth chỉ có với bộ ảnh mẫu tự sinh.</span>
"""

GUIDE = """
<h2 style='color:#2563eb'>Hướng dẫn sử dụng Color Lab</h2>
<h3>0. Chọn ảnh</h3>
<ul>
<li>Chọn nhanh ảnh trong ô <b>“Ảnh đang xử lý”</b> trên thanh tiêu đề (ảnh lấy từ thư mục <code>dataset/</code>).</li>
<li>Hoặc bấm <b>📂 Mở ảnh...</b> (Ctrl+O) để mở ảnh bất kỳ từ máy tính.</li>
<li>Menu <b>Tệp → Chọn thư mục tập ảnh</b> để đổi tập ảnh dùng cho chức năng so sánh.</li>
</ul>
<h3>1. Chuyển đổi mô hình màu (Ctrl+1)</h3>
<ul>
<li>Chọn mô hình đích CMY / CMYK / HSV. Chương trình hiển thị biểu diễn giả màu, ảnh khôi phục và bản đồ sai số.</li>
<li>Bảng <b>Kiểm chứng</b> cho biết sai số khi chuyển RGB → X → RGB (MAE = 0 nghĩa là công thức đúng).</li>
<li>Rê chuột lên ảnh gốc để tra cứu giá trị một điểm ảnh ở cả 4 mô hình màu.</li>
</ul>
<h3>2. Phân tích kênh màu (Ctrl+2)</h3>
<ul>
<li>Chọn mô hình màu, chương trình tách từng kênh, vẽ Histogram và tính Mean / Std / Min / Max.</li>
<li>Chế độ <b>Giả màu</b> tô kênh theo ý nghĩa vật lý; chế độ <b>Mức xám</b> thể hiện cường độ thực.</li>
<li>Kênh H dùng thống kê vòng tròn và bỏ qua pixel xám (S hoặc V &lt; 15%).</li>
</ul>
<h3>3. Phân đoạn theo ngưỡng (Ctrl+3)</h3>
<ul>
<li>Chọn <b>màu mục tiêu</b> (preset) hoặc <b>nhấp chuột lên ảnh gốc</b> để tự tạo ngưỡng quanh màu đó.</li>
<li>Kéo thanh trượt để tinh chỉnh ngưỡng RGB và HSV; kết quả cập nhật ngay lập tức.</li>
<li>Nếu H min &gt; H max, dải Hue vòng qua 0° (dùng cho màu đỏ).</li>
<li>Bật <b>Lọc nhiễu hình thái học</b> để loại bỏ đốm nhỏ và lấp lỗ.</li>
<li>Bấm <b>💾 Lưu kết quả</b> (Ctrl+S) để lưu mặt nạ, ảnh tách nền và bộ ngưỡng.</li>
</ul>
<h3>4. So sánh trên tập ảnh (Ctrl+4)</h3>
<ul>
<li>Bấm <b>▶ Chạy so sánh</b> (F5): bộ ngưỡng hiện tại được áp dụng cho mọi ảnh trong tập.</li>
<li>Bảng kết quả gồm tỷ lệ pixel, số vùng liên thông, IoU so với ground truth, thời gian xử lý.</li>
<li>Nhấp đúp vào một dòng để mở ảnh đó ở trang Phân đoạn. Bấm <b>📄 Xuất CSV</b> để đưa vào báo cáo.</li>
</ul>
"""

ABOUT = """
<h2 style='color:#2563eb'>Color Lab</h2>
<p><b>Đề tài:</b> Chuyển đổi và phân tích ảnh theo các mô hình màu RGB, CMY, CMYK và HSV.<br>
<b>Môn học:</b> Xử lý ảnh và Thị giác máy tính.</p>
<p><b>Công nghệ:</b> Python, PyQt6 (giao diện thiết kế bằng Qt Designer – file .ui), NumPy, OpenCV, Matplotlib.</p>
<p>Toàn bộ công thức chuyển đổi mô hình màu được tự cài đặt bằng NumPy
(<code>src/core/color_conversions.py</code>); OpenCV chỉ dùng để đọc/ghi ảnh, phép toán
hình thái học và đối chiếu kết quả.</p>
"""

FORMULAS_FULL = """
<h2 style='color:#2563eb'>Công thức chuyển đổi mô hình màu</h2>
<p>Chuẩn hóa: R, G, B ∈ [0, 1] (chia giá trị 8 bit cho 255).</p>
<h3>RGB ↔ CMY</h3>
<p>C = 1 − R, &nbsp; M = 1 − G, &nbsp; Y = 1 − B<br>R = 1 − C, &nbsp; G = 1 − M, &nbsp; B = 1 − Y</p>
<h3>RGB ↔ CMYK</h3>
<p>K = 1 − max(R, G, B)<br>
C = (1 − R − K)/(1 − K), &nbsp; M = (1 − G − K)/(1 − K), &nbsp; Y = (1 − B − K)/(1 − K) &nbsp; (K = 1 ⇒ C = M = Y = 0)<br>
R = (1 − C)(1 − K), &nbsp; G = (1 − M)(1 − K), &nbsp; B = (1 − Y)(1 − K)</p>
<h3>RGB → HSV</h3>
<p>Cmax = max(R, G, B), &nbsp; Cmin = min(R, G, B), &nbsp; Δ = Cmax − Cmin<br>
H = 0 nếu Δ = 0<br>
H = 60° × ((G − B)/Δ mod 6) nếu Cmax = R<br>
H = 60° × ((B − R)/Δ + 2) nếu Cmax = G<br>
H = 60° × ((R − G)/Δ + 4) nếu Cmax = B<br>
S = 0 nếu Cmax = 0, ngược lại S = Δ / Cmax<br>
V = Cmax</p>
<h3>HSV → RGB</h3>
<p>C = V × S, &nbsp; X = C × (1 − |(H/60°) mod 2 − 1|), &nbsp; m = V − C<br>
(R', G', B') = (C, X, 0), (X, C, 0), (0, C, X), (0, X, C), (X, 0, C), (C, 0, X)
lần lượt với H thuộc các cung [0°, 60°), [60°, 120°), …, [300°, 360°)<br>
(R, G, B) = (R' + m, G' + m, B' + m)</p>
<h3>Phân đoạn theo ngưỡng</h3>
<p>Mask(x, y) = 1 nếu min<sub>i</sub> ≤ c<sub>i</sub>(x, y) ≤ max<sub>i</sub> với mọi kênh i; ngược lại 0.<br>
Với Hue: nếu H<sub>min</sub> &gt; H<sub>max</sub> thì điều kiện là H ≥ H<sub>min</sub> HOẶC H ≤ H<sub>max</sub>.</p>
"""

