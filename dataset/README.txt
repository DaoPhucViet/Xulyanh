BỘ ẢNH THỰC TẾ (tạo bởi src/utils/sample_generator.py từ ảnh chuẩn OpenCV)

01_keo_smarties_du_sang.png : Ảnh thực tế kẹo Smarties (5 màu) – ánh sáng chuẩn, có phản quang
02_keo_smarties_bong_do.png : Ảnh thực tế kẹo Smarties – có bóng râm che một nửa bàn
03_trai_cay_tuoi_du_sang.png : Ảnh thực tế đĩa trái cây tươi (Cam, Chanh, Chuối, Kiwi) – đủ sáng
04_trai_cay_bong_ram.png : Ảnh thực tế đĩa trái cây – bóng râm & ánh sáng vàng không đều
05_cau_thu_bong_da.png : Ảnh thực tế cầu thủ trên sân cỏ (Áo Đỏ-Xanh, Cỏ Xanh, Bóng Vàng)
06_khi_mandrill_tu_nhien.png : Ảnh thực tế khỉ Mandrill chuẩn Xử lý ảnh (Mũi Đỏ, Má Xanh, Mắt Cam)

Thư mục ground_truth/ chứa mặt nạ chuẩn <tên ảnh>_<màu>.png
(màu: red, green, blue, yellow, orange).

Ngoài ra dự án còn có sẵn 2 thư mục tập ảnh khác (chọn qua menu Tệp -> Chọn thư mục tập ảnh):
  - dataset_anh_tu_nhien_khac/ : Các ảnh thực tế khác (cam, bướm, nha đam, Lena...)
  - dataset_mo_phong/          : Bộ 5 ảnh hình học mô phỏng dưới 5 điều kiện sáng