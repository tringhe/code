# THÍ NGHIỆM SO SÁNH MLP VÀ VANILLA GNN TRÊN DỮ LIỆU CORA
# Dựa trên Chapter 5: Graph Neural Networks (Hands-On Graph Neural Networks Using Python)

--------------------------------------------------------------------------------
1. GIỚI THIỆU
--------------------------------------------------------------------------------
Dự án nhỏ này nhằm mục đích minh họa sự khác biệt và hiệu quả của việc sử dụng 
thông tin cấu trúc đồ thị trong các bài toán phân loại nút (Node Classification).

Chúng ta sẽ so sánh hai mô hình trên cùng một bộ dữ liệu (Cora):
1. MLP (Multilayer Perceptron): Chỉ sử dụng đặc trưng (features) của từng bài báo 
   để phân loại, bỏ qua hoàn toàn các mối liên kết trích dẫn.
2. Vanilla GNN (Graph Neural Network cơ bản): Sử dụng cả đặc trưng bài báo VÀ 
   thông tin trích dẫn (cấu trúc đồ thị) để phân loại.

--------------------------------------------------------------------------------
2. YÊU CẦU CÀI ĐẶT
--------------------------------------------------------------------------------
Để chạy được code này, bạn cần cài đặt các thư viện Python sau:

- PyTorch
- PyTorch Geometric
- Matplotlib
- Pandas
- Seaborn

Bạn có thể cài đặt nhanh bằng lệnh pip:
pip install torch torch-geometric matplotlib pandas seaborn

--------------------------------------------------------------------------------
3. CÁCH CHẠY CHƯƠNG TRÌNH
--------------------------------------------------------------------------------
B1. Đảm bảo bạn đang ở trong thư mục chứa file code (ví dụ: cora_experiment.py).
B2. Mở terminal hoặc command prompt.
B3. Chạy lệnh:

    python cora_experiment.py

--------------------------------------------------------------------------------
4. QUÁ TRÌNH THỰC HIỆN
--------------------------------------------------------------------------------
Khi chạy, chương trình sẽ tự động thực hiện các bước sau:
1. Tải bộ dữ liệu Cora về máy (nếu chưa có).
2. Tiền xử lý dữ liệu: 
   - Chuyển danh sách cạnh thành ma trận kề (Adjacency Matrix).
   - Thêm Self-loops (mỗi nút tự kết nối với chính nó).
3. Huấn luyện mô hình MLP trong 100 epochs và ghi lại độ chính xác.
4. Huấn luyện mô hình Vanilla GNN trong 100 epochs và ghi lại độ chính xác.
5. In kết quả so sánh ra màn hình.
6. Vẽ biểu đồ so sánh và lưu thành file ảnh 'so_sanh_ket_qua_cora.png'.

--------------------------------------------------------------------------------
5. KẾT QUẢ MONG ĐỢI
--------------------------------------------------------------------------------
Sau khi chạy xong, bạn sẽ thấy kết quả tương tự như sau:

- MLP Accuracy:         ~55-60%
- Vanilla GNN Accuracy: ~75-80%

Kết luận: GNN vượt trội hơn hẳn so với MLP vì nó tận dụng được thông tin 
"hàng xóm" (các bài báo trích dẫn nhau thường có cùng chủ đề).

--------------------------------------------------------------------------------
6. TÁC GIẢ & NGUỒN THAM KHẢO
--------------------------------------------------------------------------------
- Code gốc: PacktPublishing - Hands-On Graph Neural Networks Using Python (Chapter 5)
- Chỉnh sửa và đóng gói: [Tên của bạn]