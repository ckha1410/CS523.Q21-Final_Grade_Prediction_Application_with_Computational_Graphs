🎓 Hệ thống AI: Dự đoán Điểm Cuối Kỳ (AI Score Predictor)

Một ứng dụng Web tương tác được xây dựng nhằm mục đích dự báo kết quả học tập (Hồi quy tuyến tính) và minh họa trực quan quá trình học máy thông qua Đồ thị tính toán (Computational Graph).

Dự án này không sử dụng các thư viện Machine Learning có sẵn (như Scikit-learn), mà tự xây dựng thuật toán Gradient Descent từ đầu (from scratch) để đóng vai trò như một phòng thí nghiệm ảo (Virtual Lab), giúp người dùng hiểu rõ bản chất "Hộp trắng" (White-box AI) của quá trình tối ưu hóa.

🚀 Tính năng nổi bật

Huấn luyện Mô hình linh hoạt: Tải lên dataset .xlsx tùy chỉnh, thiết lập siêu tham số (Learning Rate, Epochs) và theo dõi thuật toán tìm kiếm trọng số (Weight, Bias).

Dự đoán tức thời (Inference): Nhập điểm giữa kỳ để hệ thống suy luận điểm cuối kỳ, kèm theo công thức toán học minh bạch.

Trực quan hóa Dữ liệu: Tự động sinh biểu đồ phân tán (Scatter plot) với đường Hồi quy và đường cong biểu diễn sự suy giảm của Hàm mất mát (Loss Curve).

🕸️ Mô phỏng Đồ thị Tính toán (Độc đáo): Tính năng Trace cho phép nhập một cặp điểm, sau đó sinh hoạt ảnh (Animation) luồng dữ liệu chạy qua Đồ thị có hướng (DAG), kết hợp với bảng đạo hàm chi tiết (Forward Pass & Backward Pass) được kết xuất bằng LaTeX.

🛠️ Công nghệ sử dụng

Backend & Core AI: Python, Flask, NumPy, Pandas.

Trực quan hóa (Graphics): Matplotlib (Đồ thị), NetworkX (Mạng Nút/Cạnh).

Frontend: HTML5, CSS3, Bootstrap 5, SweetAlert2, MathJax.

⚙️ Hướng dẫn Cài đặt & Khởi chạy

Chỉ cần vài thao tác đơn giản để chạy ứng dụng trên máy tính (Localhost) của bạn.

1. Yêu cầu hệ thống

Python 3.8+

2. Cài đặt thư viện phụ thuộc
Mở Terminal/Command Prompt tại thư mục dự án và chạy lệnh:

pip install flask pandas numpy matplotlib networkx openpyxl


3. Khởi chạy Server

python main.py


Sau đó, mở trình duyệt và truy cập vào: http://127.0.0.1:5000

📂 Cấu trúc thư mục

/
├── main.py                # Mã nguồn Backend & Logic Machine Learning (Core)
├── TRAIN2.xlsx            # Tập dữ liệu mẫu (Cột 1: Cuối kỳ, Cột 2: Giữa kỳ)
└── templates/
    └── index.html         # Giao diện Frontend


🧮 Cốt lõi Toán học

Hệ thống hoạt động dựa trên mô hình Hồi quy tuyến tính đơn biến:

Dự đoán (Forward Pass): $\hat{y} = w \cdot x + b$

Hàm mất mát (Loss Function - MSE): $\mathcal{L} = \frac{1}{N} \sum (\hat{y} - y)^2$

Tối ưu hóa (Backward Pass): Áp dụng Quy tắc chuỗi (Chain Rule) trên đồ thị tính toán để tính $\frac{\partial \mathcal{L}}{\partial w}$ và $\frac{\partial \mathcal{L}}{\partial b}$, sau đó cập nhật trọng số bằng thuật toán Gradient Descent.