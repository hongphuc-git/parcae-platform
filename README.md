# PARCAE Research Platform — Zero Cloud Cost

Nền tảng mô phỏng đa mức (Macro 32-GPU + Micro SimPy DES) và nguyên mẫu huấn luyện phân tán 6 CPU (PyTorch Gloo) dựa trên bài báo **Parcae (USENIX NSDI '24)** và báo cáo thực nghiệm **UET.CN3126**.

## Thử thu hồi GPU theo xác suất

Trên dashboard, vào **Macro Simulation → Nhập số và tính**. Hoặc chạy:

```bash
python -m simulator.probability_experiment --model gpt-1.5b --gpus 32 --minutes 60 --p-loss 0.03 --p-return 0.20 --seed 42 --output results/probability.json
```

Phút đầu bắt đầu với đủ GPU. Từ phút sau, mỗi GPU đang có được thử thu hồi độc lập với xác suất `p-loss`; chỉ những GPU đã thiếu từ đầu phút mới có thể được cấp lại với xác suất `p-return`. Xác suất có đơn vị theo GPU/phút, không phải xác suất mất cả cụm. Đây là giả định kiểm tra độ nhạy, không phải số đo AWS. Các chính sách Spot dùng chung lịch và cùng vị trí bị thu hồi; chúng có thể mất phần mô hình khác nhau do cách bố trí khác nhau. Seed tái tạo lịch; để kiểm tra nhiều tình huống, chạy với nhiều seed và lưu từng kết quả. Lịch AWS cũ không bị thay đổi.

Đầu ra JSON chứa số GPU, vị trí mất máy theo từng phút và kết quả Varuna, Bamboo, Parcae phản ứng/chủ động. Đây là mô phỏng vĩ mô, không chạy GPT-2 thật và không tắt phần cứng.

## Khởi chạy nhanh (Docker Compose)
```bash
docker compose build
docker compose --profile batch run --rm simulator
docker compose --profile batch run --rm training
docker compose up -d dashboard
# Truy cập http://localhost:8501
```

## Chạy trên Windows (Python 3.11–3.13)

Trong PowerShell tại thư mục dự án:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
# Tùy chọn nếu chạy nguyên mẫu 6-CPU PyTorch Gloo và bộ test đầy đủ:
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Mở [localhost:8501](http://localhost:8501). Không cần kích hoạt `.venv` hay cài trình biên dịch C. Nếu pip không tìm thấy gói dựng sẵn, kiểm tra phiên bản và kiến trúc Python trước khi cài tiếp.

## Chạy bằng Make (Python 3.11)
```bash
make all        # Chạy Macro + SimPy DES + 6-CPU Gloo + Audit 14 JSON + 15 Unit Tests
make dashboard  # Mở Streamlit tại http://localhost:8501
```
