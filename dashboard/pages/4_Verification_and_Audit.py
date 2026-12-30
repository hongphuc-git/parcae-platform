"""Phần 5 — Kiểm toán Dữ liệu Tự động, Giới hạn Phương pháp và Kết luận."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DASH_DIR = Path(__file__).resolve().parent.parent
if str(DASH_DIR) not in sys.path:
    sys.path.insert(0, str(DASH_DIR))

from ui_theme import render_header, render_metrics, render_note, render_page_nav, render_section, setup_page

setup_page("Phần 5 · Kiểm toán & Kết luận — Parcae")

MANIFEST_PATH = ROOT / "results" / "audit_manifest.json"

render_header(
    "PHẦN 5 TRÌNH BÀY · ĐỐI CHIẾU TÁI LẬP, GIỚI HẠN PHƯƠNG PHÁP VÀ KẾT LUẬN",
    "Kiểm toán Độc lập Toàn bộ Kết quả Thực nghiệm và Tổng kết Đóng góp",
    "Tổng hợp những kết luận rút ra từ quá trình tái hiện Parcae, ranh giới trung thực giữa mô phỏng và phần cứng thực tế, cùng bảng kiểm tra toàn vẹn 14 tệp dữ liệu gốc.",
)

render_section("5.1", "Tổng kết kết quả chính, 3 cải tiến kỹ thuật và ranh giới nghiên cứu")
st.markdown(
    """
    <div class="concept-grid">
        <div class="concept-card accent">
            <div class="concept-title">1. Giá trị cốt lõi của Parcae (Chuyển cấu hình trực tiếp)</div>
            <div class="concept-body">
                Tránh được chi phí hủy bước dở dang (<i>rollback</i>) của Varuna và không phải gánh 18%–20% tính toán dư thừa cố định như Bamboo; đặc biệt hiệu quả khi số Spot GPU giảm dưới độ sâu pipeline cố định <i>P</i>.
            </div>
        </div>
        <div class="concept-card">
            <div class="concept-title">2. Tổng kết 3 cải tiến mở rộng của nhóm</div>
            <div class="concept-body">
                <b>(1) ParcaeGuard (Phần 2.5):</b> Chặn dự báo ARIMA sai nhịp ở chế độ nhiễu gắt (<code>IID_30p</code>, <code>DIURNAL_WAVE</code>) và tăng <b>+8,7%</b> trên GPT-3 12h (đổi lại bảo thủ hơn trên chuỗi mượt GPT-2 12h).<br>
                <b>(2) Mạng 2 tầng NVLink/Ethernet (Phần 3.4):</b> Giảm mạnh nghẽn đồng bộ Ring-AllReduce so với mạng phẳng 10 Gb/s.<br>
                <b>(3) Elastic Gradient Accumulation (Phần 4):</b> Bảo toàn bất biến <b>Global Batch Size = 128</b> và khôi phục độ chính xác từ <b>82,8% → 100,0%</b> khi co giãn nhánh.
            </div>
        </div>
        <div class="concept-card muted">
            <div class="concept-title">3. Ranh giới trung thực của nghiên cứu</div>
            <div class="concept-body">
                Nhóm không thuê cụm 32 GPU V100 AWS thật để huấn luyện GPT-2/GPT-3 đầy đủ; tầng Vĩ mô và Vi mô dựa trên phát lại dấu vết AWS kết hợp bảng đo V100 công bố của tác giả, còn tầng thực nghiệm cập nhật trọng số thật được kiểm chứng trên mô hình MLP 3 tầng (6 tiến trình CPU Gloo).
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

render_section("5.2", "Bảng kiểm toán tự động 14 tệp dữ liệu thực nghiệm gốc")

if not MANIFEST_PATH.exists():
    st.warning("Chưa tìm thấy tệp `results/audit_manifest.json`. Hãy chạy `python tests/audit_all_results.py`.")
else:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_ok = bool(manifest.get("all_passed"))
    total_bytes = sum(rep.get("size_bytes", 0) for rep in manifest.get("files", {}).values())

    render_metrics(
        [
            ("Tệp kết quả đạt chuẩn", f"{manifest['total_passed']} / {manifest['total_expected']}", "Kiểm tra hữu hạn, không NaN / Inf"),
            ("Kiểm thử đơn vị & tích hợp", "18 kiểm thử", "17 cốt lõi + 1 PyTorch Gloo (khi có torch)"),
            ("Dung lượng kho kết quả", f"{total_bytes / 1024:.1f} KB", "Thư mục results/raw/"),
            ("Trạng thái kiểm chứng CI", "Đạt 100%" if all_ok else "Cần kiểm tra", "GitHub Actions tự động xác nhận"),
        ]
    )

    render_note(
        "<b>Các bất biến vật lý và toán học được kiểm tra tự động:</b> "
        "(1) Bảo toàn tổng thời gian <i>GPU-seconds</i> trên mọi lượt chạy vĩ mô (sai lệch ≤ 10⁻⁴); "
        "(2) Khớp công thức giải tích đường tới hạn <code>1F1B</code> của SimPy (sai số tương đối &lt; 10⁻⁹); "
        "(3) Tổng tỷ lệ phân rã thời gian trên biểu đồ Gantt 120 giây bằng 100%; "
        "(4) Tính nhân quả nghiêm ngặt của <code>ParcaeGuard</code> và bất biến <code>Global Batch Size = 128</code> trên PyTorch Gloo."
    )

    rows = [
        {
            "Tệp dữ liệu gốc (results/raw/)": fname,
            "Kết quả kiểm toán": "Đạt (PASS)" if rep["status"] == "PASS" else rep["status"],
            "Dung lượng (bytes)": rep.get("size_bytes", 0),
            "Ghi chú lỗi": ", ".join(rep.get("errors", [])) or "Không có",
        }
        for fname, rep in manifest["files"].items()
    ]
    st.dataframe(
        pd.DataFrame(rows),
        width="stretch",
        hide_index=True,
        column_config={
            "Dung lượng (bytes)": st.column_config.NumberColumn(format="%d"),
        },
    )

st.divider()
render_page_nav("app.py", label="← Quay về Phần 1: Trang mở đầu & Mô phỏng tương tác 32 GPU")
