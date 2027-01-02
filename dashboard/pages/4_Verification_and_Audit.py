"""Trang 5 — Phản biện, Tổng hợp 3 cải tiến, Kết luận, Kiểm toán 14 tệp JSON & Phụ lục Q&A."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DASH_DIR = Path(__file__).resolve().parent.parent
if str(DASH_DIR) not in sys.path:
    sys.path.insert(0, str(DASH_DIR))

from ui_theme import (
    render_header,
    render_metrics,
    render_note,
    render_numbered_rows,
    render_page_nav,
    render_qa_cards,
    render_section,
    render_source,
    render_styled_table,
    render_takeaway,
    setup_page,
)

setup_page("Phần 5 · Phản biện, Kiểm toán & Kết luận — Parcae")

RAW_DIR = ROOT / "results" / "raw"
MANIFEST_PATH = ROOT / "results" / "audit_manifest.json"


def _load_json(name: str):
    p = RAW_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


m12h = _load_json("macro_12h_guard.json")
mstress = _load_json("macro_guard_stress.json")
hier = _load_json("des_hierarchical_topology.json")
elastic = _load_json("gloo_elastic_accum.json")
pred_eval = _load_json("predictor_eval.json")

render_header(
    "08–10 / PHẢN BIỆN, KẾT LUẬN & PHỤ LỤC Q&A",
    "Phản biện Giới hạn, Tổng hợp 3 Cải tiến và Kiểm toán Độc lập",
    "Ranh giới trung thực giữa mô phỏng và phần cứng vật lý, bảng tổng hợp 3 đóng góp mở rộng, kiểm toán toàn vẹn 14 tệp kết quả gốc và bộ câu hỏi dự phòng.",
)

# --- 08 / CRITIQUE & LIMITATIONS (Slide 26 style) ---
render_section("08 / PHẢN BIỆN", "Giới hạn và ranh giới trung thực của nghiên cứu")
render_note(
    "<b style='color:#0f3466;font-size:1.08rem;'>Những giới hạn cần nêu rõ khi báo cáo:</b><br>"
    "• <b>Chưa chạy cụm GPU vật lý AWS:</b> Nhóm không thuê 32 GPU V100 thật để huấn luyện GPT-2/GPT-3 đầy đủ; tầng Vĩ mô và Vi mô dựa trên phát lại dấu vết AWS <code>p3trace</code> kết hợp bảng đo V100 công bố của tác giả.<br>"
    "• <b>Mô hình chi phí chuyển trạng thái <i>h<sub>t</sub></i>:</b> Được ước lượng từ số tham số × 12 byte (FP32 + 2 trạng thái optimizer), độ trễ P2P 10 Gb/s và thời gian khởi tạo/rendezvous — không thay thế bộ mô hình hóa bộ nhớ framework đầy đủ.<br>"
    "• <b>Kiểm chứng huấn luyện thật ở quy mô nhỏ:</b> Chạy trên 6 tiến trình CPU (PyTorch <code>gloo</code>) với mạng MLP 3 tầng và dữ liệu tổng hợp 512 mẫu để xác nhận đúng đắn cơ chế đồng bộ đạo hàm và co giãn lô.<br>"
    "• <b>Đánh đổi của ParcaeGuard:</b> Hoạt động bảo thủ hơn trên chuỗi mượt mà ARIMA dự báo khá tốt (như GPT-2 12 giờ), làm tăng tỷ lệ GPU chưa sử dụng."
)

# --- 09 / SUMMARY OF 3 IMPROVEMENTS (Slide 39 style) ---
render_section("09 / TỔNG HỢP CẢI TIẾN", "Tổng hợp kết quả 3 hướng cải tiến của nhóm")

g3_gain = "N/A"
if m12h:
    gp = m12h["results"]["gpt-6.7b"]["ParcaeGuard"]["mean_goodput"]
    pp = m12h["results"]["gpt-6.7b"]["Parcae-Proactive"]["mean_goodput"]
    rc_p = m12h["results"]["gpt-6.7b"]["Parcae-Proactive"]["breakdown_pct"]["reconfig"]
    rc_g = m12h["results"]["gpt-6.7b"]["ParcaeGuard"]["breakdown_pct"]["reconfig"]
    g3_gain = f"GPT-3 12h: +{100.0 * (gp - pp) / pp:.1f}% ({gp:,.0f} vs {pp:,.0f} tok/s); reconfig {rc_p:.1f}% → {rc_g:.1f}%"

hier_sum = "Giảm mạnh nghẽn đồng bộ Ring-AllReduce so với mạng phẳng 10 Gb/s"
if hier:
    bert_ha = next((r for r in hier["rows"] if r["model"] == "BERT-Large" and r["trace"] == "HA_DP" and r["policy"] == "Parcae-Proactive"), None)
    gpt_ha = next((r for r in hier["rows"] if r["model"] == "GPT-2 (1.5B)" and r["trace"] == "HA_DP" and r["policy"] == "Parcae-Proactive"), None)
    if bert_ha and gpt_ha:
        hier_sum = (
            f"BERT-Large HA_DP: lệch vs Vĩ mô {bert_ha['diff_flat_pct']:.1f}% → {bert_ha['diff_hier_pct']:.1f}%; "
            f"GPT-2 HA_DP đạt {gpt_ha['diff_hier_pct']:+.1f}% so với p3.2xlarge"
        )

el_sum = "Giữ bất biến Global Batch = 128"
if elastic:
    acc_no = elastic["runs"]["Parcae-NoAccum"]["final_accuracy_pct"]
    acc_el = elastic["runs"]["Parcae-ElasticAccum"]["final_accuracy_pct"]
    l1_no = elastic["l1_loss_vs_ondemand"]["Parcae-NoAccum"]
    l1_el = elastic["l1_loss_vs_ondemand"]["Parcae-ElasticAccum"]
    el_sum = f"Global Batch = 128 bất biến; Acc {acc_no:.1f}% → {acc_el:.1f}%; L1 Loss {l1_no:.5f} → {l1_el:.5f}"

render_styled_table(
    ["Hướng cải tiến", "Vấn đề giải quyết", "Kết quả chính đã đo"],
    [
        ["<strong>1. ParcaeGuard</strong><br>(Trang 2 · Mục 2.5)", "ARIMA dự báo sai nhịp khi biến động gắt hoặc mô hình chuyển đổi nặng", g3_gain],
        ["<strong>2. Mạng 2 tầng NVLink</strong><br>(Trang 3 · Mục 3.4)", "Giả định mạng phẳng 10 Gb/s chưa phản ánh cụm máy chủ 4 GPU/nút", hier_sum],
        ["<strong>3. Elastic Grad Accum</strong><br>(Trang 4 · Mục 4.2)", "Co nhánh D = 2 → D = 1 làm tụt một nửa Global Batch Size (128 → 64)", el_sum],
    ],
    align=["left", "left", "left"],
)
render_takeaway("Ba cải tiến xử lý xuyên suốt ba tầng: lập lịch vĩ mô (ParcaeGuard), mô hình mạng vi mô (NVLink 2 tầng) và tính đúng đắn tối ưu hóa (Elastic Gradient Accumulation).", tone="green")

# --- 10 / CONCLUSION & AUDIT (Slide 40 style) ---
render_section("10 / KẾT LUẬN & THẢO LUẬN", "Tổng kết đóng góp và kiểm toán độc lập")
render_numbered_rows(
    [
        ("1", "<b>Tái cấu hình trực tiếp theo Liveput</b> tránh được rollback nặng của Varuna và không phải gánh 18%–20% tính toán dư thừa cố định như Bamboo."),
        ("2", "Trên các đoạn dấu vết <b>AWS 1 giờ, 6 giờ và 12 giờ</b>, Parcae đạt chi phí mỗi 1M đơn vị thấp và ổn định với <b>0 rollback</b>; lợi thế càng rõ khi số máy giảm sâu dưới ngưỡng <i>P</i> của Bamboo."),
        ("3", "<b>Kiểm chứng hai tầng + thực nghiệm phân tán:</b> Bộ giải SimPy khớp công thức giải tích 1F1B (sai số &lt; 3 × 10⁻¹⁵); nguyên mẫu PyTorch Gloo xác nhận bảo toàn Global Batch Size = 128."),
        ("4", "<b>Thông điệp cốt lõi:</b> Trên hạ tầng Spot GPU biến động, tối ưu <i>tốc độ sống sót kỳ vọng (Liveput)</i> và kiểm soát rủi ro dự báo quan trọng không kém tối ưu tốc độ tĩnh."),
    ]
)

if not MANIFEST_PATH.exists():
    st.warning("Chưa tìm thấy tệp `results/audit_manifest.json`. Hãy chạy `python tests/audit_all_results.py`.")
else:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_ok = bool(manifest.get("all_passed"))
    total_bytes = sum(rep.get("size_bytes", 0) for rep in manifest.get("files", {}).values())

    render_metrics(
        [
            ("Tệp kết quả đạt chuẩn", f"{manifest['total_passed']} / {manifest['total_expected']}", "Hữu hạn, không NaN / Inf"),
            ("Kiểm thử tự động", "18 kiểm thử", "17 cốt lõi + 1 PyTorch Gloo (CI)"),
            ("Dung lượng kho kết quả", f"{total_bytes / 1024:.1f} KB", "Thư mục results/raw/"),
            ("Trạng thái kiểm chứng", "Đạt 100%" if all_ok else "Cần kiểm tra", "GitHub Actions CI xanh"),
        ]
    )

    with st.expander("Xem chi tiết bảng kiểm toán 14 tệp dữ liệu gốc (results/raw/)"):
        audit_rows = [
            [
                f"<code>{fname}</code>",
                "<strong style='color:#2f7d24;'>Đạt (PASS)</strong>" if rep["status"] == "PASS" else rep["status"],
                f"{rep.get('size_bytes', 0):,} B",
                ", ".join(rep.get("errors", [])) or "Không có",
            ]
            for fname, rep in manifest["files"].items()
        ]
        render_styled_table(
            ["Tệp dữ liệu gốc (results/raw/)", "Trạng thái", "Dung lượng", "Ghi chú lỗi"],
            audit_rows,
            align=["left", "center", "right", "left"],
        )

render_takeaway("Q&A — Cảm ơn thầy/cô và các bạn đã lắng nghe.", tone="blue")
render_source("Duan et al., Parcae (USENIX NSDI '24); kho mã kiểm chứng hongphuc-git/parcae-platform.")

# --- APPENDIX: ANTICIPATED Q&A (Slide 42 style) ---
render_section("PHỤ LỤC", "Câu hỏi dự phòng")

l1_note = "đường cơ sở giữ nguyên hiện trạng có sai số L1 thấp hơn nhẹ so với ARIMA(1,1,0)"
if pred_eval:
    ca = pred_eval["l1_errors"].get("CurrentAvailable", {})
    ar = pred_eval["l1_errors"].get("ARIMA", {})
    if ca and ar:
        l1_note = (
            f"<code>CurrentAvailable</code> đạt L1 = <b>{ca['2']['mean_l1']:.3f} / {ca['6']['mean_l1']:.3f} / {ca['12']['mean_l1']:.3f}</b> GPU, "
            f"thấp hơn nhẹ so với <code>ARIMA</code> (<b>{ar['2']['mean_l1']:.3f} / {ar['6']['mean_l1']:.3f} / {ar['12']['mean_l1']:.3f}</b> GPU) ở tầm nhìn 2 / 6 / 12 phút"
        )

render_qa_cards(
    [
        (
            "Câu 1: Liveput khác Throughput ở điểm nào và V là gì?",
            '<b>Throughput</b> là tốc độ khi cụm không mất máy nào. <b>Liveput = E<sub><span class="math-vec">v</span>~V</sub>[q(D<sub><span class="math-vec">v</span></sub>, P<sub><span class="math-vec">v</span></sub>)]</b> là tốc độ trung bình mà các nhánh còn nguyên vẹn giữ được khi có nguy cơ thu hồi. Trong đó <b><span class="math-vec">v</span></b> là một tình huống cụ thể GPU nào sống/mất, còn <b>V</b> là phân bố xác suất của các tình huống đó (được ước lượng bằng lấy mẫu Monte Carlo từ dự báo của ARIMA).',
        ),
        (
            "Câu 2: Bộ mô phỏng có thực sự huấn luyện GPT-2 / GPT-3 không?",
            "Không. Từ hồ sơ mô hình (<code>ModelSpec</code>), bộ mô phỏng chỉ trích xuất <b>bảng thông lượng thực nghiệm V100 q(D, P)</b>, số khối lớp, tổng số tham số và chi phí khởi tạo/rendezvous để tính thời gian chuyển cấu hình <i>h<sub>t</sub></i>. Phần huấn luyện cập nhật trọng số thật được kiểm chứng riêng trên 6 tiến trình PyTorch CPU Gloo với mạng MLP 3 tầng (Trang 4).",
        ),
        (
            "Câu 3: Tại sao không dùng ARIMA trực tiếp mà phải thêm ParcaeGuard?",
            f"Trên toàn chuỗi 708 phút AWS p3trace, {l1_note}. Ở các chế độ biến động nhiễu gắt (<code>IID_30p</code>, <code>DIURNAL_WAVE</code>), dự báo sai nhịp khiến Parcae-Proactive tụt dưới Parcae-Reactive. <b>ParcaeGuard</b> theo dõi sai số EWMA trực tuyến để chỉ bật chế độ chủ động khi ARIMA thực sự dự báo tốt hơn persistence.",
        ),
        (
            "Câu 4: Vì sao Bamboo đôi khi bị sụt về 0 hoàn toàn?",
            "Bamboo duy trì độ sâu pipeline cố định <i>P</i> (ví dụ GPT-3 6.7B đặt <code>P = 23</code>) và tính dư 18%–20% để chịu lỗi từng máy. Khi số Spot GPU khả dụng tụt xuống dưới <i>P</i> (như ở đoạn dấu vết <code>LA_SP</code> có trung bình 14,6 GPU), Bamboo không thể lập nổi dù chỉ 1 nhánh nên bị đình trệ về 0.",
        ),
    ]
)

st.divider()
render_page_nav("app.py", label="← Quay về Trang 1: Bìa, Mục lục 10 phần & Mô phỏng tương tác 32 GPU")
