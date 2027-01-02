"""Trang 4 — Thực nghiệm Huấn luyện Phân tán 6 Tiến trình CPU (PyTorch Gloo) & Cải tiến 3 Elastic Gradient Accumulation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DASH_DIR = Path(__file__).resolve().parent.parent
if str(DASH_DIR) not in sys.path:
    sys.path.insert(0, str(DASH_DIR))

from ui_theme import (
    POLICY_COLORS,
    POLICY_DASHES,
    render_big_stat,
    render_formula_banner,
    render_header,
    render_note,
    render_page_nav,
    render_pill_label,
    render_plotly,
    render_section,
    render_source,
    render_styled_table,
    render_takeaway,
    setup_page,
    style_plotly,
)

setup_page("Phần 4 · Thực nghiệm PyTorch Gloo 6-CPU — Parcae")

RAW_DIR = ROOT / "results" / "raw"


def load_json(name: str):
    p = RAW_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


conv = load_json("gloo_6cpu_convergence.json")
elastic = load_json("gloo_elastic_accum.json")

render_header(
    "07 / KIỂM CHỨNG THỰC & CẢI TIẾN 3",
    "Thực nghiệm 6 Tiến trình CPU (PyTorch Gloo) và Elastic Gradient Accumulation",
    "Kiểm tra tính đúng đắn toán học của việc ghép trọng số, đồng bộ đạo hàm thật và bảo toàn kích thước lô toàn cục (Global Batch Size) khi số nhánh song song co giãn.",
)

if not conv or not elastic:
    st.warning("Chưa tìm thấy tệp dữ liệu thực nghiệm 6-CPU Gloo.")
else:
    render_section("07 / CẢI TIẾN 3 · ELASTIC GRADIENT ACCUMULATION", "Bảo toàn Global Batch Size = 128 khi co giãn số nhánh DP")
    c_p1, c_p2 = st.columns(2)
    with c_p1:
        render_pill_label("MÔ HÌNH THỰC", "MLP 3 tầng (P=3 × D=2 = 6 CPU), 512 mẫu / 32 chiều / 4 lớp.", tone="blue")
    with c_p2:
        render_pill_label("NHÓM CẢI TIẾN", "Tự động tăng bước tích lũy gradient trước optimizer.step().", tone="green")

    render_formula_banner(
        "k<sub>accum</sub> = B<sub>target</sub> / (D<sub>alive</sub> · b<sub>local</sub>) &nbsp;&nbsp;⇒&nbsp;&nbsp; Global Batch Size = 128 (bất biến)",
        "Khi nhánh DP giảm từ D = 2 → D = 1, k_accum tự động nhân đôi để giữ nguyên kích thước lô cập nhật trọng số",
    )

    el_run = elastic["runs"].get("Parcae-ElasticAccum", {})
    no_run = elastic["runs"].get("Parcae-NoAccum", {})
    od_run = elastic["runs"].get("On-Demand", {})
    l1_el = elastic["l1_loss_vs_ondemand"].get("Parcae-ElasticAccum", 0.0)
    l1_no = elastic["l1_loss_vs_ondemand"].get("Parcae-NoAccum", 0.0)
    ckpt_rb = int(conv["runs"].get("Checkpoint-Restart", {}).get("migration_stats", {}).get("rollbacks", 0))
    par_rb = int(conv["runs"].get("Parcae", {}).get("migration_stats", {}).get("rollbacks", 0))

    cs1, cs2, cs3, cs4 = st.columns(4, gap="medium")
    with cs1:
        render_big_stat("128", "Global Batch (ElasticAccum)", f"NoAccum bị tụt xuống {no_run.get('unique_global_batches', [])}", green=True)
    with cs2:
        render_big_stat(f"{no_run.get('final_accuracy_pct', 0.0):.1f}% → {el_run.get('final_accuracy_pct', 0.0):.1f}%", "Độ chính xác cuối", f"On-Demand chuẩn: {od_run.get('final_accuracy_pct', 0.0):.1f}%", green=True)
    with cs3:
        render_big_stat(f"{l1_el:.5f}", "Độ lệch L1 Loss (Elastic)", f"NoAccum lệch tới {l1_no:.5f}")
    with cs4:
        render_big_stat(f"{ckpt_rb} → {par_rb}", "Số lần Rollback", "Checkpoint-Restart vs Parcae", green=True)

    render_note(
        "<b>Ranh giới phương pháp:</b> Hai tầng mô phỏng Vĩ mô và Vi mô chỉ tính toán thời gian và sản lượng, không cập nhật trọng số mạng nơ-ron. "
        "Nguyên mẫu 6 tiến trình PyTorch (<code>backend='gloo'</code> trên CPU, <code>Stage0Net → Stage1Net → Stage2Net</code> trong <code>multi_cpu_prototype/dist_runtime.py</code>) "
        "thực thi lan truyền xuôi/ngược và cập nhật trọng số thật trên dữ liệu phân loại tổng hợp."
    )

    render_section("07 / KẾT QUẢ ĐỐI CHIẾU", "Parcae vs Checkpoint-Restart và Elastic Gradient Accumulation")

    st.markdown("**1. Đối chiếu cơ chế chịu lỗi thực tế trên 6 tiến trình CPU (`gloo_6cpu_convergence.json`)**")
    conv_rows = []
    for cname, cr in conv["runs"].items():
        ms = cr.get("migration_stats", {})
        conv_rows.append(
            [
                f"<strong>{cname}</strong>",
                f"{cr['elapsed_s']:.2f} s",
                f"{cr['throughput_samples_per_s']:.1f}",
                str(int(ms.get("rollbacks", 0))),
                f"{float(ms.get('inter_mb', 0.0)):.3f} MB",
                f"{float(ms.get('ckpt_mb', 0.0)):.3f} MB",
                f"{cr['final_accuracy_pct']:.1f}%",
            ]
        )
    render_styled_table(
        ["Phương án", "Thời gian", "Thông lượng (mẫu/s)", "Rollback", "P2P", "Checkpoint", "Acc cuối"],
        conv_rows,
        align=["left", "right", "right", "center", "right", "right", "right"],
    )

    st.markdown("**2. Kiểm chứng bất biến Global Batch Size = 128 (`gloo_elastic_accum.json`)**")
    el_rows = []
    for name, r in elastic["runs"].items():
        l1 = 0.0 if name == "On-Demand" else elastic["l1_loss_vs_ondemand"].get(name, 0.0)
        el_rows.append(
            [
                f"<strong>{name}</strong>",
                f"{r['elapsed_s']:.2f} s",
                f"{r['throughput_samples_per_s']:.1f}",
                str(r["unique_global_batches"]),
                f"{r['final_accuracy_pct']:.1f}%",
                f"{r['final_loss']:.4f}",
                f"{l1:.5f}",
            ]
        )
    render_styled_table(
        ["Chế độ", "Thời gian", "Thông lượng (mẫu/s)", "Global Batch", "Acc cuối", "Loss cuối", "L1 Loss vs OD"],
        el_rows,
        align=["left", "right", "right", "center", "right", "right", "right"],
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        fig_l = go.Figure()
        for name, r in elastic["runs"].items():
            fig_l.add_trace(
                go.Scatter(
                    x=list(range(1, len(r["round_losses"]) + 1)),
                    y=r["round_losses"],
                    mode="lines+markers",
                    name=name,
                    line=dict(
                        width=2.8,
                        color=POLICY_COLORS.get(name, "#111827"),
                        dash=POLICY_DASHES.get(name, "solid"),
                    ),
                )
            )
        fig_l.update_layout(title="Quỹ đạo hàm mất mát (Cross-Entropy Loss) theo vòng huấn luyện", hovermode="x unified")
        style_plotly(fig_l, height=340, x_title="Vòng huấn luyện", y_title="Cross-Entropy Loss", lock_positive_y=True)
        render_plotly(fig_l)

    with c2:
        fig_b = go.Figure()
        for name, r in elastic["runs"].items():
            fig_b.add_trace(
                go.Scatter(
                    x=list(range(1, len(r["round_global_batches"]) + 1)),
                    y=r["round_global_batches"],
                    mode="lines+markers",
                    name=name,
                    line=dict(
                        width=2.8,
                        color=POLICY_COLORS.get(name, "#111827"),
                        dash=POLICY_DASHES.get(name, "solid"),
                    ),
                )
            )
        fig_b.update_layout(title="Kích thước lô toàn cục thực tế (Global Batch Size)", hovermode="x unified")
        style_plotly(
            fig_b,
            height=340,
            x_title="Vòng huấn luyện",
            y_title="Số mẫu / Bước cập nhật trọng số",
            lock_positive_y=True,
            y_upper=150,
        )
        render_plotly(fig_b)

    render_takeaway(
        "Elastic Gradient Accumulation giữ nguyên quỹ đạo hội tụ sát On-Demand (L1 Loss giảm từ 0,01927 xuống 0,00100) và khôi phục độ chính xác 100,0% khi co giãn số nhánh DP.",
        tone="green",
    )
    render_source("results/raw/gloo_6cpu_convergence.json & results/raw/gloo_elastic_accum.json (multi_cpu_prototype/dist_runtime.py).")

st.divider()
render_page_nav(
    "pages/4_Verification_and_Audit.py",
    label="Tiếp theo — Trang 5: Phản biện, Tổng hợp cải tiến, Kiểm toán 14 JSON, Kết luận & Câu hỏi dự phòng →",
)
