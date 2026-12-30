"""Phần 4 — Thực nghiệm Huấn luyện Phân tán 6 Tiến trình CPU (PyTorch Gloo) & Tích lũy Gradient Co giãn."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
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
    render_header,
    render_metrics,
    render_note,
    render_page_nav,
    render_plotly,
    render_section,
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
    "PHẦN 4 TRÌNH BÀY · KIỂM CHỨNG CƠ CHẾ TRÊN PYTORCH DISTRIBUTED (GLOO)",
    "Thực nghiệm Chuyển Cấu hình trên 6 Tiến trình CPU và Tích lũy Gradient Co giãn",
    "Kiểm tra tính đúng đắn toán học của việc ghép trọng số, đồng bộ đạo hàm thật và bảo toàn kích thước lô toàn cục (Global Batch Size) khi số nhánh song song thay đổi.",
)

if not conv or not elastic:
    st.warning("Chưa tìm thấy tệp dữ liệu thực nghiệm 6-CPU Gloo.")
else:
    render_section("4.1", "Vai trò kiểm chứng và Cải tiến 3 (Elastic Gradient Accumulation)")
    render_note(
        "<b>Nguồn: Kết quả JSON dựng sẵn (<code>gloo_6cpu_convergence.json</code> & <code>gloo_elastic_accum.json</code>) · Ranh giới phương pháp:</b> "
        "Hai tầng mô phỏng Vĩ mô và Vi mô chỉ tính toán thời gian và sản lượng, không cập nhật trọng số mạng nơ-ron. "
        "Do đó nhóm xây dựng nguyên mẫu 6 tiến trình PyTorch (backend <code>gloo</code> trên CPU) thực thi lan truyền xuôi/ngược và cập nhật trọng số thật trên "
        "<b>mạng MLP 3 tầng</b> (<code>Stage0Net → Stage1Net → Stage2Net</code>, chia theo <i>P = 3</i> tầng × <i>D = 2</i> nhánh = 6 tiến trình CPU; "
        "tập dữ liệu phân loại tổng hợp <b>512 mẫu, 32 đặc trưng, 4 lớp</b> trong <code>multi_cpu_prototype/dist_runtime.py</code>).<br>"
        "<b>Cải tiến 3:</b> Khi cụm bị thu hồi làm số nhánh giảm từ <i>D = 2</i> xuống <i>D = 1</i>, nếu giữ nguyên số micro-batch mỗi nhánh thì <i>Global Batch Size</i> bị tụt một nửa (từ 128 xuống 64), làm lệch quỹ đạo tối ưu hóa (độ chính xác cuối của Parcae giảm còn <b>82,8%</b>). "
        "Cơ chế <b>Elastic Gradient Accumulation</b> tự động nhân đôi số bước tích lũy gradient trước mỗi lần <code>optimizer.step()</code> để giữ bất biến <b>Global Batch Size = 128</b> và khôi phục độ chính xác <b>100,0%</b>."
    )

    el_run = elastic["runs"].get("Parcae-ElasticAccum", {})
    no_run = elastic["runs"].get("Parcae-NoAccum", {})
    od_run = elastic["runs"].get("On-Demand", {})
    l1_el = elastic["l1_loss_vs_ondemand"].get("Parcae-ElasticAccum", 0.0)
    l1_no = elastic["l1_loss_vs_ondemand"].get("Parcae-NoAccum", 0.0)

    render_metrics(
        [
            ("Global Batch (Có bù tích lũy)", str(el_run.get("unique_global_batches", [128])), "Bất biến 128 mẫu / bước qua mọi lần co giãn"),
            ("Global Batch (Không bù)", str(no_run.get("unique_global_batches", [])), "Bị sụt xuống 64 mẫu khi mất nhánh"),
            ("Độ lệch L1 Loss (ElasticAccum)", f"{l1_el:.5f}", f"Accuracy cuối: {el_run.get('final_accuracy_pct', 0.0):.1f}%"),
            ("Độ lệch L1 Loss (NoAccum)", f"{l1_no:.5f}", f"On-Demand chuẩn: {od_run.get('final_accuracy_pct', 0.0):.1f}%"),
        ]
    )

    render_section("4.2", "Đối chiếu Parcae vs Checkpoint-Restart và tác động của Elastic Gradient Accumulation")

    st.markdown("**1. Đối chiếu cơ chế chịu lỗi thực tế trên 6 tiến trình CPU (`gloo_6cpu_convergence.json`)**")
    conv_rows = []
    for cname, cr in conv["runs"].items():
        ms = cr.get("migration_stats", {})
        conv_rows.append(
            {
                "Phương án": cname,
                "Thời gian (s)": round(cr["elapsed_s"], 2),
                "Thông lượng (mẫu/s)": round(cr["throughput_samples_per_s"], 1),
                "Rollback": int(ms.get("rollbacks", 0)),
                "P2P (MB)": round(float(ms.get("inter_mb", 0.0)), 3),
                "Ckpt (MB)": round(float(ms.get("ckpt_mb", 0.0)), 3),
                "Acc cuối (%)": round(cr["final_accuracy_pct"], 1),
            }
        )
    st.dataframe(pd.DataFrame(conv_rows), width="stretch", hide_index=True)

    st.markdown("**2. Kiểm chứng bất biến Global Batch Size = 128 với Elastic Gradient Accumulation (`gloo_elastic_accum.json`)**")
    rows = []
    for name, r in elastic["runs"].items():
        l1 = 0.0 if name == "On-Demand" else elastic["l1_loss_vs_ondemand"].get(name, 0.0)
        rows.append(
            {
                "Chế độ": name,
                "Thời gian (s)": round(r["elapsed_s"], 2),
                "Thông lượng (mẫu/s)": round(r["throughput_samples_per_s"], 1),
                "Global Batch": str(r["unique_global_batches"]),
                "Acc cuối (%)": round(r["final_accuracy_pct"], 1),
                "Loss cuối": round(r["final_loss"], 4),
                "L1 Loss vs OD": round(l1, 5),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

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

st.divider()
render_page_nav(
    "pages/4_Verification_and_Audit.py",
    label="Tiếp theo — Phần 5: Kiểm toán Độc lập 14 Tệp Kết quả, Giới hạn Nghiên cứu & Kết luận →",
)
