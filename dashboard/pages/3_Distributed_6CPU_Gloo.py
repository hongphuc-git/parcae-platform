"""Page 3: 6-CPU PyTorch Gloo Convergence & Elastic Gradient Accumulation."""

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
    render_callout,
    render_hero,
    render_kpis,
    render_plotly,
    setup_page,
    style_plotly,
)

setup_page("Kiểm chứng 6-CPU PyTorch Gloo · PARCAE", "🧠")

RAW_DIR = ROOT / "results" / "raw"


def load_json(name: str):
    p = RAW_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


conv = load_json("gloo_6cpu_convergence.json")
elastic = load_json("gloo_elastic_accum.json")

render_hero(
    "KIỂM CHỨNG CƠ CHẾ HUẤN LUYỆN THẬT · PYTORCH DISTRIBUTED (GLOO)",
    "🧠 Nguyên mẫu 6 tiến trình CPU: Hội tụ & Tích lũy Gradient co giãn",
    "Kiểm tra tính đúng đắn của phép truyền/ghép trọng số, đồng bộ gradient thật và cơ chế bù số bước tích lũy khi số nhánh dữ liệu co giãn D = 2 ↔ 1.",
)

if not conv or not elastic:
    st.warning("Chưa có dữ liệu 6-CPU Gloo. Hãy chạy `multi_cpu_prototype.run_elastic_accum_eval`.")
else:
    render_callout(
        "<b>Vì sao cần tầng kiểm chứng này?</b> Hai mức mô phỏng Vĩ mô và SimPy không tính đạo hàm thật. "
        "Tại đây, PyTorch thực thi lan truyền xuôi/ngược và cập nhật trọng số thật trên 6 tiến trình. "
        "Khi số nhánh giảm từ <b>D = 2 xuống D = 1</b>, cải tiến <b>Elastic Gradient Accumulation</b> tự động tăng gấp đôi số bước tích lũy để giữ bất biến <b>Global Batch Size = 128</b>."
    )

    el_run = elastic["runs"].get("Parcae-ElasticAccum", {})
    no_run = elastic["runs"].get("Parcae-NoAccum", {})
    od_run = elastic["runs"].get("On-Demand", {})
    l1_el = elastic["l1_loss_vs_ondemand"].get("Parcae-ElasticAccum", 0.0)
    l1_no = elastic["l1_loss_vs_ondemand"].get("Parcae-NoAccum", 0.0)

    render_kpis(
        [
            ("Global Batch (ElasticAccum)", str(el_run.get("unique_global_batches", [128])), "Giữ cố định 128 mẫu/bước", "#10b981"),
            ("Độ chính xác cuối", f"{el_run.get('final_accuracy_pct', 0.0):.1f}%", f"On-Demand: {od_run.get('final_accuracy_pct', 0.0):.1f}%", "#38bdf8"),
            ("Độ lệch L1 Loss (Có bù lô)", f"{l1_el:.5f}", "Bám sát quỹ đạo On-Demand", "#a855f7"),
            ("Độ lệch L1 Loss (Không bù)", f"{l1_no:.5f}", f"Batch tụt ở {no_run.get('unique_global_batches', [])}", "#f59e0b"),
        ]
    )

    rows = []
    for name, r in elastic["runs"].items():
        l1 = 0.0 if name == "On-Demand" else elastic["l1_loss_vs_ondemand"].get(name, 0.0)
        rows.append(
            {
                "Chế độ chạy 6-CPU": name,
                "Thời gian chạy (s)": round(r["elapsed_s"], 2),
                "Thông lượng (mẫu/s)": round(r["throughput_samples_per_s"], 1),
                "Tập Global Batch ghi nhận": str(r["unique_global_batches"]),
                "Accuracy cuối (%)": round(r["final_accuracy_pct"], 1),
                "Loss cuối": round(r["final_loss"], 4),
                "Sai khác L1 Loss vs On-Demand": round(l1, 5),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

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
                    line=dict(width=2.5, color=POLICY_COLORS.get(name)),
                )
            )
        fig_l.update_layout(title="Quỹ đạo hàm mất mát (Cross-Entropy Loss) qua từng vòng", hovermode="x unified")
        style_plotly(fig_l, height=350, x_title="Vòng huấn luyện", y_title="Cross-Entropy Loss", lock_positive_y=True)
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
                    line=dict(width=2.5, color=POLICY_COLORS.get(name)),
                )
            )
        fig_b.update_layout(title="Kích thước lô toàn cục thực tế (Global Batch Size)", hovermode="x unified")
        style_plotly(
            fig_b,
            height=350,
            x_title="Vòng huấn luyện",
            y_title="Số mẫu / Bước cập nhật Optimizer",
            lock_positive_y=True,
            y_upper=150,
        )
        render_plotly(fig_b)
