"""Page 3: 6-CPU PyTorch Gloo Convergence & Elastic Gradient Accumulation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = ROOT / "results" / "raw"

st.title("🧠 6-CPU PyTorch Gloo — Convergence & Elastic Grad Accum")


def load_json(name: str):
    p = RAW_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


conv = load_json("gloo_6cpu_convergence.json")
elastic = load_json("gloo_elastic_accum.json")

if not conv or not elastic:
    st.warning("Chưa có dữ liệu 6-CPU Gloo. Hãy chạy `multi_cpu_prototype.run_elastic_accum_eval`.")
else:
    st.subheader("Cải tiến 3: Bảo toàn Global Batch Size = 128 qua các lần co giãn D = 2 ↔ 1")
    rows = []
    for name, r in elastic["runs"].items():
        l1 = 0.0 if name == "On-Demand" else elastic["l1_loss_vs_ondemand"].get(name, 0.0)
        rows.append(
            {
                "Chế độ 6-CPU": name,
                "Thời gian (s)": round(r["elapsed_s"], 2),
                "Throughput (samples/s)": round(r["throughput_samples_per_s"], 1),
                "Global Batch Set": str(r["unique_global_batches"]),
                "Accuracy (%)": round(r["final_accuracy_pct"], 1),
                "Final Loss": round(r["final_loss"], 4),
                "L1 Loss vs On-Demand": round(l1, 5),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_l = go.Figure()
        for name, r in elastic["runs"].items():
            fig_l.add_trace(go.Scatter(y=r["round_losses"], mode="lines+markers", name=name))
        fig_l.update_layout(title="Per-Round Cross-Entropy Loss", xaxis_title="Training Round", yaxis_title="Loss")
        st.plotly_chart(fig_l, use_container_width=True)
    with c2:
        fig_b = go.Figure()
        for name, r in elastic["runs"].items():
            fig_b.add_trace(go.Scatter(y=r["round_global_batches"], mode="lines+markers", name=name))
        fig_b.update_layout(title="Effective Global Batch Size", xaxis_title="Training Round", yaxis_title="Samples / Optimizer Step", yaxis_range=[0, 150])
        st.plotly_chart(fig_b, use_container_width=True)
