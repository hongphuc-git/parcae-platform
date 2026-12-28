"""Page 2: Micro SimPy DES — 1F1B, Gantt 120s & Hierarchical NVLink Topology."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = ROOT / "results" / "raw"

st.title("🔬 Micro SimPy DES — 1F1B, Ring-AllReduce & Gantt 120s")


def load_json(name: str):
    p = RAW_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


exp1 = load_json("des_bubble_scaling.json")
exp2 = load_json("des_gantt_120s.json")
exp3 = load_json("des_vs_macro.json")
hier = load_json("des_hierarchical_topology.json")

t1, t2, t3 = st.tabs(["Exp 2: Gantt 120s (Preemption)", "Exp 1: 1F1B Analytical Match", "Exp 3 & NVLink Topology"])

STATE_COLORS = {
    "FWD": "#3b82f6",
    "BWD": "#1d4ed8",
    "BUBBLE": "#93c5fd",
    "ALLREDUCE": "#f59e0b",
    "BWD_REDUNDANT": "#ec4899",
    "MIG_INTRA": "#10b981",
    "MIG_INTER": "#059669",
    "CKPT_SAVE_LOAD": "#7c3aed",
    "ROLLBACK_WASTED": "#ef4444",
    "IDLE_UNUTIL": "#d1d5db",
}

with t1:
    if not exp2:
        st.warning("Chưa có `des_gantt_120s.json`. Hãy chạy `parallel_des.run_des_improvements`.")
    else:
        st.caption("8 GPU BERT-Large trong 120 giây: mất 2 GPU lúc t = 42s và mất thêm 1 GPU lúc t = 86s.")
        pol = st.selectbox("Chọn chính sách để xem Gantt từng GPU", list(exp2["policies"].keys()), index=2)
        p_info = exp2["policies"][pol]

        m1, m2, m3 = st.columns(3)
        m1.metric("Committed Steps", p_info["committed_steps"])
        m2.metric("Goodput", f"{p_info['goodput_tok_per_s']:,.1f} tok/s")
        m3.metric("Rollback %", f"{p_info['breakdown_pct'].get('ROLLBACK_WASTED', 0.0):.1f}%")

        # Downsample very dense compute events by merging contiguous tiny blocks per GPU/state if needed
        ev_df = pd.DataFrame(p_info["events"])
        if not ev_df.empty:
            if len(ev_df) > 1500:
                # Group small consecutive FWD/BWD/BUBBLE/ALLREDUCE steps into readable visual blocks
                ev_df["state_vis"] = ev_df["state"].replace({"FWD": "COMPUTE", "BWD": "COMPUTE", "BUBBLE": "COMPUTE"})
                merged = []
                for gid, grp in ev_df.sort_values("start_s").groupby("gpu_id"):
                    cur = None
                    for row in grp.itertuples():
                        if cur and cur["state"] == row.state_vis and abs(cur["end_s"] - row.start_s) < 0.05:
                            cur["end_s"] = row.end_s
                        else:
                            if cur:
                                merged.append(cur)
                            cur = {"GPU": f"GPU {gid}", "state": row.state_vis, "start_s": row.start_s, "end_s": row.end_s}
                    if cur:
                        merged.append(cur)
                vis_df = pd.DataFrame(merged)
                colors = {**STATE_COLORS, "COMPUTE": "#2563eb"}
            else:
                ev_df["GPU"] = ev_df["gpu_id"].apply(lambda g: f"GPU {g}")
                vis_df = ev_df
                colors = STATE_COLORS

            fig = go.Figure()
            for st_name, grp in vis_df.groupby("state"):
                fig.add_trace(
                    go.Bar(
                        name=st_name,
                        x=grp["end_s"] - grp["start_s"],
                        y=grp["GPU"],
                        base=grp["start_s"],
                        orientation="h",
                        marker_color=colors.get(st_name, "#64748b"),
                    )
                )
            fig.add_vline(x=42.0, line_dash="dash", line_color="red", annotation_text="Preempt -2 GPUs")
            fig.add_vline(x=86.0, line_dash="dash", line_color="red", annotation_text="Preempt -1 GPU")
            fig.update_layout(barmode="stack", height=400, xaxis_title="Simulation Time (s)", xaxis_range=[0, 120])
            st.plotly_chart(fig, use_container_width=True)

with t2:
    if not exp1:
        st.warning("Chưa có `des_bubble_scaling.json`.")
    else:
        df1 = pd.DataFrame(exp1["rows"])
        st.dataframe(df1, use_container_width=True, hide_index=True)

with t3:
    if not hier:
        st.warning("Chưa có `des_hierarchical_topology.json`.")
    else:
        df_h = pd.DataFrame(hier["rows"])
        st.dataframe(df_h, use_container_width=True, hide_index=True)
        fig_h = px.bar(
            df_h.melt(
                id_vars=["model", "trace", "policy"],
                value_vars=["macro_tok_s", "des_flat_tok_s", "des_hier_tok_s"],
                var_name="Simulator",
                value_name="Goodput (tok/s)",
            ),
            x="policy",
            y="Goodput (tok/s)",
            color="Simulator",
            facet_row="model",
            facet_col="trace",
            barmode="group",
            height=520,
        )
        st.plotly_chart(fig_h, use_container_width=True)
