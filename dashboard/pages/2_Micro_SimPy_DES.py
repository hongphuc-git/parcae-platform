"""Page 2: Micro SimPy DES — Interactive Live 1F1B Step, Gantt 120s & Hierarchical NVLink Topology."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DASH_DIR = Path(__file__).resolve().parent.parent
if str(DASH_DIR) not in sys.path:
    sys.path.insert(0, str(DASH_DIR))

from parallel_des.engine import simulate_single_step_1f1b
from parallel_des.topology import FLAT_10G_TOPOLOGY, HIERARCHICAL_NVLINK_TOPOLOGY
from parallel_des.workload import WORKLOAD_SPECS
from ui_theme import (
    render_callout,
    render_hero,
    render_kpis,
    render_plotly,
    setup_page,
    style_plotly,
)

setup_page("Mô phỏng Vi mô SimPy DES · PARCAE", "🔬")

RAW_DIR = ROOT / "results" / "raw"


def load_json(name: str):
    p = RAW_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


exp1 = load_json("des_bubble_scaling.json")
exp2 = load_json("des_gantt_120s.json")
hier = load_json("des_hierarchical_topology.json")

STATE_COLORS = {
    "FWD": "#38bdf8",
    "BWD": "#2563eb",
    "BUBBLE": "#475569",
    "ALLREDUCE": "#f59e0b",
    "BWD_REDUNDANT": "#ec4899",
    "MIG_INTRA": "#10b981",
    "MIG_INTER": "#059669",
    "CKPT_SAVE_LOAD": "#a855f7",
    "ROLLBACK_WASTED": "#ef4444",
    "IDLE_UNUTIL": "#334155",
}

render_hero(
    "MỨC VI MÔ · SỰ KIỆN RỜI RẠC SIMPY 4.1.2 (THANG DƯỚI GIÂY)",
    "🔬 Mô phỏng Vi mô: Lịch 1F1B, Ring-AllReduce & Ngắt giữa bước",
    "Giải thích điều gì xảy ra bên trong từng bước huấn luyện: thời gian chờ pipeline (bubble), truyền kích hoạt P2P, đồng bộ gradient và tổn thất khi bị thu hồi máy ngay giữa lô.",
)

t0, t1, t2, t3 = st.tabs(
    [
        "⚡ Chạy thử 1 bước 1F1B trực tiếp",
        "🛑 Gantt 120s (Ngắt giữa bước)",
        "📐 Đối chiếu công thức giải tích",
        "🖧 Mạng NVLink 2 tầng vs Vĩ mô",
    ]
)

with t0:
    st.subheader("Mô phỏng trực tiếp một bước huấn luyện 1F1B + Ring-AllReduce")
    render_callout(
        "Chọn mô hình, số nhánh song song dữ liệu <b>D</b>, độ sâu pipeline <b>P</b> (tối đa 32 GPU) và kiến trúc mạng để chạy bộ giải <code>SimPy 4.1.2</code> ngay lập tức."
    )
    c1, c2, c3, c4 = st.columns(4)
    live_mk = c1.selectbox(
        "Mô hình",
        list(WORKLOAD_SPECS.keys()),
        index=1,
        format_func=lambda k: WORKLOAD_SPECS[k].display_name,
    )
    spec = WORKLOAD_SPECS[live_mk]
    live_p = c2.slider("Độ sâu Pipeline (P)", min_value=spec.min_pp, max_value=16, value=min(8, max(spec.min_pp, 8)))
    max_d = max(1, 32 // live_p)
    live_d = c3.slider("Số nhánh dữ liệu (D)", min_value=1, max_value=max_d, value=min(2, max_d))
    topo_choice = c4.selectbox("Kiến trúc mạng", ["Phẳng 10 Gb/s", "2 tầng: NVLink 100G + 10G"])
    enable_p2p = st.checkbox("Tính cả độ trễ truyền kích hoạt P2P giữa các tầng", value=True)

    topo_obj = FLAT_10G_TOPOLOGY if topo_choice.startswith("Phẳng") else HIERARCHICAL_NVLINK_TOPOLOGY
    step_res = simulate_single_step_1f1b(spec, dp=live_d, pp=live_p, topology=topo_obj, enable_p2p=enable_p2p)
    total_gpu_s = max(1e-9, step_res.step_duration_s * live_d * live_p)
    bubble_pct = 100.0 * step_res.bubble_s / total_gpu_s
    ar_pct = 100.0 * step_res.allreduce_s / total_gpu_s
    step_tok_s = spec.step_tokens() / max(1e-9, step_res.step_duration_s)

    render_kpis(
        [
            ("Tổng GPU sử dụng", f"{live_d * live_p} GPU", f"D={live_d} nhánh × P={live_p} tầng", "#38bdf8"),
            ("Thời gian 1 bước", f"{step_res.step_duration_s:.3f} s", f"{step_res.num_micro_batches} micro-batches/nhánh", "#10b981"),
            ("Thông lượng bước", f"{step_tok_s:,.0f} tok/s", f"{spec.step_tokens():,} token/bước", "#a855f7"),
            ("Tỷ lệ chờ & đồng bộ", f"Bubble {bubble_pct:.1f}%", f"AllReduce {ar_pct:.1f}%", "#f59e0b"),
        ]
    )

    # Show Branch 1 per-stage timeline so chart stays crisp and readable
    b0_events = [ev for ev in step_res.events if ev.gpu_id < live_p]
    ev_rows = [
        {
            "Tầng": f"Tầng {ev.gpu_id + 1} (GPU {ev.gpu_id})",
            "Trạng thái": ev.state,
            "start": ev.start_s,
            "dur": ev.duration_s,
        }
        for ev in b0_events
    ]
    df_live = pd.DataFrame(ev_rows)
    fig_live = go.Figure()
    for st_name in ("FWD", "BWD", "BUBBLE", "ALLREDUCE"):
        grp = df_live[df_live["Trạng thái"] == st_name]
        if not grp.empty:
            fig_live.add_trace(
                go.Bar(
                    name=st_name,
                    x=grp["dur"],
                    y=grp["Tầng"],
                    base=grp["start"],
                    orientation="h",
                    marker_color=STATE_COLORS.get(st_name, "#64748b"),
                )
            )
    fig_live.update_layout(
        barmode="stack",
        title=f"Lịch thực thi chi tiết trên Nhánh 1 ({spec.display_name}, D={live_d}, P={live_p})",
    )
    style_plotly(
        fig_live,
        height=max(280, 42 * live_p + 90),
        x_title="Thời gian trong bước (giây)",
        y_title="Tầng Pipeline",
    )
    render_plotly(fig_live)

with t1:
    if not exp2:
        st.warning("Chưa có `des_gantt_120s.json`. Hãy chạy `parallel_des.run_des_improvements`.")
    else:
        render_callout(
            "<b>Kịch bản kiểm soát 120 giây (8 GPU BERT-Large):</b> Đám mây thu hồi <b>2 GPU lúc t = 42s</b> và thu hồi tiếp <b>1 GPU lúc t = 86s</b> ngay giữa bước huấn luyện."
        )
        pol = st.selectbox("Chọn phương án để quan sát biểu đồ Gantt từng GPU", list(exp2["policies"].keys()), index=2)
        p_info = exp2["policies"][pol]

        render_kpis(
            [
                ("Số bước hoàn tất", str(p_info["committed_steps"]), "Committed optimizer steps", "#10b981"),
                ("Thông lượng hữu ích", f"{p_info['goodput_tok_per_s']:,.1f} tok/s", pol, "#38bdf8"),
                ("Tổn thất do Rollback", f"{p_info['breakdown_pct'].get('ROLLBACK_WASTED', 0.0):.1f}%", "Phần tính toán bị hủy", "#ef4444"),
            ]
        )

        ev_df = pd.DataFrame(p_info["events"])
        if not ev_df.empty:
            if len(ev_df) > 1500:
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
            fig.add_vline(x=42.0, line_dash="dash", line_color="#f87171", annotation_text="Thu hồi -2 GPU (42s)")
            fig.add_vline(x=86.0, line_dash="dash", line_color="#f87171", annotation_text="Thu hồi -1 GPU (86s)")
            fig.update_layout(barmode="stack")
            fig.update_xaxes(range=[0, 120])
            style_plotly(fig, height=410, x_title="Thời gian mô phỏng (giây)", y_title="Thiết bị")
            render_plotly(fig)

with t2:
    if not exp1:
        st.warning("Chưa có `des_bubble_scaling.json`.")
    else:
        render_callout(
            "Khi tắt độ trễ P2P, thời gian bước của <code>SimPy</code> khớp với công thức đường tới hạn giải tích <code>(M + P - 1)(t_fwd + t_bwd) + T_AR</code> với sai số tương đối dưới <b>10⁻¹⁵</b>."
        )
        df1 = pd.DataFrame(exp1["rows"])
        st.dataframe(df1, use_container_width=True, hide_index=True)

with t3:
    if not hier:
        st.warning("Chưa có `des_hierarchical_topology.json`.")
    else:
        render_callout(
            "<b>Cải tiến 2 (Mô hình mạng phân cấp 2 tầng):</b> So sánh mạng phẳng 10 Gb/s với cụm máy chủ 4 GPU nối qua <b>NVLink 100 Gb/s</b> nội bộ và <b>Ethernet 10 Gb/s</b> liên máy chủ."
        )
        df_h = pd.DataFrame(hier["rows"])
        st.dataframe(df_h, use_container_width=True, hide_index=True)
        fig_h = px.bar(
            df_h.melt(
                id_vars=["model", "trace", "policy"],
                value_vars=["macro_tok_s", "des_flat_tok_s", "des_hier_tok_s"],
                var_name="Mô hình mạng / Bộ giải",
                value_name="Goodput (tok/s)",
            ),
            x="policy",
            y="Goodput (tok/s)",
            color="Mô hình mạng / Bộ giải",
            facet_row="model",
            facet_col="trace",
            barmode="group",
            color_discrete_map={
                "macro_tok_s": "#94a3b8",
                "des_flat_tok_s": "#38bdf8",
                "des_hier_tok_s": "#10b981",
            },
        )
        style_plotly(fig_h, height=540, lock_positive_y=True)
        render_plotly(fig_h)
