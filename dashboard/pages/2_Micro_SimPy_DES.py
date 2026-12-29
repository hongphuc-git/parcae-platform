"""Phần 3 — Mô phỏng Vi mô Sự kiện Rời rạc (SimPy 4.1.2: Lịch 1F1B, Ring-AllReduce & Ngắt giữa bước)."""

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
    render_header,
    render_metrics,
    render_note,
    render_page_nav,
    render_plotly,
    render_section,
    setup_page,
    style_plotly,
)

setup_page("Phần 3 · Mô phỏng Vi mô SimPy DES — Parcae")

RAW_DIR = ROOT / "results" / "raw"


def load_json(name: str):
    p = RAW_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


exp1 = load_json("des_bubble_scaling.json")
exp2 = load_json("des_gantt_120s.json")
hier = load_json("des_hierarchical_topology.json")

STATE_COLORS = {
    "FWD": "#1d4ed8",
    "BWD": "#0d6e6e",
    "BUBBLE": "#cbd5e1",
    "ALLREDUCE": "#b45309",
    "BWD_REDUNDANT": "#be185d",
    "MIG_INTRA": "#15803d",
    "MIG_INTER": "#0f766e",
    "CKPT_SAVE_LOAD": "#6d28d9",
    "ROLLBACK_WASTED": "#b91c1c",
    "IDLE_UNUTIL": "#e2e8f0",
}

render_header(
    "PHẦN 3 TRÌNH BÀY · MÔ PHỎNG VI MÔ BẰNG SIMPY 4.1.2 (THANG THỜI GIAN DƯỚI GIÂY)",
    "Giải phẫu Một Bước Huấn luyện 1F1B, Tổn thất Ngắt Giữa Bước và Mạng Phân cấp 2 Tầng",
    "Làm rõ những hiện tượng mức Vĩ mô (trung bình 60 giây) không nhìn thấy: khoảng trống pipeline (bubble), trễ truyền kích hoạt P2P, nghẽn đồng bộ Ring-AllReduce và phần tính toán bị hủy khi thu hồi xảy ra giữa bước.",
)

t0, t1, t2, t3 = st.tabs(
    [
        "3.1 Mô phỏng trực tiếp 1 bước 1F1B",
        "3.2 Biểu đồ Gantt 120s (Thu hồi giữa bước)",
        "3.3 Đối chiếu công thức giải tích",
        "3.4 Cải tiến 2: Mạng 2 tầng NVLink/Ethernet",
    ]
)

with t0:
    render_section("3.1", "Chạy trực tiếp bộ giải SimPy cho một bước huấn luyện 1F1B + Ring-AllReduce")
    render_note(
        "Thay đổi cấu hình song song <b>(D, P)</b> và kiến trúc liên kết để quan sát sự đánh đổi giữa <b>Pipeline Bubble</b> (tăng khi P sâu) "
        "và <b>Ring-AllReduce</b> (tăng khi D lớn trên mạng 10 Gb/s)."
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
    topo_choice = c4.selectbox("Mô hình mạng kết nối", ["Mạng phẳng 10 Gb/s", "2 tầng: NVLink 100G + Ethernet 10G"])
    enable_p2p = st.checkbox("Bao gồm độ trễ truyền kích hoạt / gradient P2P giữa các tầng", value=True)

    topo_obj = FLAT_10G_TOPOLOGY if topo_choice.startswith("Mạng phẳng") else HIERARCHICAL_NVLINK_TOPOLOGY
    step_res = simulate_single_step_1f1b(spec, dp=live_d, pp=live_p, topology=topo_obj, enable_p2p=enable_p2p)
    total_gpu_s = max(1e-9, step_res.step_duration_s * live_d * live_p)
    bubble_pct = 100.0 * step_res.bubble_s / total_gpu_s
    ar_pct = 100.0 * step_res.allreduce_s / total_gpu_s
    step_tok_s = spec.step_tokens() / max(1e-9, step_res.step_duration_s)

    render_metrics(
        [
            ("Quy mô cụm đang dùng", f"{live_d * live_p} GPU", f"D = {live_d} nhánh × P = {live_p} tầng"),
            ("Thời gian hoàn thành bước", f"{step_res.step_duration_s:.3f} s", f"{step_res.num_micro_batches} micro-batches / nhánh"),
            ("Thông lượng bước", f"{step_tok_s:,.0f} tok/s", f"{spec.step_tokens():,} token / bước"),
            ("Tỷ lệ chờ & đồng bộ", f"Bubble {bubble_pct:.1f}%", f"Ring-AllReduce {ar_pct:.1f}%"),
        ]
    )

    b0_events = [ev for ev in step_res.events if ev.gpu_id < live_p]
    df_live = pd.DataFrame(
        [
            {
                "Tầng": f"Tầng {ev.gpu_id + 1} (GPU {ev.gpu_id:02d})",
                "Trạng thái": ev.state,
                "start": ev.start_s,
                "dur": ev.duration_s,
            }
            for ev in b0_events
        ]
    )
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
        title=f"Giản đồ thời gian thực thi các micro-batch trên Nhánh 1 ({spec.display_name}, D={live_d}, P={live_p})",
    )
    style_plotly(
        fig_live,
        height=max(280, 38 * live_p + 95),
        x_title="Thời gian trong một bước cập nhật (giây)",
        y_title="Tầng Pipeline",
    )
    render_plotly(fig_live)

with t1:
    render_section("3.2", "Biểu đồ Gantt 120 giây khi xảy ra ngắt thu hồi ngay giữa bước (BERT-Large, 8 GPU)")
    if not exp2:
        st.warning("Chưa tìm thấy tệp `des_gantt_120s.json`.")
    else:
        render_note(
            "<b>Kịch bản sự cố có kiểm soát:</b> Cụm 8 GPU đang chạy bị thu hồi <b>2 GPU tại t = 42s</b> và mất tiếp <b>1 GPU tại t = 86s</b> (sử dụng cơ chế <code>simpy.Interrupt</code> cắt ngang micro-batch đang tính)."
        )
        pol = st.selectbox("Chọn phương án để đối chiếu giản đồ Gantt", list(exp2["policies"].keys()), index=2)
        p_info = exp2["policies"][pol]

        render_metrics(
            [
                ("Số bước hoàn tất (Committed)", str(p_info["committed_steps"]), "Bước cập nhật trọng số hợp lệ"),
                ("Thông lượng hữu ích", f"{p_info['goodput_tok_per_s']:,.1f} tok/s", f"Phương án: {pol}"),
                ("Thời gian lãng phí do Rollback", f"{p_info['breakdown_pct'].get('ROLLBACK_WASTED', 0.0):.1f}%", "Bước bị hủy giữa chừng"),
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
                            cur = {"GPU": f"GPU {gid:02d}", "state": row.state_vis, "start_s": row.start_s, "end_s": row.end_s}
                    if cur:
                        merged.append(cur)
                vis_df = pd.DataFrame(merged)
                colors = {**STATE_COLORS, "COMPUTE": "#1d4ed8"}
            else:
                ev_df["GPU"] = ev_df["gpu_id"].apply(lambda g: f"GPU {g:02d}")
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
            fig.add_vline(x=42.0, line_dash="dash", line_color="#b91c1c", annotation_text="t=42s: -2 GPU")
            fig.add_vline(x=86.0, line_dash="dash", line_color="#b91c1c", annotation_text="t=86s: -1 GPU")
            fig.update_layout(barmode="stack")
            fig.update_xaxes(range=[0, 120])
            style_plotly(fig, height=400, x_title="Thời gian mô phỏng (giây)", y_title="Thiết bị")
            render_plotly(fig)

with t2:
    render_section("3.3", "Kiểm chứng bộ giải SimPy đối chiếu với công thức đường tới hạn giải tích")
    if not exp1:
        st.warning("Chưa tìm thấy tệp `des_bubble_scaling.json`.")
    else:
        st.latex(r"T_{\mathrm{step,\,no\text{-}P2P}} = (M + P - 1)\,(t_{\mathrm{fwd}} + t_{\mathrm{bwd}}) + T_{\mathrm{AllReduce}}")
        render_note(
            "Trên toàn bộ 9 cấu hình kiểm thử của BERT-Large và GPT-2 (1.5B), khi đặt độ trễ P2P bằng 0, sai số tương đối giữa thời gian bước của SimPy và công thức đóng ở trên đều nhỏ hơn <b>10⁻¹⁵</b> (ngưỡng sai số dấu phẩy động IEEE-754)."
        )
        st.dataframe(pd.DataFrame(exp1["rows"]), use_container_width=True, hide_index=True)

with t3:
    render_section("3.4", "Cải tiến 2 — Mô hình hóa mạng phân cấp 2 tầng (NVLink 100 Gb/s nội bộ + Ethernet 10 Gb/s liên nút)")
    if not hier:
        st.warning("Chưa tìm thấy tệp `des_hierarchical_topology.json`.")
    else:
        render_note(
            "Mô phỏng gốc giả định mạng phẳng đồng nhất 10 Gb/s. Khi mô hình hóa cấu trúc máy chủ 4 GPU/nút nối qua <b>NVLink 100 Gb/s</b>, "
            "chi phí truyền P2P nội bộ và đồng bộ giảm mạnh, thu hẹp khoảng cách giữa mô phỏng sự kiện rời rạc và tốc độ thực nghiệm."
        )
        df_h = pd.DataFrame(hier["rows"])
        st.dataframe(df_h, use_container_width=True, hide_index=True)
        fig_h = px.bar(
            df_h.melt(
                id_vars=["model", "trace", "policy"],
                value_vars=["macro_tok_s", "des_flat_tok_s", "des_hier_tok_s"],
                var_name="Mô hình",
                value_name="Goodput (tok/s)",
            ),
            x="policy",
            y="Goodput (tok/s)",
            color="Mô hình",
            facet_row="model",
            facet_col="trace",
            barmode="group",
            color_discrete_map={
                "macro_tok_s": "#64748b",
                "des_flat_tok_s": "#1d4ed8",
                "des_hier_tok_s": "#0d6e6e",
            },
        )
        style_plotly(fig_h, height=530, lock_positive_y=True)
        render_plotly(fig_h)

st.divider()
render_page_nav(
    "pages/3_Distributed_6CPU_Gloo.py",
    label="Tiếp theo — Phần 4: Thực nghiệm Huấn luyện Phân tán PyTorch Gloo (6 tiến trình) & Cải tiến 3 →",
)
