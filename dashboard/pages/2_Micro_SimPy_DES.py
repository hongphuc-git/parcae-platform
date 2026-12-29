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
    "FWD": "#2563eb",
    "BWD": "#0d9488",
    "BUBBLE": "rgba(148, 163, 184, 0.22)",
    "ALLREDUCE": "#f59e0b",
    "BWD_REDUNDANT": "#ec4899",
    "MIG_INTRA": "#10b981",
    "MIG_INTER": "#0ea5e9",
    "CKPT_SAVE_LOAD": "#8b5cf6",
    "ROLLBACK_WASTED": "#ef4444",
    "IDLE_UNUTIL": "rgba(148, 163, 184, 0.20)",
    "COMPUTE": "#2563eb",
}

STATE_LABELS = {
    "FWD": "Forward (Lan truyền xuôi)",
    "BWD": "Backward (Lan truyền ngược)",
    "BUBBLE": "Bubble (Chờ dữ liệu)",
    "ALLREDUCE": "Ring-AllReduce (Đồng bộ gradient)",
    "BWD_REDUNDANT": "Tính toán dự phòng (Bamboo)",
    "MIG_INTRA": "Di chuyển cấp 1 (Intra-stage)",
    "MIG_INTER": "Di chuyển cấp 2 (Inter-stage P2P)",
    "CKPT_SAVE_LOAD": "Lưu / Nạp Checkpoint",
    "ROLLBACK_WASTED": "Bước dở dang bị hủy (Rollback)",
    "IDLE_UNUTIL": "GPU rảnh ngoài cấu hình",
    "COMPUTE": "Khối bước thực thi (FWD + BWD + Bubble)",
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
        "<b>Chế độ: Chạy trực tiếp bộ giải SimPy (Live DES).</b> Dữ liệu đi từ <b>Tầng 1</b> (trên cùng) xuống <b>Tầng P</b> ở pha Forward, rồi truyền ngược gradient từ <b>Tầng P</b> về <b>Tầng 1</b> ở pha Backward trước khi đồng bộ <b>Ring-AllReduce</b>. "
        "Kéo chọn <b>(D, P)</b> để thấy rõ sự đánh đổi giữa khoảng chờ <i>Bubble</i> và thời gian đồng bộ gradient.<br>"
        "<span style='opacity:0.82'><i>Giả định mô hình vi mô:</i> Bộ giải SimPy dùng một điểm neo hiệu chuẩn (<code>65.536 token/bước</code>, chia đều lớp qua <i>P</i> tầng, <i>t_bwd = 2 · t_fwd</i>) và mô phỏng đối xứng Nhánh 1 rồi nhân bản cho <i>D</i> nhánh (nên cỡ lô chuẩn hóa khác với bảng đo V100 của Phần 1–2).</span>"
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
    live_d = c3.slider("Số nhánh dữ liệu (D)", min_value=1, max_value=max_d, value=min(4, max_d))
    topo_choice = c4.selectbox("Mô hình mạng kết nối", ["Mạng phẳng 10 Gb/s", "2 tầng: NVLink 100G + Ethernet 10G"])
    enable_p2p = st.checkbox("Bao gồm độ trễ truyền kích hoạt / gradient P2P giữa các tầng", value=True)

    topo_obj = FLAT_10G_TOPOLOGY if topo_choice.startswith("Mạng phẳng") else HIERARCHICAL_NVLINK_TOPOLOGY
    step_res = simulate_single_step_1f1b(spec, dp=live_d, pp=live_p, topology=topo_obj, enable_p2p=enable_p2p)
    total_gpu_s = max(1e-9, step_res.step_duration_s * live_d * live_p)
    bubble_pct = 100.0 * step_res.bubble_s / total_gpu_s
    ar_pct = 100.0 * step_res.allreduce_s / total_gpu_s
    compute_pct = max(0.0, 100.0 - bubble_pct - ar_pct)
    step_tok_s = spec.step_tokens() / max(1e-9, step_res.step_duration_s)

    render_metrics(
        [
            ("Quy mô cụm đang dùng", f"{live_d * live_p} / 32 GPU", f"D = {live_d} nhánh × P = {live_p} tầng"),
            ("Thời gian hoàn thành 1 bước", f"{step_res.step_duration_s:.3f} s", f"{step_res.num_micro_batches} micro-batches / nhánh"),
            ("Thông lượng hiệu dụng", f"{step_tok_s:,.0f} tok/s", f"Tính toán hữu ích: {compute_pct:.1f}%"),
            ("Chi phí chờ & đồng bộ", f"Bubble {bubble_pct:.1f}%", f"Ring-AllReduce: {ar_pct:.1f}%"),
        ]
    )

    # Number each FWD / BWD micro-batch per stage for informative hover tooltips
    b0_events = [ev for ev in step_res.events if ev.gpu_id < live_p]
    fwd_cnt = {g: 0 for g in range(live_p)}
    bwd_cnt = {g: 0 for g in range(live_p)}
    ev_rows = []
    for ev in sorted(b0_events, key=lambda e: (e.gpu_id, e.start_s)):
        if ev.state == "FWD":
            fwd_cnt[ev.gpu_id] += 1
            detail = f"Forward micro-batch #{fwd_cnt[ev.gpu_id]}"
        elif ev.state == "BWD":
            bwd_cnt[ev.gpu_id] += 1
            detail = f"Backward micro-batch #{bwd_cnt[ev.gpu_id]}"
        elif ev.state == "ALLREDUCE":
            detail = "Đồng bộ Ring-AllReduce giữa các nhánh DP"
        else:
            detail = "Chờ dữ liệu đầu vào / chờ tầng khác (Bubble)"
        ev_rows.append(
            {
                "Tầng": f"Tầng {ev.gpu_id + 1} (GPU {ev.gpu_id:02d})",
                "state": ev.state,
                "start": ev.start_s,
                "end": ev.end_s,
                "dur": ev.duration_s,
                "detail": detail,
            }
        )

    df_live = pd.DataFrame(ev_rows)
    stage_order = [f"Tầng {s + 1} (GPU {s:02d})" for s in reversed(range(live_p))]

    fig_live = go.Figure()
    for st_name in ("BUBBLE", "FWD", "BWD", "ALLREDUCE"):
        grp = df_live[df_live["state"] == st_name]
        if not grp.empty:
            border_w = 0.0 if st_name == "BUBBLE" else 0.7
            border_c = "rgba(255,255,255,0.85)" if st_name in ("FWD", "BWD") else "rgba(15,23,42,0.15)"
            fig_live.add_trace(
                go.Bar(
                    name=STATE_LABELS[st_name],
                    x=grp["dur"],
                    y=grp["Tầng"],
                    base=grp["start"],
                    orientation="h",
                    width=0.72,
                    marker=dict(
                        color=STATE_COLORS[st_name],
                        line=dict(width=border_w, color=border_c),
                    ),
                    customdata=grp[["start", "end", "dur", "detail"]].values,
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "%{customdata[3]}<br>"
                        "Từ %{customdata[0]:.3f}s đến %{customdata[1]:.3f}s (%{customdata[2]:.3f}s)"
                        "<extra></extra>"
                    ),
                )
            )
    # barmode="overlay" ensures exact [base, base + dur] placement without stacking distortion
    fig_live.update_layout(
        barmode="overlay",
        title=f"Giản đồ lịch 1F1B trên Nhánh 1 — {spec.display_name} (D = {live_d}, P = {live_p}, M = {step_res.num_micro_batches} micro-batches)",
    )
    fig_live.update_yaxes(categoryorder="array", categoryarray=stage_order)
    fig_live.update_xaxes(range=[0, step_res.step_duration_s * 1.01])
    style_plotly(
        fig_live,
        height=max(310, 42 * live_p + 95),
        x_title="Thời gian thực thi trong một bước cập nhật (giây)",
        y_title="Tầng Pipeline (trên xuống dưới)",
    )
    render_plotly(fig_live)

with t1:
    render_section("3.2", "Biểu đồ Gantt 120 giây khi xảy ra ngắt thu hồi ngay giữa bước (BERT-Large, 8 GPU)")
    if not exp2:
        st.warning("Chưa tìm thấy tệp `des_gantt_120s.json`.")
    else:
        render_note(
            "<b>Nguồn: Kết quả JSON dựng sẵn (<code>results/raw/des_gantt_120s.json</code>) · Kịch bản sự cố có kiểm soát:</b> "
            "Cụm 8 GPU đang chạy bị thu hồi <b>2 GPU tại t = 42s</b> và mất tiếp <b>1 GPU tại t = 86s</b> "
            "(dùng <code>simpy.Interrupt</code> cắt ngang bước đang chạy để đo chính xác thời gian đổ bỏ do rollback và thời gian chuyển cấu hình)."
        )
        pol = st.selectbox("Chọn phương án để đối chiếu giản đồ Gantt 8 GPU", list(exp2["policies"].keys()), index=2)
        p_info = exp2["policies"][pol]

        render_metrics(
            [
                ("Số bước hoàn tất", f"{p_info['committed_steps']} bước", "Bước cập nhật trọng số hợp lệ"),
                ("Thông lượng hữu ích", f"{p_info['goodput_tok_per_s']:,.1f} tok/s", f"Phương án: {pol}"),
                ("Thời gian hủy bỏ (Rollback)", f"{p_info['breakdown_pct'].get('ROLLBACK_WASTED', 0.0):.1f}%", "Tỷ lệ GPU-seconds bị đổ bỏ"),
                ("Chuyển cấu hình / Checkpoint", f"{p_info['breakdown_pct'].get('MIG_INTRA', 0.0) + p_info['breakdown_pct'].get('MIG_INTER', 0.0) + p_info['breakdown_pct'].get('CKPT_SAVE_LOAD', 0.0):.1f}%", "Chi phí thích ứng sự cố"),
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
                            cur = {"GPU": f"GPU {gid:02d}", "gpu_id": int(gid), "state": row.state_vis, "start_s": row.start_s, "end_s": row.end_s}
                    if cur:
                        merged.append(cur)
                vis_df = pd.DataFrame(merged)
            else:
                vis_df = ev_df.copy()
                vis_df["GPU"] = vis_df["gpu_id"].apply(lambda g: f"GPU {g:02d}")

            gpu_order = [f"GPU {g:02d}" for g in sorted(vis_df["gpu_id"].unique(), reverse=True)]
            fig = go.Figure()
            state_draw_order = [
                "IDLE_UNUTIL",
                "BUBBLE",
                "COMPUTE",
                "FWD",
                "BWD",
                "ALLREDUCE",
                "BWD_REDUNDANT",
                "MIG_INTRA",
                "MIG_INTER",
                "CKPT_SAVE_LOAD",
                "ROLLBACK_WASTED",
            ]
            present_states = [s for s in state_draw_order if s in set(vis_df["state"])]
            for st_name in present_states:
                grp = vis_df[vis_df["state"] == st_name]
                dur = grp["end_s"] - grp["start_s"]
                fig.add_trace(
                    go.Bar(
                        name=STATE_LABELS.get(st_name, st_name),
                        x=dur,
                        y=grp["GPU"],
                        base=grp["start_s"],
                        orientation="h",
                        width=0.72,
                        marker_color=STATE_COLORS.get(st_name, "#64748b"),
                        customdata=grp[["start_s", "end_s"]].values,
                        hovertemplate="<b>%{y}</b> — " + STATE_LABELS.get(st_name, st_name) + "<br>%{customdata[0]:.2f}s → %{customdata[1]:.2f}s<extra></extra>",
                    )
                )
            fig.add_vline(x=42.0, line_dash="dash", line_color="#dc2626", line_width=1.8)
            fig.add_vline(x=86.0, line_dash="dash", line_color="#dc2626", line_width=1.8)
            fig.add_annotation(
                x=42.0, y=1.0, yref="paper", yanchor="bottom", xanchor="center",
                text="t = 42s (-2 GPU)", showarrow=False,
                font=dict(size=11, color="#b91c1c"),
                bgcolor="rgba(254, 242, 242, 0.92)", bordercolor="#fca5a5", borderwidth=1, borderpad=3,
            )
            fig.add_annotation(
                x=86.0, y=1.0, yref="paper", yanchor="bottom", xanchor="center",
                text="t = 86s (-1 GPU)", showarrow=False,
                font=dict(size=11, color="#b91c1c"),
                bgcolor="rgba(254, 242, 242, 0.92)", bordercolor="#fca5a5", borderwidth=1, borderpad=3,
            )
            fig.update_layout(
                barmode="overlay",
                title=f"Giản đồ trạng thái 8 GPU trong 120 giây — Phương án {pol}",
            )
            fig.update_yaxes(categoryorder="array", categoryarray=gpu_order)
            fig.update_xaxes(range=[0, 120])
            style_plotly(fig, height=440, x_title="Thời gian mô phỏng (giây)", y_title="Thiết bị (GPU 00 → GPU 07)")
            render_plotly(fig, top_margin=72, legend_y=1.11)
            if len(ev_df) > 1500:
                st.caption(
                    f"Để biểu đồ 120 giây dễ đọc ({len(ev_df):,} sự kiện vi mô), các khối FWD/BWD/Bubble liền kề được gộp trực quan thành 'Khối bước thực thi (FWD + BWD + Bubble)'; các chỉ số KPI phía trên được tính từ toàn bộ sự kiện gốc chưa gộp."
                )

with t2:
    render_section("3.3", "Kiểm chứng bộ giải SimPy đối chiếu với công thức đường tới hạn giải tích")
    if not exp1:
        st.warning("Chưa tìm thấy tệp `des_bubble_scaling.json`.")
    else:
        st.latex(r"T_{\mathrm{step,\,no\text{-}P2P}} = (M + P - 1)\,(t_{\mathrm{fwd}} + t_{\mathrm{bwd}}) + T_{\mathrm{AllReduce}}")
        render_note(
            "<b>Nguồn: Kết quả JSON dựng sẵn (<code>results/raw/des_bubble_scaling.json</code>).</b> "
            "Trên toàn bộ 9 cấu hình kiểm thử của BERT-Large và GPT-2 (1.5B), khi đặt độ trễ P2P bằng 0, sai số tương đối giữa thời gian bước của SimPy và công thức đóng ở trên đều nhỏ hơn <b>3 × 10⁻¹⁵</b> (lớn nhất 2,42 × 10⁻¹⁵ ở GPT-2 (1, 32) — ngưỡng sai số dấu phẩy động IEEE-754)."
        )
        st.dataframe(pd.DataFrame(exp1["rows"]), width="stretch", hide_index=True)

with t3:
    render_section("3.4", "Cải tiến 2 — Mô hình hóa mạng phân cấp 2 tầng (NVLink 100 Gb/s nội bộ + Ethernet 10 Gb/s liên nút)")
    if not hier:
        st.warning("Chưa tìm thấy tệp `des_hierarchical_topology.json`.")
    else:
        render_note(
            "<b>Nguồn: Kết quả JSON dựng sẵn (<code>results/raw/des_hierarchical_topology.json</code>) · Kịch bản mở rộng kiến trúc (What-if):</b> "
            "Mô phỏng gốc giả định mạng phẳng đồng nhất 10 Gb/s (tương ứng AWS <code>p3.2xlarge</code> 1 GPU/máy ảo). "
            "Khi mô hình hóa cụm máy chủ <b>4 GPU/nút nối qua NVLink 100 Gb/s</b> + Ethernet 10 Gb/s liên nút, độ trễ truyền P2P nội bộ và đồng bộ Ring-AllReduce giảm mạnh: "
            "trên <b>BERT-Large HA_DP</b> mức chênh so với Vĩ mô thu hẹp từ <b>-33,9%</b> còn <b>-6,8%</b>; trên <b>GPT-2 HA_DP</b> (+33,6%) và <b>LA_DP</b> (+108,6%) "
            "thông lượng mô phỏng vượt lên trên mốc Vĩ mô <code>p3.2xlarge</code> do phần cứng NVLink nhanh hơn hẳn mạng Ethernet 10 Gb/s đơn nút."
        )
        df_h = pd.DataFrame(hier["rows"])
        st.dataframe(df_h, width="stretch", hide_index=True)
        name_map = {
            "macro_tok_s": "Mức Vĩ mô (Bảng đo V100)",
            "des_flat_tok_s": "SimPy DES (Mạng phẳng 10 Gb/s)",
            "des_hier_tok_s": "SimPy DES (NVLink 100G + Ethernet 10G)",
        }
        df_hm = df_h.melt(
            id_vars=["model", "trace", "policy"],
            value_vars=["macro_tok_s", "des_flat_tok_s", "des_hier_tok_s"],
            var_name="Mô hình mạng",
            value_name="Goodput (tok/s)",
        )
        df_hm["Mô hình mạng"] = df_hm["Mô hình mạng"].map(name_map)
        fig_h = px.bar(
            df_hm,
            x="policy",
            y="Goodput (tok/s)",
            color="Mô hình mạng",
            facet_row="model",
            facet_col="trace",
            barmode="group",
            color_discrete_map={
                "Mức Vĩ mô (Bảng đo V100)": "#64748b",
                "SimPy DES (Mạng phẳng 10 Gb/s)": "#2563eb",
                "SimPy DES (NVLink 100G + Ethernet 10G)": "#0d9488",
            },
        )
        style_plotly(fig_h, height=540, lock_positive_y=True)
        render_plotly(fig_h)

st.divider()
render_page_nav(
    "pages/3_Distributed_6CPU_Gloo.py",
    label="Tiếp theo — Phần 4: Thực nghiệm Huấn luyện Phân tán PyTorch Gloo (6 tiến trình) & Cải tiến 3 →",
)
