"""Page 1: Macro 32-GPU Simulation (Interactive Probability Lab, 1h, 6h H6_CONT, 12h & ParcaeGuard)."""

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

from simulator.models import (
    ALL_MODEL_KEYS,
    PARCAE_PS_CPU_PRICE_PER_HR,
    SPOT_GPU_PRICE_PER_HR,
    build_model_spec,
)
from simulator.probability_experiment import run_scenario
from ui_theme import (
    POLICY_COLORS,
    render_callout,
    render_hero,
    render_kpis,
    render_plotly,
    setup_page,
    style_plotly,
)

setup_page("Mô phỏng Vĩ mô 32 GPU · PARCAE", "📊")

RAW_DIR = ROOT / "results" / "raw"


def load_json(name: str):
    p = RAW_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


m1h = load_json("macro_1h_summary.json")
m6h = load_json("macro_6h_h6_cont.json")
m12h = load_json("macro_12h_guard.json")
mstress = load_json("macro_guard_stress.json")
pred_eval = load_json("predictor_eval.json")

render_hero(
    "MỨC VĨ MÔ · BƯỚC QUYẾT ĐỊNH 60 GIÂY",
    "📊 Mô phỏng Vĩ mô cụm 32 Spot GPU",
    "Tái hiện chuỗi quyết định ARIMA(1,1,0) → Monte Carlo → Quy hoạch động trên cả kịch bản xác suất tùy chỉnh lẫn dấu vết AWS p3.2xlarge 1 giờ, 6 giờ và 12 giờ.",
)

tab5, tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🧮 Nhập số & Xem công thức",
        "📊 4 Kịch bản AWS (1 giờ)",
        "⏱️ Chuỗi 6 giờ (H6_CONT)",
        "🛡️ Chuỗi 12 giờ & ParcaeGuard",
        "📈 Bộ dự báo ARIMA(1,1,0)",
    ]
)

with tab5:
    st.subheader("Phòng thử nghiệm thu hồi GPU theo xác suất & Thay số trực tiếp vào công thức")
    render_callout(
        "<b>Cách hoạt động:</b> Phút đầu bắt đầu với đủ GPU bạn chọn. Từ phút thứ 2, mỗi GPU đang chạy có xác suất bị thu hồi độc lập, "
        "và mỗi vị trí đang thiếu có xác suất được cấp bù lại. Cả 4 phương án dùng chung <b>cùng một lịch biến động và cùng vị trí máy bị mất</b>."
    )
    st.latex(r"N_t = N_{t-1} - K_t + A_t,\quad Q_t = q(D_t, P_t)\,\max(0,\,60 - h_t),\quad G = \frac{\sum_{t=1}^{M} Q_t}{60\,M}")
    st.caption(
        "Trong đó: N_t là số GPU khả dụng ở phút t; K_t là số máy bị thu hồi; A_t là số máy cấp thêm; "
        "q(D_t, P_t) là thông lượng danh định của cấu hình D nhánh × P tầng; h_t là số giây gián đoạn chuyển cấu hình trong phút; G là thông lượng hữu ích trung bình."
    )

    with st.form("random_gpu_preemption"):
        c1, c2 = st.columns(2, gap="large")
        model = c1.selectbox(
            "Mô hình huấn luyện",
            ALL_MODEL_KEYS,
            index=3,
            format_func=lambda k: build_model_spec(k).display_name,
        )
        minutes = c1.number_input("Thời lượng mô phỏng (phút)", 1, 120, 8)
        capacity = c1.number_input("Số GPU ban đầu", 1, 32, 32)
        loss = c2.number_input("Xác suất mất mỗi GPU / phút (%)", 0.0, 100.0, 3.0)
        recovery = c2.number_input("Xác suất cấp lại mỗi GPU đang thiếu / phút (%)", 0.0, 100.0, 20.0)
        seed = c2.number_input("Seed tái lập kịch bản", 0, 2**31 - 1, 42)
        go_run = st.form_submit_button("🚀 Chạy mô phỏng & Thay số vào công thức", use_container_width=True)

    if go_run:
        st.session_state.pop("gpu_probability_result", None)
        try:
            with st.spinner("Đang chạy 4 phương án trên cùng kịch bản sự cố..."):
                st.session_state["gpu_probability_result"] = run_scenario(
                    model, int(minutes), int(capacity), float(loss) / 100.0, float(recovery) / 100.0, int(seed)
                )
        except ValueError as exc:
            st.error(f"Thông số không hợp lệ: {exc}")

    result = st.session_state.get("gpu_probability_result")
    if result is not None:
        timeline = pd.DataFrame(result["timeline"])
        unit_item = "token" if result["unit"] == "tok/s" else "ảnh"
        best_pol = max(result["results"], key=lambda r: r["goodput"])

        render_kpis(
            [
                ("Số GPU trung bình", f"{result['summary']['avg_gpus']:.1f} GPU", f"Thấp nhất: {result['summary']['min_gpus']} GPU", "#38bdf8"),
                ("Tổng sự kiện thu hồi", f"{result['summary']['preemption_events']} đợt", f"Mất tổng {result['summary']['preempted_gpus']} lượt GPU", "#ef4444"),
                ("Phương án dẫn đầu", best_pol["policy"], f"{best_pol['goodput']:,.1f} {result['unit']}", "#10b981"),
                ("Seed kịch bản", str(result["parameters"]["seed"]), f"{result['parameters']['minutes']} phút mô phỏng", "#a855f7"),
            ]
        )

        st.markdown("#### 🔍 Thay số chi tiết của từng phút vào công thức")
        policies = {r["policy"]: r for r in result["results"] if r["minute_math"]}
        sel_c1, sel_c2 = st.columns(2)
        policy = sel_c1.selectbox("Chọn phương án Parcae để xem phép tính", list(policies))
        minute = sel_c2.selectbox("Chọn phút thứ (1-indexed)", range(1, len(timeline) + 1), index=min(1, len(timeline) - 1))
        row = policies[policy]
        m = row["minute_math"][minute - 1]
        t = result["timeline"][minute - 1]

        if minute > 1:
            previous = result["timeline"][minute - 2]["gpus"]
            st.latex(rf"N_{{{minute}}} = {previous} - {t['removed']} + {t['added']} = {t['gpus']}\ \mathrm{{GPU}}")
        else:
            st.info(f"Phút 1 khởi đầu với **{t['gpus']} GPU**.")

        st.write(f"Cấu hình lựa chọn ở phút {minute}: **`{m['d']} nhánh × {m['p']} tầng`**.")
        st.latex(rf"Q_{{{minute}}} = {m['throughput']:.3f} \times \max(0,\,60 - {m['downtime_s']:.3f}) \approx {m['units']:.2f}\ \mathrm{{{unit_item}}}")
        st.latex(rf"G = \frac{{{row['total_units']:.2f}}}{{{row['duration_s']:.0f}}} \approx {row['goodput']:.2f}\ \mathrm{{{result['unit']}}}")
        st.latex(
            rf"C = \frac{{{row['gpu_seconds']:.0f}}}{{3600}} \times {SPOT_GPU_PRICE_PER_HR} + \frac{{{row['duration_s']:.0f}}}{{3600}} \times {PARCAE_PS_CPU_PRICE_PER_HR} \approx {row['cost_usd']:.4f}\ \mathrm{{USD}}"
        )
        st.caption("Chi phí gồm tiền thuê Spot GPU và máy chủ CPU ParcaePS lưu trạng thái dự phòng. Số hiển thị trên công thức được làm tròn; bộ mô phỏng tính bằng dấu phẩy động đầy đủ.")

        ch1, ch2 = st.columns(2, gap="medium")
        with ch1:
            fig_gpu = go.Figure()
            fig_gpu.add_trace(
                go.Scatter(
                    x=timeline["minute"] + 1,
                    y=timeline["gpus"],
                    mode="lines+markers",
                    name="GPU khả dụng",
                    line=dict(width=2.6, color="#38bdf8"),
                    fill="tozeroy",
                )
            )
            max_gpus_y = max(int(timeline["gpus"].max()), int(result["parameters"]["capacity"]), 1) + 2
            style_plotly(
                fig_gpu,
                height=310,
                x_title="Phút",
                y_title="Số GPU khả dụng",
                lock_positive_y=True,
                y_upper=max_gpus_y,
            )
            render_plotly(fig_gpu)

        with ch2:
            fig_out = go.Figure()
            max_pm = 0.0
            for r_pol in result["results"]:
                cum_u = r_pol["cumulative_units"]
                per_m = [max(0.0, float(cum_u[0]))] + [max(0.0, float(b - a)) for a, b in zip(cum_u, cum_u[1:])]
                if per_m:
                    max_pm = max(max_pm, max(per_m))
                fig_out.add_trace(
                    go.Scatter(
                        x=list(range(1, len(per_m) + 1)),
                        y=per_m,
                        mode="lines+markers",
                        name=r_pol["policy"],
                        line=dict(width=2.4, color=POLICY_COLORS.get(r_pol["policy"], "#38bdf8")),
                    )
                )
            fig_out.update_layout(hovermode="x unified")
            style_plotly(
                fig_out,
                height=310,
                x_title="Phút",
                y_title=f"Số {unit_item} xử lý mỗi phút",
                lock_positive_y=True,
                y_upper=max_pm * 1.14 if max_pm > 0 else 1.0,
                y_tickformat=",d",
            )
            render_plotly(fig_out)

        res_table = pd.DataFrame(result["results"])[["policy", "goodput", "total_units", "cost_usd", "migrations", "rollbacks"]].rename(
            columns={
                "policy": "Phương án",
                "goodput": f"Thông lượng ({result['unit']})",
                "total_units": f"Tổng {unit_item}",
                "cost_usd": "Chi phí (USD)",
                "migrations": "Tái cấu hình",
                "rollbacks": "Rollback",
            }
        )
        st.dataframe(
            res_table,
            use_container_width=True,
            hide_index=True,
            column_config={
                f"Thông lượng ({result['unit']})": st.column_config.NumberColumn(format="%.1f"),
                f"Tổng {unit_item}": st.column_config.NumberColumn(format="%.0f"),
                "Chi phí (USD)": st.column_config.NumberColumn(format="$%.4f"),
            },
        )
        with st.expander("📅 Xem bảng lịch biến động và vị trí GPU bị thu hồi theo từng phút"):
            st.dataframe(timeline, use_container_width=True, hide_index=True)

        st.download_button(
            "⬇️ Tải toàn bộ lịch & kết quả mô phỏng (JSON)",
            json.dumps(result, indent=2, allow_nan=False),
            file_name="parcae_probability.json",
            mime="application/json",
        )

with tab1:
    render_callout(
        "Kết quả tổng hợp <b>2.400 lượt chạy</b> (5 mô hình × 4 đoạn trace AWS 1 giờ × 6 chính sách × 20 hạt giống ngẫu nhiên). "
        "Để tự thay đổi thông số và chạy lại trực tiếp, hãy chọn tab <b>Nhập số & Xem công thức</b>."
    )
    if not m1h:
        st.warning("Chưa có `macro_1h_summary.json`. Hãy chạy `simulator.run_experiments`.")
    else:
        col1, col2 = st.columns(2)
        sel_model = col1.selectbox("Chọn mô hình", ALL_MODEL_KEYS, index=3, format_func=lambda k: build_model_spec(k).display_name)
        sel_slice = col2.selectbox("Chọn đoạn trace 1 giờ để xem phân rã GPU-hours", ["HA_SP", "HA_DP", "LA_DP", "LA_SP"])

        m_spec = build_model_spec(sel_model)
        res_slice = m1h["results"][sel_model]
        rows = []
        for s_name in ["HA_SP", "HA_DP", "LA_DP", "LA_SP"]:
            for pol, stats in res_slice[s_name].items():
                rows.append(
                    {
                        "Trace": s_name,
                        "Policy": pol,
                        "Goodput": stats["mean_goodput"],
                        "Std": stats["std_goodput"],
                        "Cost / 1M ($)": stats["mean_cost_per_1m"],
                        "Eff GPU %": stats["eff_gpu_pct"],
                    }
                )
        df = pd.DataFrame(rows)
        fig = px.bar(
            df,
            x="Trace",
            y="Goodput",
            color="Policy",
            barmode="group",
            color_discrete_map=POLICY_COLORS,
            title=f"{m_spec.display_name} — Thông lượng hữu ích ({m_spec.unit_label}) trên 4 kịch bản AWS 1 giờ",
        )
        style_plotly(fig, height=380, x_title="Đoạn dấu vết AWS (1 giờ)", y_title=f"Goodput ({m_spec.unit_label})", lock_positive_y=True)
        render_plotly(fig)

        st.subheader(f"Phân rã thời gian sử dụng GPU (%) trên đoạn {sel_slice}")
        b_rows = [{"Policy": pol, **stats["breakdown_pct"]} for pol, stats in res_slice[sel_slice].items()]
        df_b = pd.DataFrame(b_rows).melt(id_vars="Policy", var_name="Thành phần", value_name="Tỷ lệ (%)")
        comp_colors = {
            "effective": "#10b981",
            "redundant": "#ec4899",
            "reconfig": "#38bdf8",
            "checkpoint": "#a855f7",
            "unutilized": "#475569",
        }
        fig_b = px.bar(
            df_b,
            x="Policy",
            y="Tỷ lệ (%)",
            color="Thành phần",
            barmode="stack",
            color_discrete_map=comp_colors,
        )
        style_plotly(fig_b, height=350, x_title="Phương án", y_title="Tỷ lệ GPU-hours (%)", lock_positive_y=True, y_upper=105)
        render_plotly(fig_b)

with tab2:
    if not m6h:
        st.warning("Chưa có `macro_6h_h6_cont.json`. Hãy chạy `simulator.run_extended_audit`.")
    else:
        st.subheader("Chuỗi 6 giờ liên tục trên AWS (H6_CONT: phút 90–450)")
        render_callout(
            "<b>Ghi nhận trung thực từ thực nghiệm:</b> Trên đoạn 6 giờ liên tục này, cả hai biến thể Parcae đều vượt xa Varuna và Bamboo; "
            "tuy nhiên khi tự dự báo bằng ARIMA, <b>Parcae-Proactive</b> đạt thấp hơn nhẹ so với <b>Parcae-Reactive</b> do nhiễu dự báo ở các điểm đảo chiều gắt — động lực để nhóm đề xuất <b>ParcaeGuard</b> ở tab kế tiếp.",
            warn=True,
        )
        fig_tr = go.Figure()
        fig_tr.add_trace(
            go.Scatter(
                y=m6h["trace_gpu_series"],
                fill="tozeroy",
                name="Số Spot GPU khả dụng",
                line=dict(color="#38bdf8", width=2),
            )
        )
        style_plotly(fig_tr, height=250, x_title="Phút (trong ca 6 giờ)", y_title="Số GPU", lock_positive_y=True, y_upper=35)
        render_plotly(fig_tr)

        cum = m6h.get("gpt2_cumulative_billion_tokens", {})
        if cum:
            fig_c = go.Figure()
            for pol, series in cum.items():
                fig_c.add_trace(
                    go.Scatter(
                        y=series,
                        name=pol,
                        line=dict(width=2.5, color=POLICY_COLORS.get(pol)),
                    )
                )
            fig_c.update_layout(title="GPT-2 (1.5B) — Tổng số tỷ token tích lũy qua 6 giờ", hovermode="x unified")
            style_plotly(fig_c, height=350, x_title="Phút", y_title="Tỷ token tích lũy", lock_positive_y=True)
            render_plotly(fig_c)

        rows_6 = []
        for m_key, pol_map in m6h["results"].items():
            for pol, st_d in pol_map.items():
                rows_6.append(
                    {
                        "Mô hình": build_model_spec(m_key).display_name,
                        "Phương án": pol,
                        "Thông lượng TB": round(st_d["mean_goodput"], 1),
                        "Chi phí / 1M đơn vị ($)": round(st_d["mean_cost_per_1m"], 4) if st_d["mean_cost_per_1m"] else None,
                        "Hiệu suất GPU (%)": round(st_d["eff_gpu_pct"], 1),
                    }
                )
        st.dataframe(pd.DataFrame(rows_6), use_container_width=True, hide_index=True)

with tab3:
    if not m12h or not mstress:
        st.warning("Chưa có dữ liệu 12 giờ / ParcaeGuard.")
    else:
        st.subheader("Cải tiến 1: ParcaeGuard (Cổng kiểm soát kỹ năng dự báo) trên 3 chế độ nhiễu gắt")
        render_callout(
            "<b>Ý tưởng ParcaeGuard:</b> Theo dõi sai số dự báo EWMA trực tuyến; khi dự báo ARIMA kém chính xác hơn phép giữ nguyên hiện trạng, "
            "hệ thống tự động khóa các bước chuyển chủ động mạo hiểm để tránh mất oan chi phí chia lại pipeline."
        )
        s_rows = [
            {"Chế độ biến động": reg, "Phương án": pol, "Goodput (tok/s)": st_d["mean_goodput"]}
            for reg, pmap in mstress["results"].items()
            for pol, st_d in pmap.items()
        ]
        fig_s = px.bar(
            pd.DataFrame(s_rows),
            x="Chế độ biến động",
            y="Goodput (tok/s)",
            color="Phương án",
            barmode="group",
            color_discrete_map=POLICY_COLORS,
        )
        style_plotly(fig_s, height=360, x_title="Chế độ nhiễu tổng hợp (GPT-2 1.5B)", y_title="Goodput (tok/s)", lock_positive_y=True)
        render_plotly(fig_s)

        st.subheader("Kết quả trên toàn chuỗi 12 giờ AWS (708 phút)")
        r12 = [
            {"Mô hình": build_model_spec(m_key).display_name, "Phương án": pol, "Thông lượng TB": round(st_d["mean_goodput"], 1)}
            for m_key, pmap in m12h["results"].items()
            for pol, st_d in pmap.items()
        ]
        st.dataframe(pd.DataFrame(r12), use_container_width=True, hide_index=True)

with tab4:
    if not pred_eval:
        st.warning("Chưa có `predictor_eval.json`.")
    else:
        st.subheader("Đánh giá sai số dự báo số lượng GPU trên chuỗi 12 giờ AWS")
        l1_rows = [
            {
                "Bộ dự báo": pred_name,
                "Tầm nhìn I (phút)": int(h),
                "Sai số L1 trung bình (GPU)": round(vals["mean_l1"], 3),
                "Độ lệch chuẩn L1": round(vals["std_l1"], 3),
            }
            for pred_name, hmap in pred_eval["l1_errors"].items()
            for h, vals in hmap.items()
        ]
        st.dataframe(pd.DataFrame(l1_rows), use_container_width=True, hide_index=True)

        fig_p = go.Figure()
        fig_p.add_trace(
            go.Scatter(
                y=pred_eval["trace_12h_real"],
                name="Số Spot GPU thực tế (AWS)",
                line=dict(color="#38bdf8", width=2.2),
            )
        )
        fig_p.add_trace(
            go.Scatter(
                y=pred_eval["trace_12h_arima_h12_i4"],
                name="Dự báo cuốn chiếu ARIMA(1,1,0)",
                line=dict(color="#f59e0b", width=2, dash="dash"),
            )
        )
        fig_p.update_layout(title="Đối chiếu chuỗi 12 giờ AWS thực tế và dự báo ARIMA(1,1,0)", hovermode="x unified")
        style_plotly(fig_p, height=360, x_title="Phút", y_title="Số GPU khả dụng", lock_positive_y=True, y_upper=35)
        render_plotly(fig_p)
