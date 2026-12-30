"""Phần 2 — Mô phỏng Vĩ mô trên cụm 32 Spot GPU (Kịch bản xác suất, AWS 1h/6h/12h & ParcaeGuard)."""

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
    POLICY_DASHES,
    render_header,
    render_metrics,
    render_model_extraction_box,
    render_note,
    render_page_nav,
    render_plotly,
    render_section,
    setup_page,
    style_plotly,
)

setup_page("Phần 2 · Mô phỏng Vĩ mô 32 GPU — Parcae")

RAW_DIR = ROOT / "results" / "raw"


def load_json(name: str):
    p = RAW_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


m1h = load_json("macro_1h_summary.json")
m6h = load_json("macro_6h_h6_cont.json")
m12h = load_json("macro_12h_guard.json")
mstress = load_json("macro_guard_stress.json")
pred_eval = load_json("predictor_eval.json")

render_header(
    "PHẦN 2 TRÌNH BÀY · MÔ PHỎNG VĨ MÔ (CHU KỲ LẬP LỊCH 60 GIÂY)",
    "Đánh giá Hiệu năng Dài hạn trên Cụm 32 Spot GPU và Cải tiến ParcaeGuard",
    "Đối chiếu thông lượng hữu ích, chi phí USD và phân rã thời gian GPU trên dấu vết AWS p3.2xlarge thực tế (2.400 lượt 1 giờ, 300 lượt 6 giờ, 350 lượt 12 giờ) cùng công cụ thay số trực tiếp vào công thức.",
)

tab5, tab1, tab2, tab4, tab3 = st.tabs(
    [
        "2.1 Xác suất & Công thức",
        "2.2 AWS 1 giờ (2.400 lượt)",
        "2.3 Ca chạy 6 giờ",
        "2.4 Sai số ARIMA",
        "2.5 ParcaeGuard (12 giờ)",
    ]
)

with tab5:
    render_section("2.1", "Mô phỏng thu hồi ngẫu nhiên theo xác suất và kiểm chứng công thức từng phút")
    render_note(
        "<b>Chế độ: Chạy trực tiếp (Live Simulation) · Quy tắc sinh kịch bản công bằng:</b> Phút 1 khởi đầu đủ GPU. Từ phút 2 trở đi, mỗi GPU đang hoạt động bị thu hồi độc lập với xác suất <i>p_loss</i>, "
        "và mỗi vị trí đã thiếu từ đầu phút được cấp bù với xác suất <i>p_return</i>. Bốn phương án chạy trên <b>cùng chuỗi sự kiện và cùng danh sách vị trí máy bị mất</b>."
    )
    st.latex(
        r"N_t = N_{t-1} - K_t + A_t,\qquad "
        r"Q_t = q(D_t, P_t)\,\max(0,\,60 - h_t),\qquad "
        r"G = \frac{\sum_{t=1}^{M} Q_t}{60\,M}"
    )

    model = st.selectbox(
        "Mô hình học sâu (chọn để xem ngay các thông số trích xuất đưa vào q(D_t, P_t) và h_t)",
        ALL_MODEL_KEYS,
        index=3,
        format_func=lambda k: build_model_spec(k).display_name,
    )
    render_model_extraction_box(build_model_spec(model), show_catalog_expander=True)

    with st.form("random_gpu_preemption"):
        c1, c2 = st.columns(2, gap="large")
        minutes = c1.number_input("Thời lượng mô phỏng M (phút)", 1, 120, 8)
        capacity = c1.number_input("Số lượng GPU ban đầu", 1, 32, 32)
        seed = c1.number_input("Hạt giống ngẫu nhiên (Seed)", 0, 2**31 - 1, 42)
        loss = c2.number_input("Xác suất thu hồi mỗi GPU / phút (%)", 0.0, 100.0, 3.0)
        recovery = c2.number_input("Xác suất cấp lại mỗi GPU đang thiếu / phút (%)", 0.0, 100.0, 20.0)
        go_run = st.form_submit_button("Thực thi mô phỏng và trích xuất phép tính", width="stretch")

    if go_run:
        st.session_state.pop("gpu_probability_result", None)
        try:
            with st.spinner("Đang thực thi mô phỏng cho 4 phương án..."):
                st.session_state["gpu_probability_result"] = run_scenario(
                    model, int(minutes), int(capacity), float(loss) / 100.0, float(recovery) / 100.0, int(seed)
                )
        except ValueError as exc:
            st.error(f"Tham số đầu vào không hợp lệ: {exc}")

    result = st.session_state.get("gpu_probability_result")
    if result is not None:
        res_model_name = build_model_spec(result["model"]).display_name
        if result["model"] != model:
            render_note(
                f"<b>Lưu ý đồng bộ:</b> Kết quả bên dưới đang là của <b>{res_model_name}</b>. "
                f"Nhấn <i>\"Thực thi mô phỏng và trích xuất phép tính\"</i> để chạy lại cho <b>{build_model_spec(model).display_name}</b>.",
                caution=True,
            )
        timeline = pd.DataFrame(result["timeline"])
        unit_item = "token" if result["unit"] == "tok/s" else "ảnh"
        best_pol = max(result["results"], key=lambda r: r["goodput"])

        render_metrics(
            [
                ("Số GPU khả dụng TB", f"{result['summary']['avg_gpus']:.1f} GPU", f"Thấp nhất: {result['summary']['min_gpus']} GPU"),
                ("Số đợt thu hồi", f"{result['summary']['preemption_events']} đợt", f"Tổng số lượt mất máy: {result['summary']['preempted_gpus']}"),
                ("Thông lượng cao nhất", best_pol["policy"], f"{best_pol['goodput']:,.1f} {result['unit']}"),
                ("Mô hình & Cấu hình", res_model_name, f"M = {result['parameters']['minutes']} phút · Seed = {result['parameters']['seed']}"),
            ]
        )

        st.markdown("**Thay số trực tiếp cho từng khoảng 60 giây**")
        policies = {r["policy"]: r for r in result["results"] if r["minute_math"]}
        sel_c1, sel_c2 = st.columns(2)
        policy = sel_c1.selectbox("Phương án cần kiểm tra công thức", list(policies))
        minute = sel_c2.selectbox("Phút thứ t", range(1, len(timeline) + 1), index=min(1, len(timeline) - 1))
        row = policies[policy]
        m = row["minute_math"][minute - 1]
        t = result["timeline"][minute - 1]

        if minute > 1:
            previous = result["timeline"][minute - 2]["gpus"]
            st.latex(rf"N_{{{minute}}} = {previous} - {t['removed']} + {t['added']} = {t['gpus']}\ \mathrm{{GPU}}")
        else:
            st.write(f"Phút 1 khởi đầu với **{t['gpus']} GPU**.")

        st.write(f"Cấu hình thực thi tại phút {minute}: **`D = {m['d']}, P = {m['p']}`**.")
        st.latex(rf"Q_{{{minute}}} = {m['throughput']:.3f} \times \max(0,\,60 - {m['downtime_s']:.3f}) \approx {m['units']:.2f}\ \mathrm{{{unit_item}}}")
        st.latex(rf"G = \frac{{{row['total_units']:.2f}}}{{{row['duration_s']:.0f}}} \approx {row['goodput']:.2f}\ \mathrm{{{result['unit']}}}")
        st.latex(
            rf"C = \frac{{{row['gpu_seconds']:.0f}}}{{3600}} \times {SPOT_GPU_PRICE_PER_HR} + \frac{{{row['duration_s']:.0f}}}{{3600}} \times {PARCAE_PS_CPU_PRICE_PER_HR} \approx {row['cost_usd']:.4f}\ \mathrm{{USD}}"
        )

        ch1, ch2 = st.columns(2, gap="medium")
        with ch1:
            fig_gpu = go.Figure()
            fig_gpu.add_trace(
                go.Scatter(
                    x=timeline["minute"] + 1,
                    y=timeline["gpus"],
                    mode="lines+markers",
                    name="Số GPU khả dụng",
                    line=dict(width=2.2, color="#162e52"),
                    fill="tozeroy",
                    fillcolor="rgba(22, 46, 82, 0.08)",
                )
            )
            max_gpus_y = max(int(timeline["gpus"].max()), int(result["parameters"]["capacity"]), 1) + 2
            style_plotly(
                fig_gpu,
                height=300,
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
                        line=dict(
                            width=2.8,
                            color=POLICY_COLORS.get(r_pol["policy"], "#111827"),
                            dash=POLICY_DASHES.get(r_pol["policy"], "solid"),
                        ),
                    )
                )
            fig_out.update_layout(hovermode="x unified")
            style_plotly(
                fig_out,
                height=300,
                x_title="Phút",
                y_title=f"Sản lượng mỗi phút ({unit_item})",
                lock_positive_y=True,
                y_upper=max_pm * 1.14 if max_pm > 0 else 1.0,
                y_tickformat=",d",
            )
            render_plotly(fig_out)

        res_table = pd.DataFrame(result["results"])[["policy", "goodput", "total_units", "cost_usd", "migrations", "rollbacks"]].rename(
            columns={
                "policy": "Phương án",
                "goodput": f"Thông lượng ({result['unit']})",
                "total_units": f"Tổng sản lượng ({unit_item})",
                "cost_usd": "Chi phí (USD)",
                "migrations": "Số lần tái cấu hình",
                "rollbacks": "Số lần rollback",
            }
        )
        st.dataframe(
            res_table,
            width="stretch",
            hide_index=True,
            column_config={
                f"Thông lượng ({result['unit']})": st.column_config.NumberColumn(format="%.1f"),
                f"Tổng sản lượng ({unit_item})": st.column_config.NumberColumn(format="%.0f"),
                "Chi phí (USD)": st.column_config.NumberColumn(format="$%.4f"),
            },
        )
        with st.expander("Xem chi tiết biến động và tập vị trí GPU bị thu hồi theo từng phút"):
            st.dataframe(timeline, width="stretch", hide_index=True)

        st.download_button(
            "Tải tệp kết quả JSON",
            json.dumps(result, indent=2, allow_nan=False),
            file_name="parcae_probability.json",
            mime="application/json",
        )

with tab1:
    render_section("2.2", "Đối chiếu trên 4 đoạn dấu vết AWS 1 giờ tiêu chuẩn (HA_SP, HA_DP, LA_DP, LA_SP)")
    render_note(
        "<b>Nguồn: Kết quả JSON dựng sẵn (<code>results/raw/macro_1h_summary.json</code>).</b> Tổng hợp từ <b>2.400 lượt mô phỏng</b> (5 mô hình × 4 đoạn dấu vết × 6 chính sách × 20 seed). "
        "Các nhãn <code>HA/LA</code> tương ứng độ sẵn sàng cao/thấp; <code>SP/DP</code> tương ứng tần suất thu hồi thưa/dày. "
        "Ngoài 4 phương án ở Phần 1, bảng bổ sung <b>On-Demand</b> (mốc trần cố định 32 GPU) và <b>Parcae-Ideal</b> (trần lý tưởng biết trước quỹ đạo GPU tương lai)."
    )
    if not m1h:
        st.warning("Chưa tìm thấy tệp `macro_1h_summary.json`.")
    else:
        col1, col2 = st.columns(2)
        sel_model = col1.selectbox("Chọn mô hình", ALL_MODEL_KEYS, index=3, format_func=lambda k: build_model_spec(k).display_name)
        sel_slice = col2.selectbox("Chọn đoạn dấu vết để phân rã GPU-hours", ["HA_SP", "HA_DP", "LA_DP", "LA_SP"])

        m_spec = build_model_spec(sel_model)
        res_slice = m1h["results"][sel_model]
        rows = [
            {
                "Trace": s_name,
                "Policy": pol,
                "Goodput": stats["mean_goodput"],
                "Std": stats["std_goodput"],
                "Cost / 1M ($)": stats["mean_cost_per_1m"],
                "Eff GPU %": stats["eff_gpu_pct"],
            }
            for s_name in ["HA_SP", "HA_DP", "LA_DP", "LA_SP"]
            for pol, stats in res_slice[s_name].items()
        ]
        df = pd.DataFrame(rows)
        fig = px.bar(
            df,
            x="Trace",
            y="Goodput",
            color="Policy",
            barmode="group",
            color_discrete_map=POLICY_COLORS,
            title=f"{m_spec.display_name} — Thông lượng hữu ích trung bình ({m_spec.unit_label})",
        )
        style_plotly(fig, height=370, x_title="Đoạn dấu vết AWS (1 giờ)", y_title=f"Goodput ({m_spec.unit_label})", lock_positive_y=True)
        render_plotly(fig)

        st.markdown(f"**Phân rã cơ cấu sử dụng GPU-hours (%) trên đoạn `{sel_slice}`**")
        b_rows = [{"Policy": pol, **stats["breakdown_pct"]} for pol, stats in res_slice[sel_slice].items()]
        df_b = pd.DataFrame(b_rows).melt(id_vars="Policy", var_name="Thành phần", value_name="Tỷ lệ (%)")
        comp_colors = {
            "effective": "#059669",
            "redundant": "#e69f00",
            "reconfig": "#2563eb",
            "checkpoint": "#dc2626",
            "unutilized": "#cbd5e1",
        }
        fig_b = px.bar(
            df_b,
            x="Policy",
            y="Tỷ lệ (%)",
            color="Thành phần",
            barmode="stack",
            color_discrete_map=comp_colors,
        )
        style_plotly(fig_b, height=340, x_title="Phương án", y_title="Tỷ lệ GPU-hours (%)", lock_positive_y=True, y_upper=105)
        render_plotly(fig_b)

with tab2:
    render_section("2.3", "Khảo sát ca chạy liên tục 6 giờ (H6_CONT: phút 90–450) và giới hạn của bộ dự báo")
    if not m6h:
        st.warning("Chưa tìm thấy tệp `macro_6h_h6_cont.json`.")
    else:
        render_note(
            "<b>Nguồn: Kết quả JSON dựng sẵn (<code>results/raw/macro_6h_h6_cont.json</code>) · Phân tích trung thực dự báo ARIMA:</b> "
            "Trên chuỗi 6 giờ thực tế <code>H6_CONT</code>, <b>Parcae-Proactive</b> vẫn vượt <b>Parcae-Reactive</b> "
            "(GPT-2 1.5B: <b>36.322,0</b> vs <b>34.221,4 tok/s</b>, +6,1%; GPT-3 6.7B: <b>10.288,0</b> vs <b>7.977,5 tok/s</b>, +29,0%), "
            "nhưng chi phí tái cấu hình tăng cao (<b>8,9%</b> vs <b>3,3%</b> GPU-hours trên GPT-2) và vẫn hụt <b>5,2%</b> so với <b>Parcae-Ideal</b> (38.295,6 tok/s) "
            "do một số lần chuyển cấu hình đón đầu sai nhịp khi dấu vết đảo chiều đột ngột. Ở các chế độ biến động nhiễu mạnh hơn (Tab 2.5: <code>IID_30p</code>, <code>DIURNAL_WAVE</code>), "
            "Parcae-Proactive tụt xuống thấp hơn Parcae-Reactive <b>5,4%–5,9%</b> — đây là động lực thiết kế <b>ParcaeGuard</b>.",
            caution=True,
        )
        fig_tr = go.Figure()
        fig_tr.add_trace(
            go.Scatter(
                y=m6h["trace_gpu_series"],
                fill="tozeroy",
                fillcolor="rgba(22, 46, 82, 0.08)",
                name="Số Spot GPU khả dụng",
                line=dict(color="#162e52", width=2),
            )
        )
        style_plotly(fig_tr, height=240, x_title="Phút (trong đoạn 6 giờ)", y_title="Số GPU", lock_positive_y=True, y_upper=35)
        render_plotly(fig_tr)

        cum = m6h.get("gpt2_cumulative_billion_tokens", {})
        if cum:
            fig_c = go.Figure()
            for pol, series in cum.items():
                fig_c.add_trace(
                    go.Scatter(
                        y=series,
                        name=pol,
                        line=dict(
                            width=2.9,
                            color=POLICY_COLORS.get(pol, "#111827"),
                            dash=POLICY_DASHES.get(pol, "solid"),
                        ),
                    )
                )
            fig_c.update_layout(title="GPT-2 (1.5B) — Sản lượng tích lũy theo thời gian (Tỷ token)", hovermode="x unified")
            style_plotly(fig_c, height=340, x_title="Phút", y_title="Tỷ token tích lũy", lock_positive_y=True)
            render_plotly(fig_c)

        rows_6 = [
            {
                "Mô hình": build_model_spec(m_key).display_name,
                "Phương án": pol,
                "Thông lượng TB": round(st_d["mean_goodput"], 1),
                "Chi phí / 1M đơn vị ($)": round(st_d["mean_cost_per_1m"], 4) if st_d["mean_cost_per_1m"] else None,
                "Hiệu suất GPU (%)": round(st_d["eff_gpu_pct"], 1),
            }
            for m_key, pol_map in m6h["results"].items()
            for pol, st_d in pol_map.items()
        ]
        st.dataframe(pd.DataFrame(rows_6), width="stretch", hide_index=True)

with tab3:
    render_section("2.5", "Cải tiến 1 — ParcaeGuard: Cổng kiểm soát kỹ năng dự báo nhân quả (EWMA + Hysteresis)")
    if not m12h or not mstress:
        st.warning("Chưa tìm thấy dữ liệu đánh giá ParcaeGuard.")
    else:
        render_note(
            "<b>Nguồn: Kết quả JSON dựng sẵn (<code>macro_guard_stress.json</code> & <code>macro_12h_guard.json</code>) · Nguyên lý ParcaeGuard:</b> "
            "So sánh trực tuyến sai số trung bình trượt mũ (EWMA) của ARIMA với phép dự báo giữ nguyên hiện trạng (persistence). "
            "Khi chỉ số kỹ năng dự báo suy giảm dưới ngưỡng trễ (<i>hysteresis</i>), cổng tự động chặn các quyết định tái cấu hình chủ động mạo hiểm và quay về chế độ phản ứng an toàn.<br>"
            "• <b>Điểm mạnh ghi nhận:</b> Trên các chế độ biến động gắt <code>IID_30p</code> (<b>28.972</b> vs 28.348 tok/s), <code>DIURNAL_WAVE</code> (<b>28.027</b> vs 26.967 tok/s, +3,9%) "
            "và trên <b>GPT-3 (6.7B) 12 giờ</b> (<b>7.630,9</b> vs 7.021,1 tok/s, <b>+8,7%</b>; giảm thời gian <i>reconfig</i> từ 24,4% xuống 5,1%), ParcaeGuard cải thiện rõ rệt so với Parcae-Proactive.<br>"
            "• <b>Đánh đổi trung thực:</b> Trên các kịch bản mà ARIMA dự báo khá tốt như <b>GPT-2 (1.5B) 12 giờ</b> (29.018,8 vs 32.556,5 tok/s) hay <code>MARKOV_BURST</code> (28.706,7 vs 30.088,3 tok/s), "
            "ngưỡng trễ bảo thủ của cổng làm giảm số lần mở rộng sớm và tăng tỷ lệ GPU chưa dùng (<i>unutilized</i> = 29,2%)."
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
            title="So sánh thông lượng GPT-2 (1.5B) trên 3 chế độ biến động tổng hợp",
        )
        style_plotly(fig_s, height=350, x_title="Chế độ biến động", y_title="Goodput (tok/s)", lock_positive_y=True)
        render_plotly(fig_s)

        st.markdown("**Tổng hợp thông lượng trên toàn bộ dấu vết AWS 12 giờ (708 phút)**")
        r12 = [
            {"Mô hình": build_model_spec(m_key).display_name, "Phương án": pol, "Thông lượng TB": round(st_d["mean_goodput"], 1)}
            for m_key, pmap in m12h["results"].items()
            for pol, st_d in pmap.items()
        ]
        st.dataframe(pd.DataFrame(r12), width="stretch", hide_index=True)

with tab4:
    render_section("2.4", "Đánh giá sai số dự báo L1 của ARIMA(1,1,0) trên chuỗi 12 giờ AWS")
    if not pred_eval:
        st.warning("Chưa tìm thấy tệp `predictor_eval.json`.")
    else:
        l1_rows = [
            {
                "Phương pháp dự báo": pred_name,
                "Tầm nhìn dự báo I (phút)": int(h),
                "Sai số tuyệt đối TB L1 (GPU)": round(vals["mean_l1"], 3),
                "Độ lệch chuẩn L1 (GPU)": round(vals["std_l1"], 3),
            }
            for pred_name, hmap in pred_eval["l1_errors"].items()
            for h, vals in hmap.items()
        ]
        render_note(
            "<b>Nguồn: Kết quả JSON dựng sẵn (<code>results/raw/predictor_eval.json</code>).</b> "
            "Đánh giá sai số dự báo tuyệt đối trung bình (L1) của ARIMA(1,1,0) so với các đường cơ sở trên toàn bộ chuỗi 708 phút AWS p3trace."
        )
        st.dataframe(pd.DataFrame(l1_rows), width="stretch", hide_index=True)

        fig_p = go.Figure()
        fig_p.add_trace(
            go.Scatter(
                y=pred_eval["trace_12h_real"],
                name="Số GPU thực tế (AWS p3trace)",
                line=dict(color="#162e52", width=2),
            )
        )
        fig_p.add_trace(
            go.Scatter(
                y=pred_eval["trace_12h_arima_h12_i4"],
                name="Dự báo cuốn chiếu ARIMA(1,1,0)",
                line=dict(color="#b45309", width=1.9, dash="dash"),
            )
        )
        fig_p.update_layout(title="Quỹ đạo số lượng GPU khả dụng thực tế và đường dự báo ARIMA(1,1,0)", hovermode="x unified")
        style_plotly(fig_p, height=350, x_title="Phút", y_title="Số GPU khả dụng", lock_positive_y=True, y_upper=35)
        render_plotly(fig_p)

st.divider()
render_page_nav(
    "pages/2_Micro_SimPy_DES.py",
    label="Tiếp theo — Phần 3: Mô phỏng Vi mô bằng SimPy (Lịch 1F1B, Ngắt giữa bước & Mạng phân cấp NVLink) →",
)
