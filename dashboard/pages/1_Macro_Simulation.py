"""Trang 2 — Thực nghiệm Vĩ mô 32 Spot GPU (Xác suất, AWS 1h/6h, Sai số ARIMA & Cải tiến 1 ParcaeGuard)."""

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
    render_big_stat,
    render_formula_banner,
    render_header,
    render_metrics,
    render_model_extraction_box,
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
    "05–07 / THỰC NGHIỆM VĨ MÔ & CẢI TIẾN 1",
    "Đánh giá Hiệu năng Dài hạn trên Cụm 32 Spot GPU và ParcaeGuard",
    "Đối chiếu thông lượng hữu ích, chi phí USD và phân rã thời gian GPU trên dấu vết AWS p3.2xlarge thực tế (2.400 lượt 1 giờ, 300 lượt 6 giờ, 350 lượt 12 giờ) cùng công cụ thay số trực tiếp.",
)

tab5, tab1, tab2, tab4, tab3 = st.tabs(
    [
        "2.1 Xác suất",
        "2.2 AWS 1 giờ",
        "2.3 AWS 6 giờ",
        "2.4 Sai số ARIMA",
        "2.5 ParcaeGuard",
    ]
)

with tab5:
    render_section("05 / KIỂM CHỨNG CÔNG THỨC", "Mô phỏng thu hồi ngẫu nhiên theo xác suất và thay số từng phút")
    render_pill_label("LIVE SIMULATION", "Cả 4 phương án chạy trên cùng chuỗi sự kiện và cùng danh sách vị trí GPU bị mất.", tone="green")
    render_formula_banner(
        "N<sub>t</sub> = N<sub>t−1</sub> − K<sub>t</sub> + A<sub>t</sub> &nbsp;&nbsp;|&nbsp;&nbsp; Q<sub>t</sub> = q(D<sub>t</sub>, P<sub>t</sub>) · max(0, 60 − h<sub>t</sub>) &nbsp;&nbsp;|&nbsp;&nbsp; G = ΣQ<sub>t</sub> / (60·M)",
        "Phút 1 khởi đầu đủ GPU · Từ phút 2 trở đi mỗi GPU đang chạy bị thu hồi với xác suất p_loss, vị trí thiếu cấp lại với xác suất p_return",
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
                    line=dict(width=2.5, color="#164e96"),
                    fill="tozeroy",
                    fillcolor="rgba(22, 78, 150, 0.08)",
                )
            )
            max_gpus_y = max(int(timeline["gpus"].max()), int(result["parameters"]["capacity"]), 1) + 2
            fig_gpu.update_layout(title="Biến động số lượng GPU khả dụng")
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
            fig_out.update_layout(title=f"Sản lượng hoàn thành từng phút ({unit_item})", hovermode="x unified")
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

        res_rows = [
            [
                f"<strong>{r['policy']}</strong>",
                f"{r['goodput']:,.1f}",
                f"{round(r['total_units']):,}",
                f"${r['cost_usd']:.4f}",
                str(r["migrations"]),
                str(r["rollbacks"]),
            ]
            for r in result["results"]
        ]
        render_styled_table(
            ["Phương án", f"Goodput ({result['unit']})", f"Tổng ({unit_item})", "Chi phí ($)", "Tái cấu hình", "Rollback"],
            res_rows,
            align=["left", "right", "right", "right", "center", "center"],
        )
        with st.expander("Xem chi tiết biến động và tập vị trí GPU bị thu hồi theo từng phút"):
            st.dataframe(timeline, width="stretch", hide_index=True)

        st.download_button(
            "Tải tệp kết quả JSON",
            json.dumps(result, indent=2, allow_nan=False),
            file_name="parcae_probability.json",
            mime="application/json",
        )
    render_source("Chạy trực tiếp từ simulator/probability_experiment.py; kiểm tra bảo toàn GPU-seconds bằng simulator/validator.py.")

with tab1:
    render_section("05 / THỰC NGHIỆM VĨ MÔ · 1 GIỜ", "Đối chiếu trên 4 đoạn dấu vết AWS 1 giờ tiêu chuẩn")
    render_pill_label("JSON DỰNG SẴN", "2.400 lượt mô phỏng (5 mô hình × 4 đoạn dấu vết × 6 chính sách × 20 seed).", tone="blue")
    render_note(
        "Các nhãn <code>HA/LA</code> tương ứng độ sẵn sàng cao/thấp; <code>SP/DP</code> tương ứng tần suất thu hồi thưa/dày. "
        "Bảng bổ sung <b>On-Demand</b> (mốc trần cố định 32 GPU, $3.06/h) và <b>Parcae-Ideal</b> (trần lý tưởng biết trước quỹ đạo tương lai)."
    )
    if not m1h:
        st.warning("Chưa tìm thấy tệp `macro_1h_summary.json`.")
    else:
        col1, col2 = st.columns(2)
        sel_model = col1.selectbox("Chọn mô hình", ALL_MODEL_KEYS, index=3, format_func=lambda k: build_model_spec(k).display_name)
        sel_slice = col2.selectbox("Chọn đoạn dấu vết để phân rã GPU-hours & xem chi phí", ["HA_SP", "HA_DP", "LA_DP", "LA_SP"])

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

        # Styled cost & goodput summary table for selected slice (content improvement #2)
        st.markdown(f"**Bảng chi phí và hiệu suất trên đoạn `{sel_slice}` ({m_spec.display_name})**")
        unit_m = "1M token" if m_spec.unit_label == "tok/s" else "1M ảnh"
        sl_rows = [
            [
                f"<strong>{pol}</strong>",
                f"{stats['mean_goodput']:,.1f} ± {stats['std_goodput']:,.1f}",
                f"${stats['mean_cost_per_1m']:.4f}" if stats["mean_cost_per_1m"] is not None else "N/A",
                f"{stats['eff_gpu_pct']:.1f}%",
                f"{stats['mean_migrations']:.1f}",
                f"{stats['mean_rollbacks']:.1f}",
            ]
            for pol, stats in res_slice[sel_slice].items()
        ]
        render_styled_table(
            ["Phương án", f"Goodput TB ± Std ({m_spec.unit_label})", f"Chi phí / {unit_m}", "Eff. GPU (%)", "Tái cấu hình TB", "Rollback TB"],
            sl_rows,
            align=["left", "right", "right", "right", "center", "center"],
        )

        b_rows = [{"Policy": pol, **stats["breakdown_pct"]} for pol, stats in res_slice[sel_slice].items()]
        df_b = pd.DataFrame(b_rows).melt(id_vars="Policy", var_name="Thành phần", value_name="Tỷ lệ (%)")
        comp_colors = {
            "effective": "#1f7a2e",
            "redundant": "#e69f00",
            "reconfig": "#164e96",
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
            title=f"Phân rã cơ cấu sử dụng GPU-hours (%) trên đoạn {sel_slice}",
        )
        style_plotly(fig_b, height=340, x_title="Phương án", y_title="Tỷ lệ GPU-hours (%)", lock_positive_y=True, y_upper=105)
        render_plotly(fig_b)

        od_cost = res_slice[sel_slice]["On-Demand"]["mean_cost_per_1m"]
        pp_cost = res_slice[sel_slice]["Parcae-Proactive"]["mean_cost_per_1m"]
        if od_cost and pp_cost:
            save_pct = 100.0 * (od_cost - pp_cost) / od_cost
            render_takeaway(
                f"Trên {m_spec.display_name} ({sel_slice}): Parcae-Proactive giảm chi phí mỗi {unit_m} khoảng {save_pct:.1f}% so với On-Demand (${pp_cost:.4f} vs ${od_cost:.4f}) và giữ 0 rollback.",
                tone="green",
            )
    render_source("results/raw/macro_1h_summary.json (2.400 lượt chạy, validator_errors = 0).")

with tab2:
    render_section("05 / THỰC NGHIỆM VĨ MÔ · 6 GIỜ", "Khảo sát ca chạy liên tục 6 giờ (H6_CONT: phút 90–450)")
    render_pill_label("JSON DỰNG SẴN", "300 lượt mô phỏng liên tục trên chuỗi biến động thực tế 6 giờ.", tone="blue")
    if not m6h:
        st.warning("Chưa tìm thấy tệp `macro_6h_h6_cont.json`.")
    else:
        g2_pro = m6h["results"]["gpt-1.5b"]["Parcae-Proactive"]["mean_goodput"]
        g2_rea = m6h["results"]["gpt-1.5b"]["Parcae-Reactive"]["mean_goodput"]
        g2_idl = m6h["results"]["gpt-1.5b"]["Parcae-Ideal"]["mean_goodput"]
        g3_pro = m6h["results"]["gpt-6.7b"]["Parcae-Proactive"]["mean_goodput"]
        g3_rea = m6h["results"]["gpt-6.7b"]["Parcae-Reactive"]["mean_goodput"]

        cs1, cs2, cs3 = st.columns(3, gap="medium")
        with cs1:
            render_big_stat(f"+{100.0 * (g2_pro - g2_rea) / g2_rea:.1f}%", "GPT-2 (1.5B): Proactive vs Reactive", f"{g2_pro:,.1f} vs {g2_rea:,.1f} tok/s", green=True)
        with cs2:
            render_big_stat(f"+{100.0 * (g3_pro - g3_rea) / g3_rea:.1f}%", "GPT-3 (6.7B): Proactive vs Reactive", f"{g3_pro:,.1f} vs {g3_rea:,.1f} tok/s", green=True)
        with cs3:
            render_big_stat(f"−{100.0 * (g2_idl - g2_pro) / g2_idl:.1f}%", "GPT-2 (1.5B): Hụt vs Ideal", f"{g2_pro:,.1f} vs {g2_idl:,.1f} tok/s")

        fig_tr = go.Figure()
        fig_tr.add_trace(
            go.Scatter(
                y=m6h["trace_gpu_series"],
                fill="tozeroy",
                fillcolor="rgba(22, 78, 150, 0.10)",
                name="Số Spot GPU khả dụng",
                line=dict(color="#164e96", width=2.2),
            )
        )
        fig_tr.update_layout(title="Biến động số Spot GPU khả dụng trong ca chạy 6 giờ (H6_CONT)")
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
            style_plotly(fig_c, height=345, x_title="Phút", y_title="Tỷ token tích lũy", lock_positive_y=True)
            render_plotly(fig_c)

        rows_6 = [
            [
                build_model_spec(m_key).display_name,
                f"<strong>{pol}</strong>",
                f"{st_d['mean_goodput']:,.1f}",
                f"${st_d['mean_cost_per_1m']:.4f}" if st_d["mean_cost_per_1m"] else "N/A",
                f"{st_d['eff_gpu_pct']:.1f}%",
            ]
            for m_key, pol_map in m6h["results"].items()
            for pol, st_d in pol_map.items()
        ]
        render_styled_table(
            ["Mô hình", "Phương án", "Thông lượng TB", "Chi phí / 1M đơn vị", "Hiệu suất GPU (%)"],
            rows_6,
            align=["left", "left", "right", "right", "right"],
        )

        render_takeaway(
            "Trên dấu vết 6 giờ H6_CONT, Parcae-Proactive vẫn vượt Parcae-Reactive nhưng chi phí tái cấu hình tăng cao (8,9% vs 3,3% GPU-hours trên GPT-2) do chuyển cấu hình đón đầu sai nhịp khi dấu vết đảo chiều đột ngột.",
            tone="amber",
        )
    render_source("results/raw/macro_6h_h6_cont.json (300 lượt chạy, validator_errors = 0).")

with tab4:
    render_section("06 / SAI SỐ DỰ BÁO", "Đánh giá sai số dự báo L1 của ARIMA(1,1,0) trên chuỗi 12 giờ AWS")
    render_pill_label("JSON DỰNG SẴN", "Đối chiếu sai số L1 trên toàn bộ chuỗi 708 phút AWS p3trace.", tone="blue")
    if not pred_eval:
        st.warning("Chưa tìm thấy tệp `predictor_eval.json`.")
    else:
        l1_map = pred_eval["l1_errors"]
        l1_rows = [
            [
                f"<strong>{pred_name}</strong>",
                f"{int(h)} phút",
                f"{vals['mean_l1']:.3f} GPU",
                f"{vals['std_l1']:.3f} GPU",
            ]
            for pred_name, hmap in l1_map.items()
            for h, vals in hmap.items()
        ]
        render_styled_table(
            ["Phương pháp dự báo", "Tầm nhìn I", "Sai số tuyệt đối TB L1", "Độ lệch chuẩn L1"],
            l1_rows,
            align=["left", "center", "right", "right"],
        )

        fig_p = go.Figure()
        fig_p.add_trace(
            go.Scatter(
                y=pred_eval["trace_12h_real"],
                name="Số GPU thực tế (AWS p3trace)",
                line=dict(color="#164e96", width=2.3),
            )
        )
        fig_p.add_trace(
            go.Scatter(
                y=pred_eval["trace_12h_arima_h12_i4"],
                name="Dự báo cuốn chiếu ARIMA(1,1,0)",
                line=dict(color="#e69f00", width=2.1, dash="dash"),
            )
        )
        fig_p.update_layout(title="Quỹ đạo số lượng GPU khả dụng thực tế và đường dự báo ARIMA(1,1,0)", hovermode="x unified")
        style_plotly(fig_p, height=350, x_title="Phút", y_title="Số GPU khả dụng", lock_positive_y=True, y_upper=35)
        render_plotly(fig_p)

        # Honest L1 takeaway (content improvement #1)
        ca = l1_map.get("CurrentAvailable", {})
        ar = l1_map.get("ARIMA", {})
        if ca and ar:
            render_takeaway(
                f"Phân tích trung thực: Trên toàn chuỗi 708 phút, đường cơ sở giữ nguyên hiện trạng CurrentAvailable có L1 thấp hơn nhẹ so với ARIMA(1,1,0) "
                f"(I = 2 / 6 / 12 phút: {ca['2']['mean_l1']:.3f} / {ca['6']['mean_l1']:.3f} / {ca['12']['mean_l1']:.3f} vs "
                f"{ar['2']['mean_l1']:.3f} / {ar['6']['mean_l1']:.3f} / {ar['12']['mean_l1']:.3f} GPU). "
                f"Chính vì không phải lúc nào ARIMA cũng thắng persistence, nhóm đề xuất cổng ParcaeGuard ở mục 2.5 để so sánh trực tuyến hai bộ dự báo này.",
                tone="amber",
            )
    render_source("results/raw/predictor_eval.json (684 mẫu trượt nhân quả trên AWS p3trace 708 phút).")

with tab3:
    render_section("07 / CẢI TIẾN 1 · PARCAEGUARD", "Cổng kiểm soát kỹ năng dự báo nhân quả (EWMA + Hysteresis)")
    render_pill_label("NHÓM CẢI TIẾN", "So sánh trực tuyến sai số EWMA giữa ARIMA và persistence theo thời gian thực.", tone="green")
    if not m12h or not mstress:
        st.warning("Chưa tìm thấy dữ liệu đánh giá ParcaeGuard.")
    else:
        g3_12_guard = m12h["results"]["gpt-6.7b"]["ParcaeGuard"]["mean_goodput"]
        g3_12_pro = m12h["results"]["gpt-6.7b"]["Parcae-Proactive"]["mean_goodput"]
        g3_rc_pro = m12h["results"]["gpt-6.7b"]["Parcae-Proactive"]["breakdown_pct"]["reconfig"]
        g3_rc_guard = m12h["results"]["gpt-6.7b"]["ParcaeGuard"]["breakdown_pct"]["reconfig"]
        di_guard = mstress["results"]["DIURNAL_WAVE"]["ParcaeGuard"]["mean_goodput"]
        di_pro = mstress["results"]["DIURNAL_WAVE"]["Parcae-Proactive"]["mean_goodput"]

        cs1, cs2, cs3 = st.columns(3, gap="medium")
        with cs1:
            render_big_stat(f"+{100.0 * (g3_12_guard - g3_12_pro) / g3_12_pro:.1f}%", "GPT-3 (6.7B) 12 giờ", f"{g3_12_guard:,.1f} vs {g3_12_pro:,.1f} tok/s", green=True)
        with cs2:
            render_big_stat(f"{g3_rc_pro:.1f}% → {g3_rc_guard:.1f}%", "Thời gian tái cấu hình GPT-3", "Cắt giảm chuyển đổi sai nhịp", green=True)
        with cs3:
            render_big_stat(f"+{100.0 * (di_guard - di_pro) / di_pro:.1f}%", "Sóng chu kỳ DIURNAL_WAVE", f"{di_guard:,.0f} vs {di_pro:,.0f} tok/s", green=True)

        render_note(
            "<b>Nguyên lý hoạt động:</b> Khi chỉ số kỹ năng dự báo của ARIMA so với persistence suy giảm dưới ngưỡng trễ (<i>hysteresis</i>), cổng tự động chặn chuyển cấu hình chủ động mạo hiểm và quay về chế độ phản ứng.<br>"
            "<b>Đánh đổi trung thực:</b> Trên kịch bản ARIMA dự báo tốt như <b>GPT-2 (1.5B) 12 giờ</b> "
            f"({m12h['results']['gpt-1.5b']['ParcaeGuard']['mean_goodput']:,.1f} vs {m12h['results']['gpt-1.5b']['Parcae-Proactive']['mean_goodput']:,.1f} tok/s) "
            f"hay <code>MARKOV_BURST</code> ({mstress['results']['MARKOV_BURST']['ParcaeGuard']['mean_goodput']:,.1f} vs {mstress['results']['MARKOV_BURST']['Parcae-Proactive']['mean_goodput']:,.1f} tok/s), "
            f"ngưỡng trễ bảo thủ làm tăng tỷ lệ GPU chưa dùng (<i>unutilized</i> = {m12h['results']['gpt-1.5b']['ParcaeGuard']['breakdown_pct']['unutilized']:.1f}%).",
            caution=True,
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
            [
                build_model_spec(m_key).display_name,
                f"<strong>{pol}</strong>",
                f"{st_d['mean_goodput']:,.1f}",
                f"{st_d['eff_gpu_pct']:.1f}%",
                f"{st_d['breakdown_pct']['reconfig']:.1f}%",
            ]
            for m_key, pmap in m12h["results"].items()
            for pol, st_d in pmap.items()
        ]
        render_styled_table(
            ["Mô hình", "Phương án", "Thông lượng TB", "Eff. GPU (%)", "Reconfig (%)"],
            r12,
            align=["left", "left", "right", "right", "right"],
        )
        render_takeaway("ParcaeGuard phát huy rõ nhất khi mô hình lớn chịu chi phí tái cấu hình nặng (GPT-3) hoặc chuỗi biến động nhiễu cao (IID_30p, DIURNAL_WAVE).", tone="green")
    render_source("results/raw/macro_guard_stress.json & results/raw/macro_12h_guard.json (350 lượt 12h + stress 15 seeds).")

st.divider()
render_page_nav(
    "pages/2_Micro_SimPy_DES.py",
    label="Tiếp theo — Trang 3: Thực nghiệm Vi mô SimPy DES (1F1B, Gantt 120s & Cải tiến 2 Mạng 2 tầng NVLink) →",
)
