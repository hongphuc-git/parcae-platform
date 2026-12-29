"""Page 1: Macro 32-GPU Simulation (1h, 6h H6_CONT, 12h & ParcaeGuard)."""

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

from simulator.models import (ALL_MODEL_KEYS, build_model_spec, SPOT_GPU_PRICE_PER_HR, PARCAE_PS_CPU_PRICE_PER_HR)
from simulator.probability_experiment import run_scenario

RAW_DIR = ROOT / "results" / "raw"

st.title("📊 Macro Simulation — 32 Virtual Spot GPUs")


def load_json(name: str):
    p = RAW_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


m1h = load_json("macro_1h_summary.json")
m6h = load_json("macro_6h_h6_cont.json")
m12h = load_json("macro_12h_guard.json")
mstress = load_json("macro_guard_stress.json")
pred_eval = load_json("predictor_eval.json")

tab5, tab1, tab2, tab3, tab4 = st.tabs(["Nhập số và tính", "1h Canonical Traces", "6h Continuous (H6_CONT)", "12h & ParcaeGuard", "ARIMA Predictor"])

with tab1:
    st.caption("Kết quả benchmark đã lưu. Để đổi thông số và chạy lại, dùng tab Nhập số và tính.")
    if not m1h:
        st.warning("Chưa có `macro_1h_summary.json`. Hãy chạy `simulator.run_experiments`.")
    else:
        col1, col2 = st.columns(2)
        sel_model = col1.selectbox("Mô hình", ALL_MODEL_KEYS, index=3, format_func=lambda k: build_model_spec(k).display_name)
        sel_slice = col2.selectbox("Đoạn trace 1h", ["HA_SP", "HA_DP", "LA_DP", "LA_SP"])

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
        fig = px.bar(df, x="Trace", y="Goodput", color="Policy", barmode="group", title=f"{build_model_spec(sel_model).display_name} — Goodput across 4 1h Traces")
        st.plotly_chart(fig, use_container_width=True)

        # Breakdown for selected slice
        st.subheader(f"Phân rã GPU-hours (%) trên {sel_slice}")
        b_rows = []
        for pol, stats in res_slice[sel_slice].items():
            bp = stats["breakdown_pct"]
            b_rows.append({"Policy": pol, **bp})
        df_b = pd.DataFrame(b_rows).melt(id_vars="Policy", var_name="Component", value_name="Percent")
        fig_b = px.bar(df_b, x="Policy", y="Percent", color="Component", barmode="stack")
        st.plotly_chart(fig_b, use_container_width=True)

with tab2:
    if not m6h:
        st.warning("Chưa có `macro_6h_h6_cont.json`. Hãy chạy `simulator.run_extended_audit`.")
    else:
        st.subheader("6-Hour Continuous Trace (H6_CONT, min 90-450)")
        fig_tr = go.Figure()
        fig_tr.add_trace(go.Scatter(y=m6h["trace_gpu_series"], fill="tozeroy", name="Available Spot GPUs"))
        fig_tr.update_layout(height=240, xaxis_title="Minute", yaxis_title="GPUs")
        st.plotly_chart(fig_tr, use_container_width=True)

        cum = m6h.get("gpt2_cumulative_billion_tokens", {})
        if cum:
            fig_c = go.Figure()
            for pol, series in cum.items():
                fig_c.add_trace(go.Scatter(y=series, name=pol))
            fig_c.update_layout(title="GPT-2 (1.5B) Cumulative Tokens Over 6 Hours", xaxis_title="Minute", yaxis_title="Billion Tokens")
            st.plotly_chart(fig_c, use_container_width=True)

        rows_6 = []
        for m_key, pol_map in m6h["results"].items():
            for pol, st_d in pol_map.items():
                rows_6.append(
                    {
                        "Model": build_model_spec(m_key).display_name,
                        "Policy": pol,
                        "Mean Goodput": round(st_d["mean_goodput"], 1),
                        "Cost / 1M ($)": round(st_d["mean_cost_per_1m"], 4) if st_d["mean_cost_per_1m"] else None,
                        "Eff GPU %": round(st_d["eff_gpu_pct"], 1),
                    }
                )
        st.dataframe(pd.DataFrame(rows_6), use_container_width=True, hide_index=True)

with tab3:
    if not m12h or not mstress:
        st.warning("Chưa có `macro_12h_guard.json` hoặc `macro_guard_stress.json`. Hãy chạy `simulator.run_improvements`.")
    else:
        st.subheader("Cải tiến 1: ParcaeGuard trên 3 chế độ Stress tổng hợp (GPT-2 1.5B)")
        s_rows = []
        for reg, pmap in mstress["results"].items():
            for pol, st_d in pmap.items():
                s_rows.append({"Regime": reg, "Policy": pol, "Goodput (tok/s)": st_d["mean_goodput"]})
        st.plotly_chart(px.bar(pd.DataFrame(s_rows), x="Regime", y="Goodput (tok/s)", color="Policy", barmode="group"), use_container_width=True)

        st.subheader("Toàn chuỗi 12h AWS (708 phút)")
        r12 = []
        for m_key, pmap in m12h["results"].items():
            for pol, st_d in pmap.items():
                r12.append({"Model": build_model_spec(m_key).display_name, "Policy": pol, "Mean Goodput": round(st_d["mean_goodput"], 1)})
        st.dataframe(pd.DataFrame(r12), use_container_width=True, hide_index=True)

with tab4:
    if not pred_eval:
        st.warning("Chưa có `predictor_eval.json`.")
    else:
        l1_rows = []
        for pred_name, hmap in pred_eval["l1_errors"].items():
            for h, vals in hmap.items():
                l1_rows.append({"Predictor": pred_name, "Horizon (min)": int(h), "Mean L1 (GPUs)": round(vals["mean_l1"], 3), "Std L1": round(vals["std_l1"], 3)})
        st.dataframe(pd.DataFrame(l1_rows), use_container_width=True, hide_index=True)

        fig_p = go.Figure()
        fig_p.add_trace(go.Scatter(y=pred_eval["trace_12h_real"], name="Real AWS Spot GPUs"))
        fig_p.add_trace(go.Scatter(y=pred_eval["trace_12h_arima_h12_i4"], name="ARIMA(1,1,0) Predicted", line=dict(dash="dash")))
        fig_p.update_layout(title="12h AWS Spot Trace vs Rolling ARIMA(1,1,0)", xaxis_title="Minute", yaxis_title="# Available GPUs")
        st.plotly_chart(fig_p, use_container_width=True)


with tab5:
    st.subheader("Thử thu hồi GPU theo xác suất")
    st.caption("Kịch bản giả lập, không thay thế lịch AWS và không tắt GPU thật. "
               "Mỗi phút sau phút đầu, GPU đang có có thể bị thu hồi và máy đã thiếu có thể được cấp lại. "
               "Các chính sách dùng chung lịch và vị trí GPU bị mất.")
    st.latex(r'N_t=N_{t-1}-K_t+A_t,\quad Q_t=q(D_t,P_t)\max(0,60-h_t),\quad G=\frac{\sum_t Q_t}{60M}')
    st.caption("N là GPU còn lại; K là số bị thu hồi; A là số cấp lại. Với Parcae, q là tốc độ theo cấu hình D nhánh × P GPU, h là số giây bận khởi tạo hoặc chuyển cấu hình trong phút, M là số phút. G là thông lượng hữu ích cả lượt chạy.")
    with st.form("random_gpu_preemption"):
        c1, c2 = st.columns(2)
        model = c1.selectbox("Mô hình", ALL_MODEL_KEYS, index=3, format_func=lambda k: build_model_spec(k).display_name)
        minutes = c1.number_input("Thời lượng (phút)", 1, 120, 8)
        capacity = c1.number_input("Số GPU ban đầu", 1, 32, 32)
        loss = c2.number_input("Xác suất mất mỗi GPU/phút (%)", 0.0, 100.0, 3.0)
        recovery = c2.number_input("Xác suất cấp lại mỗi GPU đang thiếu/phút (%)", 0.0, 100.0, 20.0)
        seed = c2.number_input("Seed của kịch bản", 0, 2**31 - 1, 42)
        go_run = st.form_submit_button("Chạy mô phỏng")
    if go_run:
        st.session_state.pop("gpu_probability_result", None)
        try:
            with st.spinner("Đang so sánh các chính sách..."):
                st.session_state["gpu_probability_result"] = run_scenario(model, minutes, capacity, loss/100, recovery/100, seed)
        except ValueError as exc:
            st.error(f"Mô phỏng không hợp lệ: {exc}")
    result = st.session_state.get("gpu_probability_result")
    if result is not None:
        st.write("Thông số của lượt chạy hiển thị", result["parameters"])
        timeline = pd.DataFrame(result["timeline"])
        st.markdown("#### Xem phép tính của một phút")
        policies = {r["policy"]: r for r in result["results"] if r["minute_math"]}
        policy = st.selectbox("Phương án để xem công thức", list(policies))
        row = policies[policy]
        minute = st.selectbox("Phút cần xem", range(1, len(timeline)+1), index=min(1, len(timeline)-1))
        m = row["minute_math"][minute-1]
        t = result["timeline"][minute-1]
        if minute > 1:
            previous = result["timeline"][minute-2]["gpus"]
            st.latex(rf'N_{{{minute}}}={previous}-{t["removed"]}+{t["added"]}={t["gpus"]}')
        else:
            st.write(f"Bắt đầu với {t['gpus']} GPU.")
        st.write(f"Cấu hình trong phút: **{m['d']} nhánh × {m['p']} GPU**.")
        st.latex(rf'Q_{{{minute}}}={m["throughput"]:.3f}\times\max(0,60-{m["downtime_s"]:.3f})\approx {m["units"]:.2f}')
        st.latex(rf'G=\frac{{{row["total_units"]:.2f}}}{{{row["duration_s"]:.0f}}}\approx {row["goodput"]:.2f}')
        st.latex(rf'C=\frac{{{row["gpu_seconds"]:.0f}}}{{3600}}\times {SPOT_GPU_PRICE_PER_HR}+\frac{{{row["duration_s"]:.0f}}}{{3600}}\times {PARCAE_PS_CPU_PRICE_PER_HR}\approx {row["cost_usd"]:.4f}\ \mathrm{{USD}}')
        st.caption(f"Đơn vị G: {result['unit']}. Chi phí gồm GPU Spot và máy chủ lưu trạng thái của Parcae. Khi trình bày, các số được làm tròn; bộ mô phỏng dùng số chưa làm tròn.")
        fig_gpu = go.Figure()
        fig_gpu.add_trace(
            go.Scatter(
                x=timeline["minute"],
                y=timeline["gpus"],
                mode="lines+markers",
                name="GPU khả dụng",
                line=dict(width=2.5, color="#38bdf8"),
                fill="tozeroy",
            )
        )
        max_gpus_y = max(int(timeline["gpus"].max()), int(result["parameters"]["capacity"]), 1) + 2
        fig_gpu.update_layout(
            height=280,
            margin=dict(l=20, r=20, t=24, b=20),
            xaxis=dict(title="Phút (chỉ số)", fixedrange=True),
            yaxis=dict(title="Số GPU khả dụng", range=[0, max_gpus_y], rangemode="tozero", fixedrange=True),
        )
        st.plotly_chart(fig_gpu, use_container_width=True, config={"scrollZoom": False})
        st.dataframe(timeline, hide_index=True)
        st.dataframe(pd.DataFrame(result["results"])[["policy", "goodput", "cost_usd", "migrations", "rollbacks"]], hide_index=True)
        st.caption(f"Thông lượng hữu ích (goodput): {result['unit']}. Các GPU bị mất là chỉ số vị trí trong phút trước, không phải mã GPU vật lý.")
        st.download_button("Tải lịch và kết quả JSON", json.dumps(result, indent=2, allow_nan=False),
                           file_name="parcae_probability.json", mime="application/json")
