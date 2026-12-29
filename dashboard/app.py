"""PARCAE Research Platform — Main Dashboard (Overview & Interactive 32-GPU Cluster)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulator.models import ALL_MODEL_KEYS, build_model_spec
from simulator.optimizer import compute_exact_liveput
from simulator.probability_experiment import compare_policies, single_preemption_trace


st.set_page_config(
    page_title="PARCAE Research Platform",
    page_icon="⚡",
    layout="wide",
)

RAW_DIR = ROOT / "results" / "raw"
MANIFEST_PATH = ROOT / "results" / "audit_manifest.json"


def load_json(path: Path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


st.title("⚡ PARCAE Research Platform — Zero Cloud Cost")
st.caption(
    "Mô phỏng đa mức (Macro 32-GPU + Micro SimPy DES) & Huấn luyện phân tán 6 CPU PyTorch Gloo "
    "dựa trên trace Spot AWS thật (p3trace.csv)."
)

# Top KPI cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("Virtual GPUs", "32", "p3.2xlarge Spot Trace")
c2.metric("Real CPU Workers", "6", "PyTorch Gloo")
c3.metric("Cloud Cost", "$0", "Local + Docker + Streamlit")
manifest = load_json(MANIFEST_PATH)
if manifest:
    c4.metric(
        "JSON Audit",
        f"{manifest['total_passed']}/{manifest['total_expected']}",
        "Verified" if manifest["all_passed"] else "Check needed",
    )
else:
    c4.metric("JSON Audit", "Pending", "Run simulator & training")

st.divider()
st.subheader("Thu hồi GPU: kéo để tính lại")
st.caption("Chạy mô phỏng vĩ mô 5 phút. Ban đầu đủ 32 GPU; thu hồi xảy ra đầu phút thứ hai. "
           "Các phương án gặp cùng sự cố và không huấn luyện trọng số thật.")

@st.cache_data(show_spinner=False, max_entries=128)
def slider_run(model_key: str, count: int):
    trace = single_preemption_trace(count)
    return trace.victims[1], compare_policies(model_key, trace, seed=42)

col_ctrl1, col_ctrl2 = st.columns([1, 2])
with col_ctrl1:
    model_key = st.selectbox(
        "Chọn mô hình DNN", ALL_MODEL_KEYS, index=ALL_MODEL_KEYS.index("gpt-1.5b"),
        format_func=lambda k: build_model_spec(k).display_name,
    )
    preempted_count = st.slider("Giả lập số Spot GPU bị thu hồi", 0, 32, 4)
    avail_gpus = 32 - preempted_count
    model = build_model_spec(model_key)
    bamboo_stalled = avail_gpus < model.bamboo_default_pp
    with st.spinner("Đang chạy lại mô phỏng..."):
        victims, results = slider_run(model_key, preempted_count)
        _, baseline = slider_run(model_key, 0)
    chosen = st.selectbox("Xem pipeline của phương án", [r["policy"] for r in results], index=2)
    plan = next(r for r in results if r["policy"] == chosen)
    before, after = plan["configuration"][:2]
    st.write(f"**GPU còn lại:** {avail_gpus} | **GPU bị thu hồi:** {preempted_count}")
    st.write(f"Cấu hình: **{before[0]}×{before[1]} → {after[0]}×{after[1]}** "
             f"(số nhánh × số GPU mỗi nhánh, trước và ngay sau thu hồi).")

    if bamboo_stalled:
        st.warning(f"Bamboo (cần P={model.bamboo_default_pp} cố định): **ĐỨNG TIẾN ĐỘ (0 {model.unit_label})**")
    else:
        st.info(f"Bamboo vẫn chạy với P={model.bamboo_default_pp} cố định (+{int(model.bamboo_redundant_overhead*100)}% redundant compute)")

with col_ctrl2:
    # 4x8 GPU Grid visualization
    cols_grid = st.columns(8)
    for gpu_idx in range(32):
        col_i = gpu_idx % 8
        if gpu_idx in victims:
            bg, fg, tag = "#ef4444", "#ffffff", "BỊ THU HỒI"
        else:
            bg, fg, tag = "#0ea5e9", "#ffffff", "CÒN LẠI"
        cols_grid[col_i].markdown(
            f"<div style='background:{bg};color:{fg};padding:6px 4px;margin:2px 0;"
            f"border-radius:6px;text-align:center;font-size:12px;font-weight:600;'>"
            f"GPU {gpu_idx}<br><span style='font-size:10px'>{tag}</span></div>",
            unsafe_allow_html=True,
        )

st.markdown("#### Cách chia pipeline")
st.caption("D là số nhánh chạy song song; P là số tầng trong mỗi nhánh. Dữ liệu đi từ trái sang phải theo chiều mũi tên.")


def render_pipeline(cfg, ids, lost=()):
    d, p = cfg
    if not d or not p:
        st.warning("Không có pipeline hoạt động ở phút này.")
    else:
        for branch in range(d):
            chain = []
            for stage in range(p):
                gpu = ids[branch * p + stage]
                color = "#fca5a5" if gpu in lost else "#7dd3fc"
                mark = " ✕" if gpu in lost else ""
                chain.append(f"<span title='Tầng {stage+1}' style='color:{color};white-space:nowrap;display:inline-block'>T{stage+1}: GPU {gpu}{mark}</span>")
            st.markdown(f"<div style='line-height:1.7;padding-bottom:.4rem'><b>Nhánh {branch+1}:</b> " + " → ".join(chain) + "</div>", unsafe_allow_html=True)
    spare = ids[d*p:]
    if spare:
        st.caption("Ngoài pipeline: GPU " + ", ".join(map(str, spare)))


survivors = [gpu for gpu in range(32) if gpu not in victims]
left, right = st.columns(2)
with left:
    st.markdown(f"**Phút 1 · Trước thu hồi: {before[0]} × {before[1]}**")
    render_pipeline(before, list(range(32)), victims)
    st.caption("Dấu ✕ đánh dấu GPU sẽ mất ở đầu phút 2.")
with right:
    st.markdown(f"**Phút 2 · Sau thu hồi: {after[0]} × {after[1]}**")
    render_pipeline(after, survivors)
    st.caption("GPU cụ thể sau thu hồi được xếp minh họa theo thứ tự ID còn lại. Mô phỏng vĩ mô trả về cấu hình D × P, không lưu ánh xạ di chuyển của từng GPU. Cấu hình không có nghĩa là đã chạy hết phút.")
with st.expander("Xem D × P của cả bốn phương án theo từng phút"):
    st.dataframe(pd.DataFrame({r["policy"]: [f"{d} × {p}" if d and p else "Tạm dừng" for d, p in r["configuration"]] for r in results},
                              index=pd.Index(range(1, 6), name="Phút")))

st.markdown("#### Kết quả sau khi chạy mô phỏng")
unit = "token" if model.unit_label == "tok/s" else "ảnh"
ref = {row["policy"]: row for row in baseline}
rows = []
series = {}
for row in results:
    name = row["policy"]
    cumulative = row["cumulative_units"]
    series[name] = [max(0.0, float(cumulative[0]))] + [
        max(0.0, float(b - a)) for a, b in zip(cumulative, cumulative[1:])
    ]
    rows.append({"Phương án": name, f"Tổng {unit} xử lý": round(row["total_units"]),
                 f"{unit.capitalize()} giảm so với không thu hồi": round(ref[name]["total_units"] - row["total_units"]),
                 f"Thông lượng ({unit}/s)": round(row["goodput"], 1),
                 "Chi phí mô phỏng (USD)": round(row["cost_usd"], 4),
                 "Tái cấu hình": row["migrations"], "Quay lại checkpoint": row["rollbacks"]})
st.dataframe(pd.DataFrame(rows), hide_index=True)

minutes_x = list(range(1, 6))
palette = {
    "Parcae-Reactive": "#38bdf8",
    "Parcae-Proactive": "#10b981",
    "Varuna": "#ef4444",
    "Bamboo": "#f59e0b",
}
fig_min = go.Figure()
for pol_name, vals in series.items():
    fig_min.add_trace(
        go.Scatter(
            x=minutes_x,
            y=vals,
            mode="lines+markers",
            name=pol_name,
            line=dict(width=2.5, color=palette.get(pol_name)),
            marker=dict(size=7),
            hovertemplate=f"Phút %{{x}}<br>{pol_name}: %{{y:,.0f}} {unit}<extra></extra>",
        )
    )
max_y = max((max(v) for v in series.values()), default=0.0)
y_upper = max_y * 1.12 if max_y > 0 else 1.0
fig_min.update_layout(
    height=340,
    margin=dict(l=20, r=20, t=30, b=20),
    xaxis=dict(title="Phút", tickmode="array", tickvals=minutes_x, fixedrange=True),
    yaxis=dict(
        title=f"{unit} xử lý trong phút",
        range=[0, y_upper],
        rangemode="tozero",
        tickformat=",d",
        fixedrange=True,
    ),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    hovermode="x unified",
)
st.plotly_chart(fig_min, use_container_width=True, config={"scrollZoom": False})
st.caption("Giá trị âm ở cột 'giảm' nghĩa là mô hình tính được nhiều dữ liệu hơn so với cùng phương án khi không thu hồi.")
st.page_link("pages/1_Macro_Simulation.py", label="Thử nhiều lần thu hồi theo xác suất → Macro Simulation")

st.divider()
st.subheader("Ví dụ kinh điển Hình 3: Vì sao Liveput chọn pipeline nông hơn ({3, 2} vs {2, 3})?")

def _fig3_tput(d: int, p: int) -> float:
    return (50.0 * d) if p == 3 else ((30.0 * d) if p == 2 else 0.0)

k_vals = [0, 1, 2]
rows_f3 = []
for k in k_vals:
    rows_f3.append(
        {
            "GPU bị mất (k)": k,
            "Config A {D=2, P=3}": compute_exact_liveput(2, 3, k, _fig3_tput),
            "Config B {D=3, P=2}": compute_exact_liveput(3, 2, k, _fig3_tput),
        }
    )
df_f3 = pd.DataFrame(rows_f3)
c_t, c_p = st.columns([1, 2])
with c_t:
    st.dataframe(df_f3, use_container_width=True, hide_index=True)
with c_p:
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Config A {D=2, P=3} (Tĩnh nhanh hơn)", x=df_f3["GPU bị mất (k)"], y=df_f3["Config A {D=2, P=3}"]))
    fig.add_trace(go.Bar(name="Config B {D=3, P=2} (Liveput bền hơn)", x=df_f3["GPU bị mất (k)"], y=df_f3["Config B {D=3, P=2}"]))
    fig.update_layout(barmode="group", height=280, margin=dict(l=20, r=20, t=20, b=20), yaxis_title="Expected Throughput (samples/s)")
    st.plotly_chart(fig, use_container_width=True)
