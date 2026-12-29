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
DASH_DIR = Path(__file__).resolve().parent
if str(DASH_DIR) not in sys.path:
    sys.path.insert(0, str(DASH_DIR))

from simulator.models import ALL_MODEL_KEYS, build_model_spec
from simulator.optimizer import compute_exact_liveput
from simulator.probability_experiment import compare_policies, single_preemption_trace
from ui_theme import (
    POLICY_COLORS,
    build_pipeline_card_html,
    render_callout,
    render_gpu_rack,
    render_hero,
    render_kpis,
    render_plotly,
    setup_page,
    style_plotly,
)

setup_page("PARCAE Research Platform", "⚡")

MANIFEST_PATH = ROOT / "results" / "audit_manifest.json"


def load_json(path: Path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


render_hero(
    "USENIX NSDI '24 REPRODUCTION · UET.CN3126 · NHÓM 3",
    "⚡ PARCAE Research Platform — Zero Cloud Cost",
    "Nền tảng mô phỏng đa mức (Vĩ mô 32 GPU + Vi mô SimPy 1F1B) và kiểm chứng huấn luyện phân tán 6-CPU PyTorch Gloo trên dấu vết Spot AWS thực tế (p3trace.csv).",
)

manifest = load_json(MANIFEST_PATH)
audit_val = f"{manifest['total_passed']}/{manifest['total_expected']}" if manifest else "Pending"
audit_sub = "100% Đạt kiểm toán" if (manifest and manifest.get("all_passed")) else "Chờ kiểm tra"

render_kpis(
    [
        ("Cụm GPU Spot mô phỏng", "32 GPU", "Trace AWS p3.2xlarge (V100)", "#38bdf8"),
        ("Tiến trình huấn luyện thật", "6 CPU", "PyTorch Gloo · Co giãn lô", "#10b981"),
        ("Chi phí thuê Cloud", "$0", "Chạy cục bộ & Streamlit Cloud", "#a855f7"),
        ("Kiểm toán dữ liệu gốc", audit_val, audit_sub, "#f59e0b"),
    ]
)

st.markdown("### 🎛️ Mô phỏng trực quan cụm 32 GPU: Kéo để tính lại ngay")
render_callout(
    "<b>Kịch bản 5 phút:</b> Phút 1 cụm chạy đủ <b>32 GPU</b>; đầu phút 2 nhà cung cấp đám mây bất ngờ thu hồi số GPU bạn chọn trên thanh trượt. "
    "Cả 4 phương án (<b>Varuna, Bamboo, Parcae phản ứng, Parcae chủ động</b>) cùng chịu chung một sự cố để so sánh công bằng lượng dữ liệu xử lý được."
)


@st.cache_data(show_spinner=False, max_entries=160)
def slider_run(model_key: str, count: int):
    trace = single_preemption_trace(count)
    return trace.victims[1], compare_policies(model_key, trace, seed=42)


col_ctrl1, col_ctrl2 = st.columns([1.05, 1.95], gap="large")
with col_ctrl1:
    model_key = st.selectbox(
        "Chọn mô hình học sâu (DNN)",
        ALL_MODEL_KEYS,
        index=ALL_MODEL_KEYS.index("gpt-1.5b"),
        format_func=lambda k: build_model_spec(k).display_name,
    )
    preempted_count = st.slider("Giả lập số Spot GPU bị thu hồi ở đầu phút 2", 0, 32, 4)
    avail_gpus = 32 - preempted_count
    model = build_model_spec(model_key)
    bamboo_stalled = avail_gpus < model.bamboo_default_pp

    with st.spinner("Đang tính lại mô phỏng 5 phút..."):
        victims, results = slider_run(model_key, preempted_count)
        _, baseline = slider_run(model_key, 0)

    chosen = st.selectbox(
        "Xem bố trí pipeline của phương án",
        [r["policy"] for r in results],
        index=2,
    )
    plan = next(r for r in results if r["policy"] == chosen)
    before, after = plan["configuration"][:2]
    active_after = after[0] * after[1] if (after[0] > 0 and after[1] > 0) else 0
    spare_after = max(0, avail_gpus - active_after)

    st.markdown(
        f"""
        <div class="stat-strip">
            <div class="stat-box"><div class="num" style="color:#38bdf8">{active_after}</div><div class="lbl">Trong pipeline</div></div>
            <div class="stat-box"><div class="num" style="color:#10b981">{spare_after}</div><div class="lbl">Ngoài pipeline</div></div>
            <div class="stat-box"><div class="num" style="color:#f87171">{preempted_count}</div><div class="lbl">Bị thu hồi</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    after_str = f"{after[0]}×{after[1]}" if active_after > 0 else "Tạm dừng (0×0)"
    st.markdown(
        f"**Chuyển đổi cấu hình ({chosen}):** `{before[0]}×{before[1]}` → **`{after_str}`** "
        f"*(số nhánh song song D × độ sâu pipeline P)*"
    )

    if bamboo_stalled:
        st.warning(
            f"Bamboo cần cố định P = {model.bamboo_default_pp} GPU/nhánh → **TẠM DỪNG (0 {model.unit_label})** khi chỉ còn {avail_gpus} GPU."
        )
    else:
        st.info(
            f"Bamboo giữ cứng P = {model.bamboo_default_pp} GPU/nhánh và chịu **+{int(model.bamboo_redundant_overhead * 100)}%** chi phí tính toán dự phòng."
        )

with col_ctrl2:
    render_gpu_rack(victims, after, total_gpus=32)

st.markdown("#### 🔗 Cách chia nhánh Pipeline trước và ngay sau thu hồi")
survivors = [gpu for gpu in range(32) if gpu not in victims]
left, right = st.columns(2, gap="medium")
with left:
    st.markdown(
        build_pipeline_card_html("Phút 1 · Trước thu hồi", before, list(range(32)), victims),
        unsafe_allow_html=True,
    )
    st.caption("Dấu ✕ màu đỏ đánh dấu các vị trí GPU sẽ bị đám mây thu hồi ở đầu phút 2.")
with right:
    st.markdown(
        build_pipeline_card_html("Phút 2 · Ngay sau thu hồi", after, survivors),
        unsafe_allow_html=True,
    )
    st.caption(
        "Số nhánh D × số tầng P là kết quả từ bộ mô phỏng vĩ mô; thứ tự ID GPU cụ thể sau thu hồi được xếp minh họa theo danh sách máy còn sống."
    )

with st.expander("📋 Xem cấu hình D × P chi tiết của cả 4 phương án qua 5 phút"):
    cfg_df = pd.DataFrame(
        {
            r["policy"]: [f"{d} × {p}" if (d and p) else "Tạm dừng" for d, p in r["configuration"]]
            for r in results
        },
        index=pd.Index([f"Phút {m}" for m in range(1, 6)], name="Thời điểm"),
    )
    st.dataframe(cfg_df, use_container_width=True)

st.markdown("#### 📈 So sánh sản lượng & tốc độ xử lý qua từng phút")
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
    rows.append(
        {
            "Phương án": name,
            f"Tổng {unit} xử lý": round(row["total_units"]),
            f"{unit.capitalize()} giảm so với không mất máy": round(ref[name]["total_units"] - row["total_units"]),
            f"Thông lượng TB ({unit}/s)": round(row["goodput"], 1),
            "Chi phí mô phỏng (USD)": round(row["cost_usd"], 4),
            "Số lần tái cấu hình": row["migrations"],
            "Quay lại checkpoint": row["rollbacks"],
        }
    )

best_row = max(results, key=lambda r: r["total_units"])
render_kpis(
    [
        (
            "Dẫn đầu sản lượng 5 phút",
            best_row["policy"],
            f"{round(best_row['total_units']):,} {unit}",
            POLICY_COLORS.get(best_row["policy"], "#38bdf8"),
        ),
        (
            f"Thông lượng {best_row['policy']}",
            f"{best_row['goodput']:,.1f} {unit}/s",
            f"Tái cấu hình: {best_row['migrations']} lần",
            "#10b981",
        ),
        (
            "Parcae-Reactive",
            f"{round(next(r['total_units'] for r in results if r['policy'] == 'Parcae-Reactive')):,} {unit}",
            "Không cần rollback S3",
            "#38bdf8",
        ),
        (
            "Varuna (Checkpoint S3)",
            f"{round(next(r['total_units'] for r in results if r['policy'] == 'Varuna')):,} {unit}",
            f"Rollback: {next(r['rollbacks'] for r in results if r['policy'] == 'Varuna')} lần",
            "#ef4444",
        ),
    ]
)

st.dataframe(
    pd.DataFrame(rows),
    use_container_width=True,
    hide_index=True,
    column_config={
        f"Tổng {unit} xử lý": st.column_config.NumberColumn(format="%d"),
        f"{unit.capitalize()} giảm so với không mất máy": st.column_config.NumberColumn(format="%d"),
        f"Thông lượng TB ({unit}/s)": st.column_config.NumberColumn(format="%.1f"),
        "Chi phí mô phỏng (USD)": st.column_config.NumberColumn(format="$%.4f"),
    },
)

minutes_x = list(range(1, 6))
fig_min = go.Figure()
for pol_name, vals in series.items():
    fig_min.add_trace(
        go.Scatter(
            x=minutes_x,
            y=vals,
            mode="lines+markers",
            name=pol_name,
            line=dict(width=2.8, color=POLICY_COLORS.get(pol_name, "#38bdf8")),
            marker=dict(size=8),
            hovertemplate=f"Phút %{{x}}<br><b>{pol_name}</b>: %{{y:,.0f}} {unit}<extra></extra>",
        )
    )
max_y = max((max(v) for v in series.values()), default=0.0)
y_upper = max_y * 1.14 if max_y > 0 else 1.0
fig_min.update_xaxes(tickmode="array", tickvals=minutes_x)
fig_min.update_layout(hovermode="x unified")
style_plotly(
    fig_min,
    height=360,
    x_title="Phút mô phỏng",
    y_title=f"Số {unit} xử lý trong phút",
    lock_positive_y=True,
    y_upper=y_upper,
    y_tickformat=",d",
)
render_plotly(fig_min)
st.caption(
    "Trục tung cố định từ 0 trở lên (số dương). Ở cột 'giảm so với không mất máy', giá trị âm (nếu có) nghĩa là phương án đó xử lý được nhiều dữ liệu hơn mốc không thu hồi."
)
st.page_link(
    "pages/1_Macro_Simulation.py",
    label="👉 Mở phòng thử nghiệm thu hồi nhiều đợt theo xác suất & xem công thức chi tiết (Macro Simulation)",
)

st.divider()
st.markdown("### 💡 Ví dụ kinh điển Hình 3: Vì sao Liveput ưu tiên pipeline nông `{D=3, P=2}` thay vì `{D=2, P=3}`?")
render_callout(
    "Trên 6 GPU, cấu hình <b>A {D=2, P=3}</b> đạt tốc độ tĩnh cao hơn khi đủ máy (<b>100</b> so với <b>90 mẫu/s</b>). "
    "Tuy nhiên mỗi nhánh của A dài 3 GPU nên rất dễ đứt dây chuyền khi mất 1–2 máy; cấu hình <b>B {D=3, P=2}</b> chia thành 3 nhánh ngắn nên giữ được thông lượng kỳ vọng (<b>Liveput</b>) cao hơn hẳn khi xảy ra thu hồi."
)


def _fig3_tput(d: int, p: int) -> float:
    return (50.0 * d) if p == 3 else ((30.0 * d) if p == 2 else 0.0)


rows_f3 = [
    {
        "Số GPU bị mất (k)": k,
        "Cấu hình A {D=2, P=3} (mẫu/s)": round(compute_exact_liveput(2, 3, k, _fig3_tput), 1),
        "Cấu hình B {D=3, P=2} (mẫu/s)": round(compute_exact_liveput(3, 2, k, _fig3_tput), 1),
    }
    for k in (0, 1, 2)
]
df_f3 = pd.DataFrame(rows_f3)
c_t, c_p = st.columns([1.05, 1.95], gap="large")
with c_t:
    st.dataframe(df_f3, use_container_width=True, hide_index=True)
with c_p:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Cấu hình A {D=2, P=3} (Tĩnh nhanh hơn)",
            x=df_f3["Số GPU bị mất (k)"],
            y=df_f3["Cấu hình A {D=2, P=3} (mẫu/s)"],
            marker_color="#64748b",
            text=df_f3["Cấu hình A {D=2, P=3} (mẫu/s)"],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Cấu hình B {D=3, P=2} (Liveput bền hơn)",
            x=df_f3["Số GPU bị mất (k)"],
            y=df_f3["Cấu hình B {D=3, P=2} (mẫu/s)"],
            marker_color="#10b981",
            text=df_f3["Cấu hình B {D=3, P=2} (mẫu/s)"],
            textposition="outside",
        )
    )
    fig.update_layout(barmode="group")
    fig.update_xaxes(tickmode="array", tickvals=[0, 1, 2])
    style_plotly(
        fig,
        height=300,
        x_title="Số GPU bị thu hồi ngẫu nhiên (k)",
        y_title="Thông lượng kỳ vọng Liveput (mẫu/s)",
        lock_positive_y=True,
        y_upper=118,
    )
    render_plotly(fig)
