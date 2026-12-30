"""Phần 1 — Bài toán huấn luyện trên Spot GPU, chỉ tiêu Liveput & Mô phỏng tương tác 32 GPU."""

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
    POLICY_DASHES,
    build_pipeline_card_html,
    render_gpu_rack,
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

setup_page("Parcae — Mô phỏng và Kiểm chứng (UET.CN3126)")

MANIFEST_PATH = ROOT / "results" / "audit_manifest.json"


def load_json(path: Path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


render_header(
    "ĐẠI HỌC QUỐC GIA HÀ NỘI · TRƯỜNG ĐẠI HỌC CÔNG NGHỆ · HỌC PHẦN UET.CN3126",
    "Mô phỏng và Kiểm chứng Hệ thống Lập lịch Huấn luyện Học sâu Parcae trên Spot GPU",
    "Phân tích cơ chế tối ưu hóa Liveput (USENIX NSDI '24), mô phỏng hai mức (Vĩ mô 32 GPU & Vi mô SimPy 1F1B) và thực nghiệm kiểm chứng PyTorch phân tán.",
)

manifest = load_json(MANIFEST_PATH)
audit_val = f"{manifest['total_passed']}/{manifest['total_expected']} tệp JSON" if manifest else "Chờ kiểm tra"
audit_note = "18 kiểm thử (17 cốt lõi + 1 PyTorch Gloo)" if (manifest and manifest.get("all_passed")) else "Cần chạy audit"

render_metrics(
    [
        ("Đơn giá tham chiếu V100", "$0.918 vs $3.06/h", "Spot tiết kiệm ~70% so với On-Demand"),
        ("Mức Vĩ mô (Macro)", "32 GPU · bước 60s", "5 mô hình DNN · Dấu vết AWS 12 giờ"),
        ("Mức Vi mô (SimPy DES)", "1F1B + AllReduce", "Phân rã bubble, P2P & ngắt giữa bước"),
        ("Thực nghiệm & Kiểm toán", audit_val, f"6 tiến trình PyTorch Gloo · {audit_note}"),
    ]
)

# --- SLIDE 1.1: PROBLEM & RELATED APPROACHES ---
render_section("1.1", "Đặt vấn đề và ba hướng tiếp cận chịu lỗi trên Spot GPU")
st.markdown(
    """
    <div class="concept-grid">
        <div class="concept-card muted">
            <div class="concept-title">Varuna — Lưu & Nạp Checkpoint (Phản ứng)</div>
            <div class="concept-body">
                Định kỳ ghi toàn bộ trọng số và trạng thái tối ưu hóa ra kho lưu trữ. Khi mất dù chỉ một GPU đang chạy, toàn cụm phải dừng, hủy toàn bộ các bước chưa kịp lưu (<i>rollback</i>) và nạp lại từ đầu.
            </div>
        </div>
        <div class="concept-card muted">
            <div class="concept-title">Bamboo — Tính toán dư thừa trên Pipeline cố định</div>
            <div class="concept-body">
                Mỗi GPU giữ kèm bản sao tầng kế tiếp và tính lặp trong mọi bước huấn luyện (tốn thêm <b>18%–20%</b> khối lượng tính toán). Do giữ cứng độ sâu pipeline <i>P</i>, hệ thống bị đình trệ hoàn toàn khi số máy còn lại thấp hơn <i>P</i>.
            </div>
        </div>
        <div class="concept-card accent">
            <div class="concept-title">Parcae — Chuyển cấu hình chủ động theo Liveput</div>
            <div class="concept-body">
                Không tính dư ở trạng thái bình thường. Dự báo biến động số lượng GPU theo từng phút và chủ động chuyển sang cấu hình <i>(D, P)</i> có <b>thông lượng kỳ vọng sau sự cố (Liveput)</b> cao nhất qua truyền trạng thái P2P 3 cấp.
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- SLIDE 1.2: LIVEPUT & FIGURE 3 ---
render_section("1.2", "Chỉ tiêu Liveput: Vì sao tốc độ tĩnh cao nhất chưa hẳn bền vững nhất?")

st.latex(r"\mathrm{Liveput}(D, P, V) = \mathbb{E}_{\vec{v} \sim V}\!\big[\,q(D_{\vec{v}}, P_{\vec{v}})\,\big]")
st.caption(
    "Trong đó: (D, P) là cấu hình D nhánh dữ liệu × P tầng pipeline; v⃗ là một tình huống cụ thể GPU nào còn sống/bị thu hồi; "
    "V là phân bố xác suất của các tình huống thu hồi có thể xảy ra; q(D_v⃗, P_v⃗) là thông lượng mà các nhánh còn nguyên vẹn tiếp tục duy trì được."
)

c_eq, c_fig3 = st.columns([1.0, 1.25], gap="large")
with c_eq:
    render_note(
        "<b>Ví dụ 6 GPU (Hình 3 bài báo gốc):</b><br>"
        "• <b>Cấu hình A (D = 2, P = 3):</b> 2 nhánh dài 3 GPU, mỗi nhánh 50 mẫu/s → đủ máy đạt <b>100 mẫu/s</b>.<br>"
        "• <b>Cấu hình B (D = 3, P = 2):</b> 3 nhánh ngắn 2 GPU, mỗi nhánh 30 mẫu/s → đủ máy đạt <b>90 mẫu/s</b>.<br>"
        "Khi mất ngẫu nhiên <i>k = 1</i> hoặc <i>2</i> GPU mà chưa kịp chia lại tầng, một nhánh chỉ còn hoạt động nếu không mất GPU nào trong nhánh. Cấu hình B có nhánh ngắn hơn nên giữ được thông lượng kỳ vọng Liveput cao hơn."
    )


def _fig3_tput(d: int, p: int) -> float:
    return (50.0 * d) if p == 3 else ((30.0 * d) if p == 2 else 0.0)


rows_f3 = [
    {
        "k": k,
        "A (D=2, P=3)": round(compute_exact_liveput(2, 3, k, _fig3_tput), 1),
        "B (D=3, P=2)": round(compute_exact_liveput(3, 2, k, _fig3_tput), 1),
    }
    for k in (0, 1, 2)
]
df_f3 = pd.DataFrame(rows_f3)
with c_eq:
    st.dataframe(df_f3, width="stretch", hide_index=True)

with c_fig3:
    fig3 = go.Figure()
    fig3.add_trace(
        go.Bar(
            name="Cấu hình A (D=2, P=3)",
            x=[f"k = {k}" for k in df_f3["k"]],
            y=df_f3["A (D=2, P=3)"],
            marker_color="#94a3b8",
            text=df_f3["A (D=2, P=3)"],
            textposition="outside",
        )
    )
    fig3.add_trace(
        go.Bar(
            name="Cấu hình B (D=3, P=2)",
            x=[f"k = {k}" for k in df_f3["k"]],
            y=df_f3["B (D=3, P=2)"],
            marker_color="#0d9488",
            text=df_f3["B (D=3, P=2)"],
            textposition="outside",
        )
    )
    fig3.update_layout(barmode="group")
    style_plotly(
        fig3,
        height=290,
        x_title="Số GPU bị thu hồi đồng thời (k)",
        y_title="Liveput kỳ vọng (mẫu/giây)",
        lock_positive_y=True,
        y_upper=118,
    )
    render_plotly(fig3)

# --- SLIDE 1.3: 60-SECOND CONTROL LOOP ---
render_section("1.3", "Vòng lặp ra quyết định mỗi 60 giây trong bộ mô phỏng Vĩ mô")
st.markdown(
    """
    <div class="arch-flow">
        <div class="arch-step">
            <div class="arch-tag">Bước 1 · Predictor</div>
            <div class="arch-name">Dự báo chuỗi thời gian ARIMA(1,1,0)</div>
            <div class="arch-desc">
                Quan sát 12 phút gần nhất, làm phẳng gai nhiễu ngắn hạn và dự báo quỹ đạo số lượng GPU khả dụng trong chân trời <i>I = 12</i> phút kế tiếp.
            </div>
        </div>
        <div class="arch-arrow">→</div>
        <div class="arch-step">
            <div class="arch-tag">Bước 2 · Transition Estimator</div>
            <div class="arch-name">Lấy mẫu Monte Carlo & Di chuyển 3 cấp</div>
            <div class="arch-desc">
                Lấy mẫu ngẫu nhiên các tổ hợp vị trí mất máy để phân loại cấp di chuyển (<i>Intra-stage</i>, <i>Inter-stage P2P</i>, <i>Chia lại tầng</i> hoặc <i>ParcaePS</i>), ước lượng xác suất sống sót <i>p̂</i> và thời gian chuyển <i>ĉ</i>.
            </div>
        </div>
        <div class="arch-arrow">→</div>
        <div class="arch-step">
            <div class="arch-tag">Bước 3 · Liveput Optimizer</div>
            <div class="arch-name">Quy hoạch động chân trời trượt</div>
            <div class="arch-desc">
                Cực đại hóa tổng sản lượng kỳ vọng qua <i>I</i> khoảng 60 giây sau khi trừ thời gian gián đoạn chuyển cấu hình; chỉ thực thi bước đầu tiên rồi quan sát lại ở phút kế tiếp.
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.latex(
    r"G_i(a, b) = q(b)\,\max\!\big(0,\,T\,\hat{p}_{a \to b} - \tilde{c}_{a \to b}\big), \qquad "
    r"F_i(b) = \max_{a}\!\big[F_{i-1}(a) + G_i(a, b)\big]"
)
st.caption(
    "Trong bộ mô phỏng (simulator/optimizer.py), T = 60s; nếu tổng chi phí chuyển đổi c̃ vượt quá T·p̂, phần dư sẽ cộng dồn sang khoảng 60s kế tiếp."
)

# --- SLIDE 1.4: LIVE INTERACTIVE 32-GPU DEMO ---
render_section("1.4", "Mô phỏng tương tác trên cụm 32 GPU: Tái cấu hình và sản lượng 5 phút")
render_note(
    "<b>Chế độ: Chạy trực tiếp (Live Simulation).</b> Phút 1 cụm khởi chạy với đủ <b>32 GPU</b>; đầu phút 2 nhà cung cấp thu hồi đúng số lượng GPU được chọn bên dưới. "
    "Cả bốn phương án chịu chung một tập vị trí GPU bị mất để đối chiếu trực tiếp cách xếp lại pipeline và tổn thất tiến độ (dựa trên bảng đo V100 của tác giả, không huấn luyện trọng số thật).<br>"
    "<span style='opacity:0.86'><i>Phân biệt 2 chế độ Parcae:</i> <b>Parcae-Reactive</b> chỉ tái cấu hình phản ứng sau khi đã biết số GPU mất; "
    "<b>Parcae-Proactive</b> dùng dự báo ARIMA để chuyển cấu hình chủ động trước biến động.</span>"
)


@st.cache_data(show_spinner=False, max_entries=160)
def slider_run(model_key: str, count: int):
    trace = single_preemption_trace(count)
    return trace.victims[1], compare_policies(model_key, trace, seed=42)


col_ctrl1, col_ctrl2 = st.columns([1.05, 1.95], gap="large")
with col_ctrl1:
    model_key = st.selectbox(
        "Mô hình đánh giá",
        ALL_MODEL_KEYS,
        index=ALL_MODEL_KEYS.index("gpt-1.5b"),
        format_func=lambda k: build_model_spec(k).display_name,
    )
    preempted_count = st.slider("Số lượng Spot GPU bị thu hồi tại đầu Phút 2", 0, 32, 4)
    avail_gpus = 32 - preempted_count
    model = build_model_spec(model_key)
    bamboo_stalled = avail_gpus < model.bamboo_default_pp

    with st.spinner("Đang tính lại mô phỏng..."):
        victims, results = slider_run(model_key, preempted_count)
        _, baseline = slider_run(model_key, 0)

    chosen = st.selectbox(
        "Phương án hiển thị trên sơ đồ nút & pipeline",
        [r["policy"] for r in results],
        index=2,
    )
    plan = next(r for r in results if r["policy"] == chosen)
    before, after = plan["configuration"][:2]
    active_after = after[0] * after[1] if (after[0] > 0 and after[1] > 0) else 0
    spare_after = max(0, avail_gpus - active_after)

    st.markdown(
        f"""
        <div class="count-grid">
            <div class="count-cell"><div class="v">{active_after}</div><div class="k">Trong pipeline</div></div>
            <div class="count-cell"><div class="v">{spare_after}</div><div class="k">Ngoài pipeline</div></div>
            <div class="count-cell"><div class="v">{preempted_count}</div><div class="k">Bị thu hồi</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    after_str = f"D={after[0]}, P={after[1]}" if active_after > 0 else "Tạm dừng (0×0)"
    st.markdown(
        f"**Cấu hình `{chosen}`:** `D={before[0]}, P={before[1]}` → **`{after_str}`**"
    )

    if bamboo_stalled:
        render_note(
            f"<b>Trạng thái Bamboo:</b> Yêu cầu cố định P = {model.bamboo_default_pp} GPU/nhánh nên <b>tạm dừng hoàn toàn (0 {model.unit_label})</b> khi cụm chỉ còn {avail_gpus} GPU.",
            caution=True,
        )
    else:
        render_note(
            f"<b>Trạng thái Bamboo:</b> Duy trì P = {model.bamboo_default_pp} cố định và chịu <b>+{int(model.bamboo_redundant_overhead * 100)}%</b> chi phí tính toán dự phòng ở mọi bước."
        )

with col_ctrl2:
    render_gpu_rack(victims, after, total_gpus=32)

render_model_extraction_box(model, show_catalog_expander=True)

st.markdown("**Sơ đồ phân nhánh Pipeline trước và ngay sau thời điểm thu hồi**")
survivors = [gpu for gpu in range(32) if gpu not in victims]
left, right = st.columns(2, gap="medium")
with left:
    st.markdown(
        build_pipeline_card_html("Phút 1 — Trước sự cố", before, list(range(32)), victims),
        unsafe_allow_html=True,
    )
    st.caption("Các ô gạch ngang màu đỏ là những vị trí GPU bị thu hồi khi bước sang Phút 2.")
with right:
    st.markdown(
        build_pipeline_card_html("Phút 2 — Sau tái cấu hình", after, survivors),
        unsafe_allow_html=True,
    )
    st.caption(
        "Cặp (D, P) là đầu ra trực tiếp của bộ mô phỏng vĩ mô; chỉ số ID gắn vào từng tầng sau thu hồi được đánh thứ tự minh họa theo tập máy còn lại."
    )

with st.expander("Xem bảng cấu hình (D × P) của cả 4 phương án qua 5 phút"):
    cfg_df = pd.DataFrame(
        {
            r["policy"]: [f"{d} × {p}" if (d and p) else "Tạm dừng" for d, p in r["configuration"]]
            for r in results
        },
        index=pd.Index([f"Phút {m}" for m in range(1, 6)], name="Thời điểm"),
    )
    st.dataframe(cfg_df, width="stretch")

st.markdown("**Bảng tổng hợp sản lượng và đồ thị tiến độ theo từng phút**")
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
            f"Tổng {unit}": round(row["total_units"]),
            f"Hụt vs 0 thu hồi": round(ref[name]["total_units"] - row["total_units"]),
            f"Goodput ({unit}/s)": round(row["goodput"], 1),
            "Chi phí ($)": round(row["cost_usd"], 4),
            "Tái cấu hình": row["migrations"],
            "Rollback": row["rollbacks"],
        }
    )

st.dataframe(
    pd.DataFrame(rows),
    width="stretch",
    hide_index=True,
    column_config={
        f"Tổng {unit}": st.column_config.NumberColumn(format="%d"),
        "Hụt vs 0 thu hồi": st.column_config.NumberColumn(format="%d"),
        f"Goodput ({unit}/s)": st.column_config.NumberColumn(format="%.1f"),
        "Chi phí ($)": st.column_config.NumberColumn(format="$%.4f"),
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
            line=dict(
                width=2.8,
                color=POLICY_COLORS.get(pol_name, "#111827"),
                dash=POLICY_DASHES.get(pol_name, "solid"),
            ),
            marker=dict(size=7),
            hovertemplate=f"Phút %{{x}}<br><b>{pol_name}</b>: %{{y:,.0f}} {unit}<extra></extra>",
        )
    )
max_y = max((max(v) for v in series.values()), default=0.0)
y_upper = max_y * 1.14 if max_y > 0 else 1.0
fig_min.update_xaxes(tickmode="array", tickvals=minutes_x)
fig_min.update_layout(hovermode="x unified")
style_plotly(
    fig_min,
    height=350,
    x_title="Phút trong kịch bản mô phỏng",
    y_title=f"Sản lượng hoàn thành mỗi phút ({unit})",
    lock_positive_y=True,
    y_upper=y_upper,
    y_tickformat=",d",
)
render_plotly(fig_min)

st.divider()
render_page_nav(
    "pages/1_Macro_Simulation.py",
    label="Tiếp theo — Phần 2: Mô phỏng Vĩ mô trên dấu vết AWS 1h/6h/12h, Thay số công thức & Cải tiến ParcaeGuard →",
)
