"""Trang 1 — Bìa, Mục lục 10 phần, Bối cảnh, Động lực, Liveput, Giải pháp & Demo tương tác 32 GPU."""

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
    render_cover,
    render_formula_banner,
    render_gpu_rack,
    render_metrics,
    render_model_extraction_box,
    render_note,
    render_numbered_rows,
    render_page_nav,
    render_plotly,
    render_section,
    render_source,
    render_styled_table,
    render_takeaway,
    render_toc,
    setup_page,
    style_plotly,
)

setup_page("Parcae — Mô phỏng và Kiểm chứng")

MANIFEST_PATH = ROOT / "results" / "audit_manifest.json"


def load_json(path: Path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


# --- SLIDE 1: COVER BANNER ---
render_cover(
    "ĐẠI HỌC QUỐC GIA HÀ NỘI · TRƯỜNG ĐẠI HỌC CÔNG NGHỆ",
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

# --- SLIDE 2: TABLE OF CONTENTS (10-part roadmap matching reference deck) ---
render_section("MỤC LỤC", "Nội dung thuyết trình")
render_toc(
    [
        ("01", "Bối cảnh & Câu hỏi nghiên cứu", "Chi phí GPU, bản chất Spot GPU & mục tiêu (Trang 1)"),
        ("06", "Sai số dự báo & Độ ổn định", "Đánh giá ARIMA(1,1,0) trên AWS 12 giờ (Trang 2)"),
        ("02", "Động lực & Chỉ tiêu Liveput", "Varuna, Bamboo và ví dụ 6 GPU Hình 3 (Trang 1)"),
        ("07", "Ba cải tiến của nhóm", "ParcaeGuard · Mạng 2 tầng NVLink · Elastic Accum (Trang 2–4)"),
        ("03", "Giải pháp & Thuật toán", "ARIMA → Monte Carlo → Quy hoạch động (Trang 1)"),
        ("08", "Phản biện & Giới hạn", "Ranh giới mô phỏng so với cụm GPU vật lý (Trang 5)"),
        ("04", "Thiết kế & Demo 32 GPU", "Mô phỏng tương tác tái cấu hình 5 phút (Trang 1)"),
        ("09", "Tổng hợp kết quả cải tiến", "Bảng đối chiếu toàn bộ 3 hướng mở rộng (Trang 5)"),
        ("05", "Thực nghiệm Vĩ mô & Vi mô", "AWS 1h/6h/12h & SimPy 1F1B / Gantt 120s (Trang 2–3)"),
        ("10", "Kết luận, Kiểm toán & Q&A", "14/14 tệp JSON PASS & Câu hỏi dự phòng (Trang 5)"),
    ]
)
render_source("Dựa trên Duan et al., Parcae (USENIX NSDI '24); các mục 07–10 gồm 3 cải tiến mở rộng và kiểm toán độc lập của nhóm.")

# --- SLIDE 3: CONTEXT ---
render_section("01 / BỐI CẢNH", "Bối cảnh và câu hỏi nghiên cứu")
render_numbered_rows(
    [
        ("1", "Huấn luyện mô hình học sâu lớn cần hàng chục đến hàng nghìn GPU liên tục với chi phí <b>On-Demand rất cao</b> ($3.06/giờ mỗi V100 p3.2xlarge)."),
        ("2", "<b>Spot GPU</b> giúp tiết kiệm khoảng <b>~70% chi phí</b> ($0.918/giờ) nhưng nhà cung cấp có thể thu hồi bất ngờ theo biến động thị trường."),
        ("3", "Trong huấn luyện phân tán <b>Data × Pipeline Parallel (D × P)</b>, mất dù chỉ một GPU đang chạy có thể làm đình trệ cả nhánh hoặc toàn bộ cụm."),
        ("4", "<b>Câu hỏi nghiên cứu:</b> Làm sao tái cấu hình song song linh hoạt để <b>tối đa hóa thông lượng hữu ích (Goodput)</b> mà không lãng phí tài nguyên cho tính toán dư thừa?"),
    ]
)
render_source("Bảng giá AWS p3.2xlarge tham chiếu từ mô hình chi phí trong simulator/models.py.")

# --- SLIDE 4: MOTIVATION (3 APPROACHES) ---
render_section("02 / ĐỘNG LỰC", "Ba hướng tiếp cận chịu lỗi trên Spot GPU")
st.markdown(
    """
    <div class="concept-grid">
        <div class="concept-card muted">
            <div>
                <div class="concept-title">Varuna — Checkpoint-Restart</div>
                <div class="concept-body">
                    Định kỳ ghi toàn bộ trọng số và trạng thái optimizer ra kho lưu trữ. Khi mất dù chỉ 1 GPU đang chạy, toàn cụm phải dừng, hủy các bước chưa kịp lưu (<i>rollback</i>) và nạp lại từ đầu.
                </div>
            </div>
            <div class="concept-chip" style="background:#64748b;">Phản ứng · Tốn thời gian rollback</div>
        </div>
        <div class="concept-card muted">
            <div>
                <div class="concept-title">Bamboo — Pipeline dư thừa cố định</div>
                <div class="concept-body">
                    Mỗi GPU giữ bản sao tầng kế tiếp và tính lặp ở mọi bước (tốn thêm <b>18%–20%</b> tính toán). Do giữ cứng độ sâu pipeline <i>P</i>, hệ thống bị đình trệ hoàn toàn khi số máy còn lại thấp hơn <i>P</i>.
                </div>
            </div>
            <div class="concept-chip" style="background:#d97706;">Chủ động · Tốn 18%–20% dư thừa</div>
        </div>
        <div class="concept-card accent">
            <div>
                <div class="concept-title">Parcae — Tái cấu hình theo Liveput</div>
                <div class="concept-body">
                    Không tính dư lúc ổn định. Dự báo biến động số lượng GPU theo từng phút và chủ động chuyển sang cấu hình <i>(D, P)</i> có <b>thông lượng sống sót kỳ vọng (Liveput)</b> cao nhất qua truyền P2P 3 cấp.
                </div>
            </div>
            <div class="concept-chip">Tối ưu Liveput · Di chuyển P2P 3 cấp</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
render_takeaway("Cốt lõi của Parcae: chủ động chọn cấu hình bền vững trước sự cố thay vì chấp nhận rollback hoặc tính dư cố định.")

# --- SLIDE 5: LIVEPUT & FIGURE 3 ---
render_section("02 / ĐỘNG LỰC · LIVEPUT", "Chỉ tiêu Liveput: Vì sao tốc độ tĩnh cao nhất chưa hẳn bền vững nhất?")

render_formula_banner(
    'Liveput(D, P, V)  =  E<sub><span class="math-vec">v</span> ~ V</sub> [ q(D<sub><span class="math-vec">v</span></sub>, P<sub><span class="math-vec">v</span></sub>) ]',
    "Kỳ vọng thông lượng mà các nhánh pipeline còn nguyên vẹn giữ được dưới phân bố thu hồi V",
)

c_eq, c_fig3 = st.columns([1.0, 1.25], gap="large")


def _fig3_tput(d: int, p: int) -> float:
    return (50.0 * d) if p == 3 else ((30.0 * d) if p == 2 else 0.0)


rows_f3 = [
    (
        f"<strong>k = {k}</strong>",
        f"{compute_exact_liveput(2, 3, k, _fig3_tput):.1f} mẫu/s",
        f"{compute_exact_liveput(3, 2, k, _fig3_tput):.1f} mẫu/s",
    )
    for k in (0, 1, 2)
]
with c_eq:
    render_note(
        "<b>Giải thích ký hiệu:</b><br>"
        "• <b>(D, P):</b> <i>D</i> nhánh dữ liệu × <i>P</i> tầng pipeline.<br>"
        '• <b><span class="math-vec">v</span>:</b> Một tình huống cụ thể GPU nào còn sống / bị thu hồi.<br>'
        "• <b>V:</b> Phân bố xác suất của các tình huống thu hồi.<br>"
        '• <b>q(D<sub><span class="math-vec">v</span></sub>, P<sub><span class="math-vec">v</span></sub>):</b> Thông lượng các nhánh còn nguyên vẹn.'
    )
    render_note(
        "<b>Ví dụ 6 GPU (Hình 3 bài báo gốc):</b><br>"
        "• <b>Cấu hình A (D=2, P=3):</b> 50 mẫu/s/nhánh → tối đa <b>100 mẫu/s</b>.<br>"
        "• <b>Cấu hình B (D=3, P=2):</b> 30 mẫu/s/nhánh → tối đa <b>90 mẫu/s</b>."
    )
    render_styled_table(
        ["Số GPU mất (k)", "A (D=2, P=3)", "B (D=3, P=2)"],
        rows_f3,
        align=["left", "right", "right"],
    )

with c_fig3:
    df_f3 = pd.DataFrame(
        [
            {
                "k": k,
                "A": round(compute_exact_liveput(2, 3, k, _fig3_tput), 1),
                "B": round(compute_exact_liveput(3, 2, k, _fig3_tput), 1),
            }
            for k in (0, 1, 2)
        ]
    )
    fig3 = go.Figure()
    fig3.add_trace(
        go.Bar(
            name="Cấu hình A (D=2, P=3)",
            x=[f"k = {k}" for k in df_f3["k"]],
            y=df_f3["A"],
            marker_color="#64748b",
            text=df_f3["A"],
            textposition="outside",
        )
    )
    fig3.add_trace(
        go.Bar(
            name="Cấu hình B (D=3, P=2)",
            x=[f"k = {k}" for k in df_f3["k"]],
            y=df_f3["B"],
            marker_color="#2f7d24",
            text=df_f3["B"],
            textposition="outside",
        )
    )
    fig3.update_layout(barmode="group", title="Đối chiếu Liveput chính xác trên 6 GPU (k = 0, 1, 2)")
    style_plotly(
        fig3,
        height=315,
        x_title="Số GPU bị thu hồi đồng thời (k)",
        y_title="Liveput kỳ vọng (mẫu/giây)",
        lock_positive_y=True,
        y_upper=120,
    )
    render_plotly(fig3)

render_takeaway("Cấu hình B có nhánh ngắn hơn nên dù tốc độ tĩnh thấp hơn (90 vs 100), khi mất k = 1 hoặc 2 GPU lại giữ được Liveput cao hơn hẳn (60 vs 50 và 36 vs 20).", tone="green")
render_source("Tính tổ hợp chính xác bằng compute_exact_liveput() trong simulator/optimizer.py (đối chiếu Hình 3, Duan et al., NSDI '24).")

# --- SLIDE 6: 60-SECOND CONTROL LOOP ---
render_section("03 / GIẢI PHÁP & THUẬT TOÁN", "Vòng lặp ra quyết định mỗi 60 giây trong bộ mô phỏng Vĩ mô")
st.markdown(
    """
    <div class="arch-flow">
        <div class="arch-step">
            <div class="arch-tag">Bước 1 · Predictor</div>
            <div class="arch-name">Dự báo ARIMA(1,1,0)</div>
            <div class="arch-desc">
                Quan sát 12 phút gần nhất, làm phẳng gai nhiễu ngắn hạn và dự báo quỹ đạo số GPU khả dụng trong chân trời <i>I = 12</i> phút tới.
            </div>
        </div>
        <div class="arch-arrow">→</div>
        <div class="arch-step">
            <div class="arch-tag">Bước 2 · Transition Estimator</div>
            <div class="arch-name">Monte Carlo & P2P 3 cấp</div>
            <div class="arch-desc">
                Lấy mẫu tổ hợp vị trí mất máy để phân loại cấp di chuyển (<i>Intra-stage</i>, <i>Inter-stage P2P</i>, <i>Chia lại tầng</i> hoặc <i>ParcaePS</i>), ước lượng <span class="math-hat">p</span> và chi phí <span class="math-hat">c</span>.
            </div>
        </div>
        <div class="arch-arrow">→</div>
        <div class="arch-step">
            <div class="arch-tag">Bước 3 · Liveput Optimizer</div>
            <div class="arch-name">Quy hoạch động chân trời trượt</div>
            <div class="arch-desc">
                Cực đại hóa tổng sản lượng kỳ vọng qua <i>I</i> khoảng 60 giây sau khi trừ chi phí chuyển cấu hình; chỉ thực thi bước đầu rồi quan sát lại.
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
render_formula_banner(
    'G<sub>i</sub>(a, b) = q(b) · max(0, T·<span class="math-hat">p</span><sub>a→b</sub> − <span class="math-tilde">c</span><sub>a→b</sub>) &nbsp;&nbsp;|&nbsp;&nbsp; F<sub>i</sub>(b) = max<sub>a</sub> [ F<sub>i−1</sub>(a) + G<sub>i</sub>(a, b) ]',
    'T = 60s · Nếu chi phí chuyển đổi <span class="math-tilde">c</span> vượt quá T·<span class="math-hat">p</span>, phần thời gian dư sẽ cộng dồn sang khoảng 60s kế tiếp',
)
render_source("Cài đặt trong simulator/optimizer.py (TransitionModel & LiveputOptimizer) và simulator/predictor.py.")

# --- SLIDE 7: LIVE INTERACTIVE 32-GPU DEMO ---
render_section("04 / THIẾT KẾ & MÔ PHỎNG TƯƠNG TÁC", "Cụm 32 GPU: Tái cấu hình và sản lượng 5 phút")
render_note(
    "<b>Chế độ: Chạy trực tiếp (Live Simulation).</b> Phút 1 cụm khởi chạy với đủ <b>32 GPU</b>; đầu phút 2 nhà cung cấp thu hồi đúng số lượng GPU được chọn bên dưới. "
    "Cả bốn phương án chịu chung một tập vị trí GPU bị mất để đối chiếu cách xếp lại pipeline và tổn thất tiến độ.<br>"
    "<span style='color:#475569'><i>Phân biệt 2 chế độ Parcae:</i> <b>Parcae-Reactive</b> chỉ tái cấu hình phản ứng sau khi biết số GPU mất; "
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
    st.markdown(f"**Cấu hình `{chosen}`:** `D={before[0]}, P={before[1]}` → **`{after_str}`**")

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
    st.caption("Cặp (D, P) là đầu ra trực tiếp của bộ mô phỏng vĩ mô; chỉ số ID được đánh thứ tự minh họa theo tập máy còn lại.")

with st.expander("Xem bảng cấu hình (D × P) của cả 4 phương án qua 5 phút"):
    cfg_rows = [
        [f"<strong>Phút {m}</strong>"] + [
            f"{r['configuration'][m - 1][0]} × {r['configuration'][m - 1][1]}"
            if (r["configuration"][m - 1][0] and r["configuration"][m - 1][1])
            else "Tạm dừng"
            for r in results
        ]
        for m in range(1, 6)
    ]
    render_styled_table(
        ["Thời điểm"] + [r["policy"] for r in results],
        cfg_rows,
        align=["left"] + ["center"] * len(results),
    )

st.markdown("**Bảng tổng hợp sản lượng và đồ thị tiến độ theo từng phút**")
unit = "token" if model.unit_label == "tok/s" else "ảnh"
ref = {row["policy"]: row for row in baseline}
t_rows = []
series = {}
for row in results:
    name = row["policy"]
    cumulative = row["cumulative_units"]
    series[name] = [max(0.0, float(cumulative[0]))] + [
        max(0.0, float(b - a)) for a, b in zip(cumulative, cumulative[1:])
    ]
    t_rows.append(
        [
            f"<strong>{name}</strong>",
            f"{round(row['total_units']):,}",
            f"{round(ref[name]['total_units'] - row['total_units']):,}",
            f"{row['goodput']:,.1f}",
            f"${row['cost_usd']:.4f}",
            str(row["migrations"]),
            str(row["rollbacks"]),
        ]
    )

render_styled_table(
    ["Phương án", f"Tổng {unit}", "Hụt vs 0 thu hồi", f"Goodput ({unit}/s)", "Chi phí ($)", "Tái cấu hình", "Rollback"],
    t_rows,
    align=["left", "right", "right", "right", "right", "center", "center"],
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
                width=2.9,
                color=POLICY_COLORS.get(pol_name, "#111827"),
                dash=POLICY_DASHES.get(pol_name, "solid"),
            ),
            marker=dict(size=8),
            hovertemplate=f"Phút %{{x}}<br><b>{pol_name}</b>: %{{y:,.0f}} {unit}<extra></extra>",
        )
    )
max_y = max((max(v) for v in series.values()), default=0.0)
y_upper = max_y * 1.14 if max_y > 0 else 1.0
fig_min.update_xaxes(tickmode="array", tickvals=minutes_x)
fig_min.update_layout(title=f"Sản lượng hoàn thành theo từng phút — {model.display_name} (mất {preempted_count} GPU ở Phút 2)", hovermode="x unified")
style_plotly(
    fig_min,
    height=355,
    x_title="Phút trong kịch bản mô phỏng",
    y_title=f"Sản lượng hoàn thành mỗi phút ({unit})",
    lock_positive_y=True,
    y_upper=y_upper,
    y_tickformat=",d",
)
render_plotly(fig_min)
render_source("Chạy trực tiếp từ simulator/probability_experiment.py (seed = 42, bảng đo V100 của Duan et al., NSDI '24).")

st.divider()
render_page_nav(
    "pages/1_Macro_Simulation.py",
    label="Tiếp theo — Trang 2: Thực nghiệm Vĩ mô (AWS 1h/6h/12h), Sai số ARIMA & Cải tiến 1 ParcaeGuard →",
)
