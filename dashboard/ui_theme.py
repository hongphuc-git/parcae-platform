"""Academic presentation & live-simulation theme (Beamer / LaTeX editorial style, projector-ready)."""

from __future__ import annotations

import html
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import plotly.graph_objects as go
import streamlit as st


# Sober, high-contrast academic palette matching the LaTeX report (Navy #162E52, Teal #0D6E6E)
POLICY_COLORS: Dict[str, str] = {
    "On-Demand": "#64748b",
    "Varuna": "#b91c1c",
    "Bamboo": "#b45309",
    "Parcae-Reactive": "#1d4ed8",
    "Parcae-Proactive": "#0d6e6e",
    "ParcaeGuard": "#4338ca",
    "Parcae-Ideal": "#0f172a",
    "Parcae-ElasticAccum": "#0d6e6e",
    "Parcae-NoAccum": "#b45309",
    "Checkpoint-Restart": "#b91c1c",
}


THEME_CSS = """
<style>
.block-container {
    padding-top: 1.6rem !important;
    padding-bottom: 2.8rem !important;
    max-width: 1260px !important;
}

/* Academic title block (replaces cover/header slide) */
.pres-header {
    border-bottom: 2px solid #162e52;
    padding-bottom: 0.95rem;
    margin-bottom: 1.35rem;
}
.pres-kicker {
    font-size: 0.78rem;
    font-weight: 700;
    color: #162e52;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}
.pres-header h1 {
    margin: 0 0 0.35rem 0 !important;
    padding: 0 !important;
    font-size: 1.72rem !important;
    font-weight: 700 !important;
    color: #0f172a !important;
    line-height: 1.26 !important;
}
.pres-sub {
    margin: 0 !important;
    color: #334155 !important;
    font-size: 0.96rem !important;
    line-height: 1.52 !important;
}
.pres-authors {
    margin-top: 0.55rem;
    font-size: 0.85rem;
    color: #475569;
}

/* Numbered slide-section divider */
.sec-heading {
    display: flex;
    align-items: baseline;
    gap: 0.55rem;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 0.38rem;
    margin: 1.65rem 0 0.85rem 0;
}
.sec-num {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.84rem;
    font-weight: 700;
    color: #ffffff;
    background: #162e52;
    padding: 0.14rem 0.48rem;
    border-radius: 3px;
}
.sec-text {
    font-size: 1.18rem;
    font-weight: 700;
    color: #162e52;
}

/* Clean metric strip */
.metric-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 0.8rem;
    margin-bottom: 1.2rem;
}
.metric-cell {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    padding: 0.8rem 1rem;
}
.metric-lbl {
    color: #475569;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}
.metric-val {
    color: #0f172a;
    font-size: 1.44rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    margin: 0.2rem 0 0.15rem 0;
    line-height: 1.2;
}
.metric-note {
    font-size: 0.8rem;
    color: #64748b;
}

/* Slide comparison / concept cards */
.concept-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 0.85rem;
    margin: 0.65rem 0 1.15rem 0;
}
.concept-card {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-top: 3px solid #162e52;
    border-radius: 4px;
    padding: 0.9rem 1.05rem;
}
.concept-card.muted {
    border-top-color: #94a3b8;
    background: #f8fafc;
}
.concept-card.accent {
    border-top-color: #0d6e6e;
}
.concept-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 0.35rem;
}
.concept-body {
    font-size: 0.88rem;
    color: #334155;
    line-height: 1.52;
}

/* Architecture pipeline diagram (ARIMA -> Monte Carlo -> DP) */
.arch-flow {
    display: grid;
    grid-template-columns: 1fr auto 1fr auto 1fr;
    align-items: stretch;
    gap: 0.5rem;
    margin: 0.65rem 0 1.1rem 0;
}
@media (max-width: 900px) {
    .arch-flow {
        grid-template-columns: 1fr;
    }
    .arch-arrow {
        display: none;
    }
}
.arch-step {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    padding: 0.8rem 0.95rem;
}
.arch-tag {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.73rem;
    font-weight: 700;
    color: #0d6e6e;
    text-transform: uppercase;
    margin-bottom: 0.2rem;
}
.arch-name {
    font-size: 0.95rem;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 0.28rem;
}
.arch-desc {
    font-size: 0.84rem;
    color: #334155;
    line-height: 1.48;
}
.arch-arrow {
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.15rem;
    font-weight: 700;
    color: #64748b;
    padding: 0 0.15rem;
}

/* Technical note / finding box */
.tech-note {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 3px solid #162e52;
    border-radius: 3px;
    padding: 0.75rem 1rem;
    margin: 0.45rem 0 1rem 0;
    color: #1e293b;
    font-size: 0.92rem;
    line-height: 1.55;
}
.tech-note.caution {
    border-left-color: #b45309;
    background: #fffbeb;
    border-color: #fde68a;
    color: #451a03;
}

/* 32-GPU technical node matrix */
.rack-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.5rem;
    font-size: 0.85rem;
    color: #0f172a;
}
.rack-key {
    display: flex;
    flex-wrap: wrap;
    gap: 0.9rem;
    font-size: 0.8rem;
    color: #334155;
}
.key-item {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
}
.key-swatch {
    width: 12px;
    height: 12px;
    border-radius: 2px;
    display: inline-block;
    border: 1px solid transparent;
}
.gpu-matrix {
    display: grid;
    grid-template-columns: repeat(8, minmax(0, 1fr));
    gap: 6px;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    padding: 10px;
}
@media (max-width: 768px) {
    .gpu-matrix {
        grid-template-columns: repeat(4, minmax(0, 1fr));
    }
}
.node-cell {
    border-radius: 3px;
    padding: 7px 4px;
    text-align: center;
    min-height: 54px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    font-variant-numeric: tabular-nums;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
.node-cell.active {
    background: #eff6ff;
    border: 1px solid #93c5fd;
    color: #1e3a8a;
}
.node-cell.spare {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    color: #475569;
}
.node-cell.lost {
    background: #fef2f2;
    border: 1px solid #fca5a5;
    color: #991b1b;
}
.node-id {
    font-size: 0.78rem;
    font-weight: 700;
    line-height: 1.15;
}
.node-state {
    font-family: sans-serif;
    font-size: 0.66rem;
    font-weight: 600;
    margin-top: 2px;
    line-height: 1.1;
}

/* Pipeline topology specification panel */
.topo-panel {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    padding: 0.9rem 1rem;
    height: 100%;
}
.topo-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 0.45rem;
    margin-bottom: 0.6rem;
}
.topo-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #0f172a;
}
.topo-spec {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.78rem;
    font-weight: 700;
    color: #162e52;
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
    padding: 0.12rem 0.48rem;
    border-radius: 3px;
}
.topo-branch {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 4px;
    padding: 0.38rem 0.48rem;
    margin-bottom: 0.38rem;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 3px;
}
.topo-bname {
    font-size: 0.76rem;
    font-weight: 700;
    color: #162e52;
    min-width: 60px;
}
.topo-stage {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.73rem;
    padding: 0.13rem 0.4rem;
    border-radius: 2px;
    background: #ffffff;
    border: 1px solid #cbd5e1;
    color: #0f172a;
    white-space: nowrap;
}
.topo-stage.lost {
    background: #fef2f2;
    border-color: #f87171;
    color: #991b1b;
    text-decoration: line-through;
}
.topo-sep {
    color: #64748b;
    font-size: 0.74rem;
}
.topo-unassigned {
    margin-top: 0.45rem;
    padding: 0.38rem 0.52rem;
    background: #f8fafc;
    border-top: 1px solid #e2e8f0;
    color: #475569;
    font-size: 0.78rem;
}

/* Compact inline counters */
.count-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.45rem;
    margin: 0.5rem 0 0.8rem 0;
}
.count-cell {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 3px;
    padding: 0.45rem 0.55rem;
}
.count-cell .v {
    font-size: 1.12rem;
    font-weight: 700;
    color: #0f172a;
    font-variant-numeric: tabular-nums;
}
.count-cell .k {
    font-size: 0.72rem;
    color: #475569;
}

/* Sidebar academic outline */
.sidebar-meta {
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 0.8rem;
    margin-bottom: 0.8rem;
}
.sidebar-uni {
    font-size: 0.7rem;
    font-weight: 700;
    color: #162e52;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}
.sidebar-title {
    font-size: 0.96rem;
    font-weight: 700;
    color: #0f172a;
    margin-top: 0.2rem;
    line-height: 1.35;
}
.sidebar-sub {
    font-size: 0.78rem;
    color: #475569;
    margin-top: 0.3rem;
    line-height: 1.45;
}

button[data-baseweb="tab"] {
    font-weight: 600 !important;
    font-size: 0.9rem !important;
}
</style>
"""


def setup_page(title: str) -> None:
    st.set_page_config(page_title=title, layout="wide")
    st.markdown(THEME_CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-meta">
                <div class="sidebar-uni">ĐHQGHN · Trường ĐH Công nghệ</div>
                <div class="sidebar-title">Báo cáo & Mô phỏng Parcae</div>
                <div class="sidebar-sub">
                    Học phần: UET.CN3126<br>
                    Thực hiện: Nguyễn Hồng Phúc · Lê Ngô Đức Mạnh
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "** Bố cục trình bày (5 phần):**\n"
            "1. **app**: Bài toán, Liveput & Mô phỏng 32 GPU\n"
            "2. **Macro Simulation**: Kết quả Vĩ mô & ParcaeGuard\n"
            "3. **Micro SimPy DES**: Giải phẫu 1F1B & Mạng 2 tầng\n"
            "4. **Distributed 6CPU Gloo**: Thực nghiệm PyTorch Gloo\n"
            "5. **Verification and Audit**: Kiểm toán & Kết luận"
        )


def render_header(kicker: str, title: str, subtitle: str, authors: Optional[str] = None) -> None:
    author_html = f'<div class="pres-authors">{html.escape(authors)}</div>' if authors else ""
    st.markdown(
        f"""
        <div class="pres-header">
            <div class="pres-kicker">{html.escape(kicker)}</div>
            <h1>{html.escape(title)}</h1>
            <p class="pres-sub">{html.escape(subtitle)}</p>
            {author_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section(number: str, title: str) -> None:
    st.markdown(
        f'<div class="sec-heading"><span class="sec-num">{html.escape(number)}</span>'
        f'<span class="sec-text">{html.escape(title)}</span></div>',
        unsafe_allow_html=True,
    )


def render_metrics(items: Sequence[Tuple[str, str, str]]) -> None:
    cells = [
        f'<div class="metric-cell">'
        f'<div class="metric-lbl">{html.escape(lbl)}</div>'
        f'<div class="metric-val">{html.escape(val)}</div>'
        f'<div class="metric-note">{html.escape(note)}</div>'
        f"</div>"
        for lbl, val, note in items
    ]
    st.markdown(f'<div class="metric-strip">{"".join(cells)}</div>', unsafe_allow_html=True)


def render_note(text_html: str, caution: bool = False) -> None:
    cls = "tech-note caution" if caution else "tech-note"
    st.markdown(f'<div class="{cls}">{text_html}</div>', unsafe_allow_html=True)


def render_gpu_rack(victims: Iterable[int], after_cfg: Tuple[int, int], total_gpus: int = 32) -> None:
    victim_set = set(victims)
    survivors = [g for g in range(total_gpus) if g not in victim_set]
    active_need = after_cfg[0] * after_cfg[1] if (after_cfg[0] > 0 and after_cfg[1] > 0) else 0
    active_set = set(survivors[:active_need])

    cells: List[str] = []
    for gpu_idx in range(total_gpus):
        if gpu_idx in victim_set:
            cls, state = "lost", "Thu hồi"
        elif gpu_idx in active_set:
            cls, state = "active", "Đang dùng"
        else:
            cls, state = "spare", "Dự phòng"
        cells.append(
            f'<div class="node-cell {cls}">'
            f'<div class="node-id">GPU {gpu_idx:02d}</div>'
            f'<div class="node-state">{state}</div>'
            f"</div>"
        )

    st.markdown(
        f"""
        <div class="rack-bar">
            <div style="font-weight:700;">Phân bổ 32 nút GPU tại thời điểm thu hồi (Phút 2)</div>
            <div class="rack-key">
                <span class="key-item"><span class="key-swatch" style="background:#eff6ff;border-color:#93c5fd"></span>Trong pipeline ({len(active_set)})</span>
                <span class="key-item"><span class="key-swatch" style="background:#ffffff;border-color:#cbd5e1"></span>Ngoài pipeline ({len(survivors) - len(active_set)})</span>
                <span class="key-item"><span class="key-swatch" style="background:#fef2f2;border-color:#fca5a5"></span>Bị thu hồi ({len(victim_set)})</span>
            </div>
        </div>
        <div class="gpu-matrix">{"".join(cells)}</div>
        """,
        unsafe_allow_html=True,
    )


def build_pipeline_card_html(
    title: str,
    cfg: Tuple[int, int],
    ids: Sequence[int],
    lost: Iterable[int] = (),
) -> str:
    d, p = cfg
    lost_set = set(lost)
    spec_label = f"D = {d}, P = {p}" if (d and p) else "Tạm dừng (0 × 0)"
    body: List[str] = []

    if not d or not p:
        body.append(
            '<div style="padding:0.65rem;border-radius:3px;background:#fef2f2;'
            'border:1px solid #fecaca;color:#991b1b;font-size:0.84rem;">'
            "Số GPU khả dụng thấp hơn độ sâu pipeline tối thiểu (P_min)."
            "</div>"
        )
    else:
        for branch in range(d):
            stages: List[str] = []
            for stage in range(p):
                gpu = ids[branch * p + stage]
                cls = "topo-stage lost" if gpu in lost_set else "topo-stage"
                stages.append(f'<span class="{cls}" title="Tầng {stage + 1}">S{stage + 1}:GPU {gpu:02d}</span>')
            chain = '<span class="topo-sep">→</span>'.join(stages)
            body.append(
                f'<div class="topo-branch"><span class="topo-bname">Nhánh {branch + 1}</span>{chain}</div>'
            )

    spare = list(ids[d * p :]) if (d and p) else list(ids)
    if spare:
        spare_str = ", ".join(f"GPU {g:02d}" for g in spare)
        body.append(f'<div class="topo-unassigned"><b>Ngoài pipeline ({len(spare)}):</b> {spare_str}</div>')

    return (
        f'<div class="topo-panel">'
        f'<div class="topo-head"><span class="topo-title">{html.escape(title)}</span>'
        f'<span class="topo-spec">{html.escape(spec_label)}</span></div>'
        f'{"".join(body)}'
        f"</div>"
    )


def style_plotly(
    fig: go.Figure,
    height: int = 340,
    x_title: Optional[str] = None,
    y_title: Optional[str] = None,
    lock_positive_y: bool = False,
    y_upper: Optional[float] = None,
    y_tickformat: Optional[str] = None,
) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="sans-serif", color="#0f172a", size=12),
        title_font=dict(size=13, color="#0f172a"),
        margin=dict(l=24, r=20, t=42, b=28),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(255,255,255,0.9)",
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        showline=True,
        linewidth=1,
        linecolor="#cbd5e1",
        ticks="outside",
        tickcolor="#cbd5e1",
        fixedrange=True,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#e2e8f0",
        zeroline=True,
        zerolinecolor="#cbd5e1",
        showline=True,
        linewidth=1,
        linecolor="#cbd5e1",
        fixedrange=True,
    )
    if x_title is not None:
        fig.update_xaxes(title_text=x_title)
    if y_title is not None:
        fig.update_yaxes(title_text=y_title)
    if lock_positive_y:
        if y_upper is not None:
            fig.update_yaxes(range=[0, y_upper], rangemode="tozero")
        else:
            fig.update_yaxes(rangemode="tozero")
    if y_tickformat is not None:
        fig.update_yaxes(tickformat=y_tickformat)
    return fig


def render_plotly(fig: go.Figure) -> None:
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": False, "displaylogo": False})


def render_page_nav(page_path: str, label: str) -> None:
    """Render a bottom presentation transition link that degrades gracefully under standalone file tests."""
    try:
        st.page_link(page_path, label=label)
    except Exception:
        st.markdown(f"**{html.escape(label)}**")

