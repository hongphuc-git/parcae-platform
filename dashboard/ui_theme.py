"""Academic presentation & live-simulation theme (adaptive to both Light projector & Dark browser themes)."""

from __future__ import annotations

import html
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from simulator.models import ALL_MODEL_KEYS, ModelSpec, build_model_spec


# High-contrast, projector-safe qualitative palette (distinct hue + luminance per policy)
POLICY_COLORS: Dict[str, str] = {
    "On-Demand": "#111827",         # Charcoal black (reference ceiling)
    "Parcae-Ideal": "#9333ea",      # Vivid purple (oracle upper bound)
    "Parcae-Proactive": "#059669",  # Emerald green (primary Parcae)
    "Parcae-Reactive": "#2563eb",   # Bright royal blue
    "ParcaeGuard": "#db2777",       # Vivid magenta
    "Varuna": "#dc2626",            # Crimson red
    "Bamboo": "#e69f00",            # High-contrast amber gold
    "Parcae-ElasticAccum": "#059669",
    "Parcae-NoAccum": "#e69f00",
    "Checkpoint-Restart": "#dc2626",
}

# Complementary line styles so closely-spaced curves remain clearly separable on projectors
POLICY_DASHES: Dict[str, str] = {
    "On-Demand": "dash",
    "Parcae-Ideal": "dashdot",
    "Parcae-Proactive": "solid",
    "Parcae-Reactive": "solid",
    "ParcaeGuard": "solid",
    "Varuna": "dash",
    "Bamboo": "solid",
    "Parcae-ElasticAccum": "solid",
    "Parcae-NoAccum": "dash",
    "Checkpoint-Restart": "dot",
}


THEME_CSS = """
<style>
.block-container {
    padding-top: 2.6rem !important;
    padding-bottom: 2.8rem !important;
    max-width: 1440px !important;
}

/* Global projector-readable typography for Streamlit widgets & markdown */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
    font-size: 1.06rem;
    line-height: 1.62;
}
[data-testid="stCaptionContainer"] p {
    font-size: 0.94rem !important;
    line-height: 1.5 !important;
}
label[data-testid="stWidgetLabel"] p {
    font-size: 1.02rem !important;
    font-weight: 600 !important;
}
[data-testid="stExpander"] summary p {
    font-size: 1.02rem !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] span {
    font-size: 0.98rem !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] li {
    font-size: 0.92rem !important;
    line-height: 1.55 !important;
}
.katex-display {
    font-size: 1.24rem !important;
}

/* Academic title block (replaces cover slide) */
.pres-header {
    border-bottom: 2px solid rgba(30, 64, 175, 0.7);
    padding-bottom: 1.05rem;
    margin-bottom: 1.4rem;
}
.pres-kicker {
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--primary-color, #2563eb);
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 0.35rem;
}
.pres-header h1 {
    margin: 0 0 0.45rem 0 !important;
    padding: 0 !important;
    font-size: 2.12rem !important;
    font-weight: 700 !important;
    color: var(--text-color) !important;
    line-height: 1.24 !important;
}
.pres-sub {
    margin: 0 !important;
    color: var(--text-color) !important;
    opacity: 0.86;
    font-size: 1.14rem !important;
    line-height: 1.55 !important;
}
.pres-authors {
    margin-top: 0.55rem;
    font-size: 1.0rem;
    color: var(--text-color);
    opacity: 0.78;
}

/* Numbered slide-section divider */
.sec-heading {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.34);
    padding-bottom: 0.45rem;
    margin: 1.8rem 0 1.0rem 0;
}
.sec-num {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.98rem;
    font-weight: 700;
    color: #ffffff;
    background: #1e3a8a;
    padding: 0.18rem 0.58rem;
    border-radius: 4px;
}
.sec-text {
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--text-color);
}

/* 4-column metric strip (stays on 1 row on projector screens) */
.metric-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.9rem;
    margin-bottom: 1.35rem;
}
@media (max-width: 920px) {
    .metric-strip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
.metric-cell {
    background: var(--secondary-background-color);
    border: 1px solid rgba(148, 163, 184, 0.32);
    border-left: 4px solid var(--m-accent, #2563eb);
    border-radius: 6px;
    padding: 0.95rem 1.15rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
}

/* Dedicated collision-free chart title above Plotly figures */
.chart-caption-title {
    font-size: 1.14rem;
    font-weight: 700;
    color: var(--text-color);
    margin: 0.65rem 0 0.2rem 0;
    padding-left: 0.1rem;
}
.metric-lbl {
    color: var(--text-color);
    opacity: 0.74;
    font-size: 0.84rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}
.metric-val {
    color: var(--text-color);
    font-size: 1.62rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    margin: 0.25rem 0 0.2rem 0;
    line-height: 1.2;
}
.metric-note {
    font-size: 0.92rem;
    color: var(--text-color);
    opacity: 0.76;
    line-height: 1.4;
}

/* Slide comparison / concept cards */
.concept-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1.0rem;
    margin: 0.75rem 0 1.25rem 0;
}
@media (max-width: 920px) {
    .concept-grid {
        grid-template-columns: 1fr;
    }
}
.concept-card {
    background: var(--secondary-background-color);
    border: 1px solid rgba(148, 163, 184, 0.32);
    border-top: 3.5px solid #1e3a8a;
    border-radius: 5px;
    padding: 1.05rem 1.2rem;
}
.concept-card.muted {
    border-top-color: #64748b;
}
.concept-card.accent {
    border-top-color: #0d9488;
}
.concept-title {
    font-size: 1.12rem;
    font-weight: 700;
    color: var(--text-color);
    margin-bottom: 0.45rem;
}
.concept-body {
    font-size: 1.03rem;
    color: var(--text-color);
    opacity: 0.9;
    line-height: 1.58;
}

/* Architecture pipeline diagram (ARIMA -> Monte Carlo -> DP) */
.arch-flow {
    display: grid;
    grid-template-columns: 1fr auto 1fr auto 1fr;
    align-items: stretch;
    gap: 0.6rem;
    margin: 0.75rem 0 1.25rem 0;
}
@media (max-width: 920px) {
    .arch-flow {
        grid-template-columns: 1fr;
    }
    .arch-arrow {
        display: none;
    }
}
.arch-step {
    background: var(--secondary-background-color);
    border: 1px solid rgba(148, 163, 184, 0.32);
    border-radius: 5px;
    padding: 0.95rem 1.1rem;
}
.arch-tag {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.84rem;
    font-weight: 700;
    color: #0d9488;
    text-transform: uppercase;
    margin-bottom: 0.25rem;
}
.arch-name {
    font-size: 1.12rem;
    font-weight: 700;
    color: var(--text-color);
    margin-bottom: 0.35rem;
}
.arch-desc {
    font-size: 1.0rem;
    color: var(--text-color);
    opacity: 0.88;
    line-height: 1.54;
}
.arch-arrow {
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.35rem;
    font-weight: 700;
    color: var(--text-color);
    opacity: 0.6;
    padding: 0 0.2rem;
}

/* Technical note / finding box */
.tech-note {
    background: var(--secondary-background-color);
    border: 1px solid rgba(148, 163, 184, 0.32);
    border-left: 4px solid #2563eb;
    border-radius: 4px;
    padding: 0.9rem 1.15rem;
    margin: 0.55rem 0 1.15rem 0;
    color: var(--text-color);
    font-size: 1.04rem;
    line-height: 1.62;
}
.tech-note.caution {
    border-left-color: #d97706;
    background: rgba(217, 119, 6, 0.1);
    border-color: rgba(217, 119, 6, 0.38);
}

/* 32-GPU technical node matrix */
.rack-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.55rem;
    margin-bottom: 0.6rem;
    font-size: 1.0rem;
    color: var(--text-color);
}
.rack-key {
    display: flex;
    flex-wrap: wrap;
    gap: 1.0rem;
    font-size: 0.94rem;
    color: var(--text-color);
    opacity: 0.9;
}
.key-item {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
}
.key-swatch {
    width: 14px;
    height: 14px;
    border-radius: 2px;
    display: inline-block;
}
.gpu-matrix {
    display: grid;
    grid-template-columns: repeat(8, minmax(0, 1fr));
    gap: 7px;
    background: var(--secondary-background-color);
    border: 1px solid rgba(148, 163, 184, 0.32);
    border-radius: 5px;
    padding: 12px;
}
@media (max-width: 768px) {
    .gpu-matrix {
        grid-template-columns: repeat(4, minmax(0, 1fr));
    }
}
.node-cell {
    border-radius: 4px;
    padding: 8px 4px;
    text-align: center;
    min-height: 62px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    font-variant-numeric: tabular-nums;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    color: var(--text-color);
}
.node-cell.active {
    background: rgba(37, 99, 235, 0.16);
    border: 1px solid rgba(59, 130, 246, 0.6);
}
.node-cell.spare {
    background: var(--background-color);
    border: 1px solid rgba(148, 163, 184, 0.38);
    opacity: 0.82;
}
.node-cell.lost {
    background: rgba(220, 38, 38, 0.18);
    border: 1px solid rgba(239, 68, 68, 0.68);
}
.node-id {
    font-size: 0.9rem;
    font-weight: 700;
    line-height: 1.18;
}
.node-state {
    font-family: sans-serif;
    font-size: 0.78rem;
    font-weight: 600;
    margin-top: 3px;
    line-height: 1.15;
    opacity: 0.92;
}

/* Pipeline topology specification panel */
.topo-panel {
    background: var(--secondary-background-color);
    border: 1px solid rgba(148, 163, 184, 0.32);
    border-radius: 5px;
    padding: 1.0rem 1.15rem;
    height: 100%;
}
.topo-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid rgba(148, 163, 184, 0.28);
    padding-bottom: 0.5rem;
    margin-bottom: 0.7rem;
}
.topo-title {
    font-size: 1.06rem;
    font-weight: 700;
    color: var(--text-color);
}
.topo-spec {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--text-color);
    background: var(--background-color);
    border: 1px solid rgba(148, 163, 184, 0.38);
    padding: 0.15rem 0.55rem;
    border-radius: 3px;
}
.topo-branch {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 5px;
    padding: 0.45rem 0.55rem;
    margin-bottom: 0.45rem;
    background: var(--background-color);
    border: 1px solid rgba(148, 163, 184, 0.24);
    border-radius: 4px;
}
.topo-bname {
    font-size: 0.9rem;
    font-weight: 700;
    color: var(--text-color);
    min-width: 68px;
}
.topo-stage {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.84rem;
    padding: 0.16rem 0.46rem;
    border-radius: 3px;
    background: rgba(37, 99, 235, 0.12);
    border: 1px solid rgba(59, 130, 246, 0.45);
    color: var(--text-color);
    white-space: nowrap;
}
.topo-stage.lost {
    background: rgba(220, 38, 38, 0.18);
    border-color: rgba(239, 68, 68, 0.7);
    text-decoration: line-through;
}
.topo-sep {
    color: var(--text-color);
    opacity: 0.55;
    font-size: 0.86rem;
}
.topo-unassigned {
    margin-top: 0.5rem;
    padding: 0.45rem 0.55rem;
    border-top: 1px solid rgba(148, 163, 184, 0.25);
    color: var(--text-color);
    opacity: 0.85;
    font-size: 0.92rem;
}

/* Compact inline counters */
.count-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.55rem;
    margin: 0.6rem 0 0.9rem 0;
}
.count-cell {
    background: var(--secondary-background-color);
    border: 1px solid rgba(148, 163, 184, 0.32);
    border-radius: 4px;
    padding: 0.55rem 0.65rem;
}
.count-cell .v {
    font-size: 1.35rem;
    font-weight: 700;
    color: var(--text-color);
    font-variant-numeric: tabular-nums;
}
.count-cell .k {
    font-size: 0.86rem;
    color: var(--text-color);
    opacity: 0.78;
}

/* Sidebar academic outline */
.sidebar-meta {
    border-bottom: 1px solid rgba(148, 163, 184, 0.32);
    padding-bottom: 0.8rem;
    margin-bottom: 0.8rem;
}
.sidebar-uni {
    font-size: 0.82rem;
    font-weight: 700;
    color: var(--primary-color, #2563eb);
    letter-spacing: 0.03em;
    text-transform: uppercase;
}
.sidebar-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--text-color);
    margin-top: 0.2rem;
    line-height: 1.35;
}
.sidebar-sub {
    font-size: 0.9rem;
    color: var(--text-color);
    opacity: 0.78;
    margin-top: 0.3rem;
    line-height: 1.45;
}

div[data-baseweb="tab-list"] {
    gap: 0.85rem !important;
}
button[data-baseweb="tab"] {
    font-weight: 600 !important;
    font-size: 1.02rem !important;
    padding-left: 0.35rem !important;
    padding-right: 0.35rem !important;
}
</style>
"""


def setup_page(title: str) -> None:
    st.set_page_config(page_title=title, layout="wide")
    st.markdown(THEME_CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.caption(
            "**Bố cục trình bày (5 phần):**\n"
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
    accents = ("#2563eb", "#0d9488", "#4f46e5", "#d97706")
    cells = [
        f'<div class="metric-cell" style="--m-accent:{accents[idx % len(accents)]}">'
        f'<div class="metric-lbl">{html.escape(lbl)}</div>'
        f'<div class="metric-val">{html.escape(val)}</div>'
        f'<div class="metric-note">{html.escape(note)}</div>'
        f"</div>"
        for idx, (lbl, val, note) in enumerate(items)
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
                <span class="key-item"><span class="key-swatch" style="background:rgba(37,99,235,0.35);border:1px solid #3b82f6"></span>Trong pipeline ({len(active_set)})</span>
                <span class="key-item"><span class="key-swatch" style="background:rgba(148,163,184,0.2);border:1px solid #94a3b8"></span>Ngoài pipeline ({len(survivors) - len(active_set)})</span>
                <span class="key-item"><span class="key-swatch" style="background:rgba(220,38,38,0.35);border:1px solid #ef4444"></span>Bị thu hồi ({len(victim_set)})</span>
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
            '<div style="padding:0.65rem;border-radius:3px;background:rgba(220,38,38,0.14);'
            'border:1px solid rgba(239,68,68,0.55);font-size:0.84rem;">'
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
    # Transparent background so Streamlit's active Light/Dark theme renders axis ticks with full contrast
    fig.update_layout(
        height=height + 24,
        font=dict(size=14),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=28, r=22, t=44, b=32),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=13),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        showline=True,
        linewidth=1,
        linecolor="rgba(148, 163, 184, 0.45)",
        fixedrange=True,
        title_font=dict(size=14),
        tickfont=dict(size=13),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.22)",
        zeroline=True,
        zerolinecolor="rgba(148, 163, 184, 0.45)",
        showline=True,
        linewidth=1,
        linecolor="rgba(148, 163, 184, 0.45)",
        fixedrange=True,
        title_font=dict(size=14),
        tickfont=dict(size=13),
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


def render_plotly(fig: go.Figure, top_margin: int = 38, legend_y: float = 1.03) -> None:
    # Extract any Plotly layout title into a dedicated HTML header above the canvas
    # so horizontal top legends NEVER collide with chart titles.
    raw_title = fig.layout.title.text if (fig.layout and fig.layout.title) else None
    if raw_title:
        st.markdown(f'<div class="chart-caption-title">{html.escape(str(raw_title))}</div>', unsafe_allow_html=True)
        fig.update_layout(title=None)
    fig.update_layout(
        margin=dict(l=28, r=22, t=top_margin + 4, b=32),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=legend_y,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            title_text="",
            font=dict(size=13),
        ),
    )
    st.plotly_chart(
        fig,
        width="stretch",
        theme="streamlit",
        config={"scrollZoom": False, "displaylogo": False},
    )


def render_page_nav(page_path: str, label: str) -> None:
    """Render a bottom presentation transition link that degrades gracefully under standalone file tests."""
    try:
        st.page_link(page_path, label=label)
    except Exception:
        st.markdown(f"**{html.escape(label)}**")


def render_model_extraction_box(model: ModelSpec, show_catalog_expander: bool = True) -> None:
    """Explain and display exact ModelSpec parameters extracted from the chosen DNN model."""
    bytes_per_param = (1 + model.optim_state_cnt) * 4
    total_state_gib = (model.total_params * bytes_per_param) / (1024**3)
    best32 = model.best_strategy(32)
    best32_str = (
        f"D={best32[0]}, P={best32[1]} ({model.throughput_units(*best32):,.1f} {model.unit_label})"
        if best32
        else "N/A"
    )
    unit_conv = (
        f"1 mẫu = {model.seq_length} token"
        if model.unit_label == "tok/s"
        else "1 mẫu = 1 ảnh"
    )
    ig_p = f" (loại trừ P ∈ {model.ignore_pp})" if model.ignore_pp else ""

    render_note(
        f"<b>Bộ mô phỏng trích xuất gì khi chọn <code>{html.escape(model.display_name)}</code>?</b> "
        f"(Không nạp tập dữ liệu ảnh/văn bản hay cấp phát trọng số thật)<br>"
        f"• <b>Đưa vào tốc độ danh định <i>q(D, P)</i>:</b> Bảng <b>{len(model.strategy_perf)} cấu hình (D, P)</b> đo thực nghiệm trên GPU V100 "
        f"(cực đại ở 32 GPU: <b>{html.escape(best32_str)}</b>); cỡ lô <b>Global Batch = {model.train_batch_size}</b> "
        f"(micro-batch = {model.micro_batch_size}, {html.escape(unit_conv)}); miền chia tầng hợp lệ <b>P ∈ [{model.min_pp}, {model.max_pp}]</b>{html.escape(ig_p)}.<br>"
        f"• <b>Đưa vào thời gian chuyển cấu hình <i>h_t</i>:</b> Kiến trúc <b>{len(model.layer_params)} khối lớp</b> với "
        f"<b>{model.total_params / 1e6:,.2f} triệu tham số</b> × {bytes_per_param} byte (ước lượng bộ nhớ trạng thái của bộ mô phỏng: FP32 + {model.optim_state_cnt} trạng thái optimizer) = "
        f"<b>{total_state_gib:.2f} GiB trạng thái</b> (chia theo <i>P</i> tầng để tra độ trễ P2P 10 Gb/s), cộng chi phí "
        f"Rendezvous (<b>{model.rdzv_time_ms / 1000:.1f}s</b>), khởi tạo tiến trình (<b>{model.proc_time_ms:.0f} ms</b>), dựng mô hình và tạo nhóm NCCL.<br>"
        f"<span style='opacity:0.82'><i>Lưu ý:</i> Các giá trị <i>h_t</i> là ước lượng chi phí chuyển trạng thái theo mô hình; dashboard không huấn luyện GPT-2/GPT-3 thật trên 32 GPU vật lý.</span>"
    )

    if show_catalog_expander:
        with st.expander(f"Xem bảng thông số 5 mô hình DNN & bảng đo V100 chi tiết của {model.display_name}"):
            cat_rows: List[Dict[str, Any]] = []
            for mk in ALL_MODEL_KEYS:
                m_i = build_model_spec(mk)
                bpp = (1 + m_i.optim_state_cnt) * 4
                gib = (m_i.total_params * bpp) / (1024**3)
                b32 = m_i.best_strategy(32)
                cat_rows.append(
                    {
                        "Mô hình": m_i.display_name,
                        "Số khối lớp": len(m_i.layer_params),
                        "Tham số (Triệu)": round(m_i.total_params / 1e6, 2),
                        "Trạng thái @12B (GiB)": round(gib, 3),
                        "Global / Micro-batch": f"{m_i.train_batch_size} / {m_i.micro_batch_size}",
                        "Miền độ sâu P": f"{m_i.min_pp}–{m_i.max_pp}",
                        "P cố định (Bamboo)": m_i.bamboo_default_pp,
                        "Số điểm đo V100": len(m_i.strategy_perf),
                        "Cực đại 32 GPU": f"({b32[0]},{b32[1]}): {m_i.throughput_units(*b32):,.1f} {m_i.unit_label}" if b32 else "-",
                    }
                )
            st.markdown("**1. Đối chiếu hồ sơ tham số của 5 mô hình trong bộ mô phỏng**")
            st.dataframe(pd.DataFrame(cat_rows), width="stretch", hide_index=True)

            prof_rows = [
                {
                    "D (Nhánh DP)": dp,
                    "P (Tầng PP)": pp,
                    "Tổng GPU (D×P)": dp * pp,
                    "Thời gian 1 bước (ms)": round(step_ms, 2),
                    "Tốc độ gốc (mẫu/s)": round(samp_s, 3),
                    f"Thông lượng q(D,P) ({model.unit_label})": round(model.throughput_units(dp, pp), 2),
                }
                for (dp, pp), (step_ms, samp_s) in sorted(
                    model.strategy_perf.items(),
                    key=lambda kv: (-kv[0][0] * kv[0][1], -model.throughput_units(*kv[0])),
                )
            ]
            st.markdown(f"**2. Bảng tra thông lượng thực nghiệm V100 `q(D, P)` của {model.display_name} ({len(prof_rows)} cấu hình)**")
            st.dataframe(pd.DataFrame(prof_rows), width="stretch", hide_index=True, height=260)

