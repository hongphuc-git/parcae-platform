"""Shared visual theme, CSS components, and Plotly styling for PARCAE Research Platform."""

from __future__ import annotations

import html
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import plotly.graph_objects as go
import streamlit as st


POLICY_COLORS: Dict[str, str] = {
    "On-Demand": "#94a3b8",
    "Varuna": "#ef4444",
    "Bamboo": "#f59e0b",
    "Parcae-Reactive": "#38bdf8",
    "Parcae-Proactive": "#10b981",
    "ParcaeGuard": "#a855f7",
    "Parcae-Ideal": "#e2e8f0",
    "Parcae-ElasticAccum": "#10b981",
    "Parcae-NoAccum": "#f59e0b",
    "Checkpoint-Restart": "#ef4444",
}


THEME_CSS = """
<style>
/* Layout spacing */
.block-container {
    padding-top: 1.6rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1320px !important;
}

/* Hero banner */
.parcae-hero {
    background: linear-gradient(135deg, rgba(17, 28, 51, 0.96) 0%, rgba(12, 34, 61, 0.92) 60%, rgba(15, 45, 74, 0.88) 100%);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 16px;
    padding: 1.35rem 1.6rem;
    margin-bottom: 1.15rem;
    box-shadow: 0 10px 28px rgba(2, 6, 23, 0.45);
}
.parcae-badge {
    display: inline-block;
    background: rgba(56, 189, 248, 0.14);
    color: #7dd3fc;
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 999px;
    padding: 0.2rem 0.72rem;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    margin-bottom: 0.55rem;
}
.parcae-hero h1 {
    margin: 0 0 0.35rem 0 !important;
    padding: 0 !important;
    font-size: 1.75rem !important;
    font-weight: 700 !important;
    color: #f8fafc !important;
    line-height: 1.25 !important;
}
.parcae-hero p {
    margin: 0 !important;
    color: #cbd5e1 !important;
    font-size: 0.94rem !important;
    line-height: 1.5 !important;
}

/* KPI cards */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.2rem;
}
.kpi-card {
    background: rgba(17, 28, 51, 0.82);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-top: 3px solid var(--accent, #38bdf8);
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
}
.kpi-label {
    color: #94a3b8;
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.kpi-value {
    color: #f8fafc;
    font-size: 1.65rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    margin: 0.2rem 0 0.25rem 0;
    line-height: 1.2;
}
.kpi-sub {
    display: inline-block;
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--accent, #38bdf8);
    background: rgba(15, 23, 42, 0.65);
    padding: 0.14rem 0.52rem;
    border-radius: 6px;
}

/* Callout box */
.parcae-callout {
    background: rgba(15, 23, 42, 0.72);
    border-left: 4px solid #38bdf8;
    border-top: 1px solid rgba(148, 163, 184, 0.16);
    border-right: 1px solid rgba(148, 163, 184, 0.16);
    border-bottom: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 10px;
    padding: 0.8rem 1.05rem;
    margin: 0.55rem 0 1rem 0;
    color: #e2e8f0;
    font-size: 0.9rem;
    line-height: 1.52;
}
.parcae-callout.warn {
    border-left-color: #f59e0b;
    background: rgba(41, 29, 12, 0.38);
}

/* 32-GPU uniform CSS grid rack */
.rack-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.6rem;
}
.rack-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 0.65rem;
    font-size: 0.8rem;
    color: #cbd5e1;
}
.legend-item {
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
}
.legend-dot {
    width: 10px;
    height: 10px;
    border-radius: 3px;
    display: inline-block;
}
.gpu-rack-grid {
    display: grid;
    grid-template-columns: repeat(8, minmax(0, 1fr));
    gap: 7px;
    background: rgba(15, 23, 42, 0.68);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 14px;
    padding: 12px;
}
@media (max-width: 768px) {
    .gpu-rack-grid {
        grid-template-columns: repeat(4, minmax(0, 1fr));
    }
}
.gpu-tile {
    border-radius: 8px;
    padding: 8px 4px;
    text-align: center;
    min-height: 58px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    font-variant-numeric: tabular-nums;
    border: 1px solid transparent;
}
.gpu-tile.active {
    background: linear-gradient(180deg, rgba(14, 165, 233, 0.28), rgba(2, 132, 199, 0.18));
    border-color: rgba(56, 189, 248, 0.55);
    color: #f0f9ff;
}
.gpu-tile.spare {
    background: linear-gradient(180deg, rgba(16, 185, 129, 0.2), rgba(15, 118, 110, 0.14));
    border-color: rgba(52, 211, 153, 0.45);
    color: #d1fae5;
}
.gpu-tile.lost {
    background: linear-gradient(180deg, rgba(239, 68, 68, 0.32), rgba(185, 28, 28, 0.22));
    border-color: rgba(248, 113, 113, 0.65);
    color: #fee2e2;
}
.gpu-tile .gpu-id {
    font-size: 0.78rem;
    font-weight: 700;
    line-height: 1.15;
}
.gpu-tile .gpu-role {
    font-size: 0.65rem;
    font-weight: 600;
    opacity: 0.92;
    margin-top: 3px;
    line-height: 1.1;
}

/* Pipeline visual card */
.pipe-card {
    background: rgba(17, 28, 51, 0.76);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 13px;
    padding: 0.95rem 1.05rem;
    height: 100%;
}
.pipe-card-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 0.65rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.pipe-dim-pill {
    background: rgba(56, 189, 248, 0.16);
    color: #7dd3fc;
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 999px;
    padding: 0.12rem 0.6rem;
    font-size: 0.76rem;
    font-weight: 700;
}
.branch-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 5px;
    padding: 0.42rem 0.55rem;
    margin-bottom: 0.42rem;
    background: rgba(11, 17, 32, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: 9px;
}
.branch-tag {
    background: rgba(56, 189, 248, 0.18);
    color: #bae6fd;
    font-size: 0.73rem;
    font-weight: 700;
    padding: 0.18rem 0.5rem;
    border-radius: 6px;
    margin-right: 3px;
    white-space: nowrap;
}
.stage-chip {
    display: inline-flex;
    align-items: center;
    gap: 3px;
    padding: 0.16rem 0.46rem;
    border-radius: 6px;
    font-size: 0.73rem;
    font-weight: 600;
    background: rgba(30, 41, 59, 0.92);
    border: 1px solid rgba(125, 211, 252, 0.3);
    color: #e0f2fe;
    white-space: nowrap;
}
.stage-chip.lost {
    background: rgba(127, 29, 29, 0.55);
    border-color: rgba(248, 113, 113, 0.75);
    color: #fecaca;
}
.stage-arrow {
    color: #64748b;
    font-size: 0.75rem;
    font-weight: 700;
}
.spare-bar {
    margin-top: 0.5rem;
    padding: 0.38rem 0.6rem;
    border-radius: 8px;
    background: rgba(16, 185, 129, 0.1);
    border: 1px dashed rgba(52, 211, 153, 0.4);
    color: #a7f3d0;
    font-size: 0.77rem;
}

/* Status pills inside controls */
.stat-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.45rem;
    margin: 0.55rem 0 0.75rem 0;
}
.stat-box {
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 9px;
    padding: 0.45rem 0.55rem;
    text-align: center;
}
.stat-box .num {
    font-size: 1.15rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.2;
}
.stat-box .lbl {
    font-size: 0.7rem;
    color: #94a3b8;
}

/* Tabs polish */
button[data-baseweb="tab"] {
    font-weight: 600 !important;
}
</style>
"""


def setup_page(title: str, icon: str = "⚡") -> None:
    st.set_page_config(page_title=title, page_icon=icon, layout="wide")
    st.markdown(THEME_CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown(
            """
            <div style="background:rgba(15,23,42,0.75);border:1px solid rgba(56,189,248,0.28);
                        border-radius:12px;padding:0.85rem 0.95rem;margin-bottom:0.75rem;">
                <div style="font-size:0.72rem;color:#7dd3fc;font-weight:700;letter-spacing:0.04em;">
                    UET.CN3126 · NHÓM 3
                </div>
                <div style="font-size:1.05rem;font-weight:700;color:#f8fafc;margin-top:0.15rem;">
                    ⚡ PARCAE Platform
                </div>
                <div style="font-size:0.78rem;color:#94a3b8;margin-top:0.3rem;line-height:1.45;">
                    Mô phỏng Vĩ mô (32 GPU) · Vi mô (SimPy 1F1B) · Kiểm chứng 6-CPU PyTorch Gloo.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "**Hướng dẫn demo nhanh:**\n"
            "- **app**: Kéo số GPU bị thu hồi để xem pipeline & tiến độ 5 phút.\n"
            "- **Macro Simulation**: Nhập xác suất mất máy, xem công thức & trace AWS 1h/6h/12h.\n"
            "- **Micro SimPy DES**: Chạy thử 1 bước `1F1B` trực tiếp & xem Gantt ngắt giữa bước.\n"
            "- **Distributed 6CPU Gloo**: Kết quả cập nhật trọng số thật.\n"
            "- **Verification and Audit**: Kiểm toán độc lập 14/14 tệp JSON."
        )


def render_hero(badge: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="parcae-hero">
            <div class="parcae-badge">{html.escape(badge)}</div>
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpis(items: Sequence[Tuple[str, str, str, str]]) -> None:
    """Render a row of KPI cards from (label, value, sublabel, accent_hex) tuples."""
    cards = []
    for label, value, sub, accent in items:
        cards.append(
            f'<div class="kpi-card" style="--accent:{html.escape(accent)}">'
            f'<div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value">{html.escape(value)}</div>'
            f'<div class="kpi-sub">{html.escape(sub)}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_callout(text_html: str, warn: bool = False) -> None:
    cls = "parcae-callout warn" if warn else "parcae-callout"
    st.markdown(f'<div class="{cls}">{text_html}</div>', unsafe_allow_html=True)


def render_gpu_rack(victims: Iterable[int], after_cfg: Tuple[int, int], total_gpus: int = 32) -> None:
    """Render a uniform 4x8 CSS grid showing active pipeline GPUs, spare survivors, and preempted GPUs."""
    victim_set = set(victims)
    survivors = [g for g in range(total_gpus) if g not in victim_set]
    active_need = after_cfg[0] * after_cfg[1] if (after_cfg[0] > 0 and after_cfg[1] > 0) else 0
    active_set = set(survivors[:active_need])

    tiles: List[str] = []
    for gpu_idx in range(total_gpus):
        if gpu_idx in victim_set:
            cls, role = "lost", "BỊ THU HỒI"
        elif gpu_idx in active_set:
            cls, role = "active", "TRONG PIPELINE"
        else:
            cls, role = "spare", "NGOÀI PIPELINE"
        tiles.append(
            f'<div class="gpu-tile {cls}">'
            f'<div class="gpu-id">GPU {gpu_idx}</div>'
            f'<div class="gpu-role">{role}</div>'
            f"</div>"
        )

    st.markdown(
        f"""
        <div class="rack-header">
            <div style="font-size:0.88rem;font-weight:700;color:#e2e8f0;">
                Trạng thái cụm 32 GPU ngay sau sự cố (Phút 2)
            </div>
            <div class="rack-legend">
                <span class="legend-item"><span class="legend-dot" style="background:#38bdf8"></span>Đang chạy ({len(active_set)})</span>
                <span class="legend-item"><span class="legend-dot" style="background:#10b981"></span>Ngoài pipeline ({len(survivors) - len(active_set)})</span>
                <span class="legend-item"><span class="legend-dot" style="background:#ef4444"></span>Bị thu hồi ({len(victim_set)})</span>
            </div>
        </div>
        <div class="gpu-rack-grid">{"".join(tiles)}</div>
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
    dim_label = f"{d} nhánh × {p} tầng" if (d and p) else "Tạm dừng (0 × 0)"
    body_parts: List[str] = []

    if not d or not p:
        body_parts.append(
            '<div style="padding:0.75rem;border-radius:8px;background:rgba(127,29,29,0.3);'
            'border:1px solid rgba(248,113,113,0.45);color:#fecaca;font-size:0.84rem;">'
            "Không đủ GPU để tạo pipeline hợp lệ ở phút này."
            "</div>"
        )
    else:
        for branch in range(d):
            chips: List[str] = []
            for stage in range(p):
                gpu = ids[branch * p + stage]
                is_lost = gpu in lost_set
                chip_cls = "stage-chip lost" if is_lost else "stage-chip"
                mark = " ✕" if is_lost else ""
                chips.append(f'<span class="{chip_cls}" title="Tầng {stage + 1}">T{stage + 1}: GPU {gpu}{mark}</span>')
            joined = '<span class="stage-arrow">→</span>'.join(chips)
            body_parts.append(
                f'<div class="branch-row"><span class="branch-tag">Nhánh {branch + 1}</span>{joined}</div>'
            )

    spare = list(ids[d * p :]) if (d and p) else list(ids)
    if spare:
        spare_str = ", ".join(f"GPU {g}" for g in spare)
        body_parts.append(f'<div class="spare-bar"><b>Ngoài pipeline ({len(spare)} máy rảnh):</b> {spare_str}</div>')

    return (
        f'<div class="pipe-card">'
        f'<div class="pipe-card-title"><span>{html.escape(title)}</span>'
        f'<span class="pipe-dim-pill">{html.escape(dim_label)}</span></div>'
        f'{"".join(body_parts)}'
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
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(17, 28, 51, 0.65)",
        plot_bgcolor="rgba(11, 17, 32, 0.55)",
        font=dict(family="sans-serif", color="#e2e8f0", size=12),
        margin=dict(l=24, r=24, t=44, b=28),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(
        gridcolor="rgba(148, 163, 184, 0.12)",
        zerolinecolor="rgba(148, 163, 184, 0.2)",
        fixedrange=True,
    )
    fig.update_yaxes(
        gridcolor="rgba(148, 163, 184, 0.14)",
        zerolinecolor="rgba(148, 163, 184, 0.25)",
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
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": False})
