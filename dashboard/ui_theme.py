"""UET/VNU Academic Slide Presentation Theme for Parcae (White/Blue/Green projector style)."""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from simulator.models import ALL_MODEL_KEYS, ModelSpec, build_model_spec

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def _load_data_uri(filename: str) -> str:
    p = _ASSETS_DIR / filename
    if not p.exists():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


_BANNER_URI = _load_data_uri("uet_vnu_banner.png")
_DUAL_SEAL_URI = _load_data_uri("uet_vnu_dual_seal.png")


# High-contrast, projector-safe qualitative palette (distinct hue + luminance per policy)
POLICY_COLORS: Dict[str, str] = {
    "On-Demand": "#111827",         # Charcoal black (reference ceiling)
    "Parcae-Ideal": "#9333ea",      # Vivid purple (oracle upper bound)
    "Parcae-Proactive": "#1f7a2e",  # VNU forest green (primary Parcae)
    "Parcae-Reactive": "#164e96",   # UET royal blue
    "ParcaeGuard": "#db2777",       # Vivid magenta
    "Varuna": "#dc2626",            # Crimson red
    "Bamboo": "#e69f00",            # High-contrast amber gold
    "Parcae-ElasticAccum": "#1f7a2e",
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


def _dual_seal_css() -> str:
    if not _DUAL_SEAL_URI:
        return ""
    return (
        f".uet-head-seal, .uet-sec-seal, .uet-sidebar-seal {{"
        f"background-image: url('{_DUAL_SEAL_URI}');"
        f"background-size: contain;"
        f"background-repeat: no-repeat;"
        f"background-position: center;"
        f"display: inline-block;"
        f"}}"
    )


THEME_CSS = """
<style>
/* Clean pure white academic canvas */
.stApp {
    background-color: #ffffff;
    color: #1e293b;
}
.block-container {
    padding-top: 2.0rem !important;
    padding-bottom: 2.8rem !important;
    padding-left: 2.2rem !important;
    padding-right: 2.2rem !important;
    max-width: 1440px !important;
}

/* Projector-readable typography */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
    font-size: 1.05rem;
    line-height: 1.6;
    color: #1e293b;
}
[data-testid="stCaptionContainer"] p {
    font-size: 0.94rem !important;
    line-height: 1.5 !important;
    color: #475569 !important;
}
label[data-testid="stWidgetLabel"] p {
    font-size: 1.0rem !important;
    font-weight: 600 !important;
    color: #0f3466 !important;
}
[data-testid="stExpander"] summary p {
    font-size: 1.0rem !important;
    font-weight: 600 !important;
    color: #164e96 !important;
}
[data-testid="stSidebar"] {
    background-color: #f4f7fc !important;
    border-right: 1px solid #d5e1f2 !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] span {
    font-size: 0.97rem !important;
    font-weight: 600 !important;
    color: #0f3466 !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] li {
    font-size: 0.91rem !important;
    line-height: 1.52 !important;
    color: #334155 !important;
}
.katex-display {
    font-size: 1.24rem !important;
}

/* Subtle rounded frame around every Plotly figure (matches reference slide template) */
[data-testid="stPlotlyChart"] {
    background: #ffffff;
    border: 1.5px solid #d5e1f2;
    border-radius: 12px;
    padding: 10px 12px 6px 12px;
    margin: 0.35rem 0 0.9rem 0;
}

/* ---- COVER SLIDE BANNER (Slide 1 style) ---- */
.uet-cover {
    position: relative;
    background: #ffffff;
    border: 1.5px solid #d5e1f2;
    border-radius: 14px;
    overflow: hidden;
    margin-bottom: 1.5rem;
    box-shadow: 0 2px 10px rgba(15, 52, 102, 0.05);
}
.uet-cover-topbar {
    display: grid;
    grid-template-columns: 1fr 1fr;
    height: 10px;
}
.uet-cover-topbar .bar-blue {
    background: #0b3c9e;
}
.uet-cover-topbar .bar-green {
    background: #377a22;
}
.uet-cover-banner-img {
    display: block;
    width: 100%;
    height: auto;
    background: #ffffff;
    border-bottom: 1px solid #d5e1f2;
}
.uet-cover-body {
    padding: 2.35rem 2.6rem 2.1rem 2.6rem;
    text-align: center;
    background-image:
        linear-gradient(to right, rgba(22, 78, 150, 0.03) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(22, 78, 150, 0.03) 1px, transparent 1px);
    background-size: 46px 46px;
}
.uet-cover-kicker {
    font-size: 1.02rem;
    font-weight: 700;
    color: #2f7d24;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-bottom: 0.65rem;
}
.uet-cover-title {
    margin: 0 auto 0.85rem auto !important;
    padding: 0 !important;
    max-width: 980px;
    font-size: 2.35rem !important;
    font-weight: 800 !important;
    color: #0f3466 !important;
    line-height: 1.24 !important;
    text-transform: uppercase;
    letter-spacing: 0.01em;
}
.uet-cover-sub {
    margin: 0 auto !important;
    max-width: 900px;
    color: #334155 !important;
    font-size: 1.15rem !important;
    line-height: 1.56 !important;
}
.uet-cover-ribbon {
    height: 36px;
    position: relative;
    background: #0f4488;
    overflow: hidden;
}
.uet-cover-ribbon::before {
    content: "";
    position: absolute;
    left: 0;
    bottom: 0;
    width: 36%;
    height: 100%;
    background: #7db46c;
    clip-path: polygon(0 28%, 100% 72%, 0 100%);
}
.uet-cover-ribbon::after {
    content: "";
    position: absolute;
    right: 0;
    top: 0;
    width: 100%;
    height: 100%;
    background: #ffffff;
    clip-path: polygon(0 0, 100% 0, 100% 100%, 92% 0, 0 0);
    opacity: 0.14;
}

/* ---- INNER PAGE HEADER (Slide 2+ style) ---- */
.uet-page-head {
    position: relative;
    text-align: center;
    padding: 0.95rem 8.2rem 1.1rem 1.8rem;
    margin-bottom: 1.2rem;
    border-bottom: 2px solid #d5e1f2;
    background: linear-gradient(90deg, #ffffff 0%, #f8fbff 50%, #ffffff 100%);
}
.uet-head-seal {
    position: absolute;
    top: 14px;
    right: 16px;
    width: 92px;
    height: 46px;
}
.uet-sidebar-seal {
    width: 72px;
    height: 37px;
    margin-bottom: 0.35rem;
}
@media (max-width: 760px) {
    .uet-page-head {
        padding-right: 1.2rem;
    }
    .uet-head-seal {
        position: static;
        display: block;
        margin: 0 auto 0.5rem auto;
        width: 80px;
        height: 40px;
    }
}
.uet-page-head::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    width: 50%;
    height: 5px;
    background: #164e96;
}
.uet-page-head::after {
    content: "";
    position: absolute;
    top: 0;
    right: 0;
    width: 50%;
    height: 5px;
    background: #2f7d24;
}
.uet-kicker {
    font-size: 0.92rem;
    font-weight: 800;
    color: #2f7d24;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 0.25rem;
}
.uet-page-title {
    margin: 0 auto 0.35rem auto !important;
    padding: 0 !important;
    font-size: 1.98rem !important;
    font-weight: 800 !important;
    color: #164e96 !important;
    line-height: 1.24 !important;
}
.uet-page-sub {
    margin: 0 auto !important;
    max-width: 980px;
    font-size: 1.08rem !important;
    color: #475569 !important;
    line-height: 1.52 !important;
}

/* ---- SLIDE SECTION DIVIDER (centered green kicker + bold blue title) ---- */
.uet-sec-head {
    position: relative;
    text-align: center;
    padding: 1.0rem 5.6rem 0.55rem 5.6rem;
    margin: 1.95rem 0 0.95rem 0;
    border-top: 1px solid #e2eaf6;
}
.uet-sec-seal {
    position: absolute;
    top: 12px;
    right: 4px;
    width: 72px;
    height: 36px;
    opacity: 0.96;
}
@media (max-width: 760px) {
    .uet-sec-head {
        padding-left: 0.5rem;
        padding-right: 0.5rem;
    }
    .uet-sec-seal {
        display: none;
    }
}
.uet-sec-kicker {
    display: inline-block;
    font-size: 0.88rem;
    font-weight: 800;
    color: #2f7d24;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 0.22rem;
}
.uet-sec-title {
    font-size: 1.54rem;
    font-weight: 800;
    color: #164e96;
    line-height: 1.28;
    margin: 0;
}

/* ---- NUMBERED TOC GRID (Slide 2 style) ---- */
.uet-toc-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.72rem 1.0rem;
    margin: 0.45rem 0 1.0rem 0;
}
@media (max-width: 820px) {
    .uet-toc-grid {
        grid-template-columns: 1fr;
    }
}
.uet-toc-item {
    display: flex;
    align-items: center;
    gap: 0.9rem;
    background: #eef3fb;
    border: 1px solid #dce6f5;
    border-radius: 12px;
    padding: 0.72rem 1.05rem;
}
.uet-badge-circle {
    flex: 0 0 42px;
    width: 42px;
    height: 42px;
    border-radius: 999px;
    background: #164e96;
    color: #ffffff;
    font-weight: 800;
    font-size: 1.02rem;
    display: flex;
    align-items: center;
    justify-content: center;
    font-variant-numeric: tabular-nums;
}
.uet-toc-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: #0f3466;
    line-height: 1.25;
}
.uet-toc-desc {
    font-size: 0.92rem;
    color: #475569;
    margin-top: 0.12rem;
    line-height: 1.35;
}

/* ---- NUMBERED STATEMENT LIST (Slide 3, 12, 15, 40 style) ---- */
.uet-num-list {
    display: flex;
    flex-direction: column;
    gap: 0.62rem;
    margin: 0.5rem 0 1.0rem 0;
}
.uet-num-row {
    display: flex;
    align-items: center;
    gap: 0.95rem;
    background: #eef3fb;
    border: 1px solid #dce6f5;
    border-radius: 12px;
    padding: 0.76rem 1.15rem;
}
.uet-num-body {
    font-size: 1.05rem;
    color: #1e293b;
    line-height: 1.5;
}
.uet-num-body b {
    color: #0f3466;
}

/* ---- SOLID BLUE FORMULA BANNER (Slides 5, 10, 13, 35 style) ---- */
.uet-formula-banner {
    background: #164e96;
    color: #ffffff;
    border-radius: 14px;
    padding: 1.1rem 1.5rem;
    margin: 0.55rem 0 0.85rem 0;
    text-align: center;
    box-shadow: 0 3px 10px rgba(22, 78, 150, 0.16);
}
.uet-formula-banner .f-main {
    font-family: ui-serif, Georgia, Cambria, "Times New Roman", serif;
    font-size: 1.52rem;
    font-weight: 700;
    color: #ffffff;
    letter-spacing: 0.01em;
    line-height: 1.38;
}
.uet-formula-banner .f-sub {
    font-size: 1.0rem;
    color: rgba(255, 255, 255, 0.9);
    margin-top: 0.3rem;
}
/* Font-independent mathematical accents (avoids missing Unicode combining-mark boxes on Windows) */
.math-vec, .math-hat, .math-tilde {
    position: relative;
    display: inline-block;
    font-style: italic;
    padding-top: 0.14em;
    line-height: 1.0;
}
.math-vec::before {
    content: "→";
    position: absolute;
    top: -0.46em;
    left: 50%;
    transform: translateX(-46%) scaleX(0.88);
    font-style: normal;
    font-size: 0.62em;
    font-weight: 700;
    line-height: 1;
}
.math-hat::before {
    content: "^";
    position: absolute;
    top: -0.46em;
    left: 50%;
    transform: translateX(-50%);
    font-style: normal;
    font-size: 0.72em;
    font-weight: 700;
    line-height: 1;
}
.math-tilde::before {
    content: "~";
    position: absolute;
    top: -0.48em;
    left: 50%;
    transform: translateX(-50%);
    font-style: normal;
    font-size: 0.72em;
    font-weight: 700;
    line-height: 1;
}

/* ---- TAKEAWAY CALLOUT BAR (Bottom pill bar on Slides 4, 5, 7, 8, 9, 12, 16-23, 34, 38-40) ---- */
.uet-takeaway {
    background: #e8effa;
    border: 1px solid #cfddf3;
    border-radius: 12px;
    padding: 0.85rem 1.3rem;
    margin: 0.8rem 0 0.55rem 0;
    font-size: 1.06rem;
    font-weight: 700;
    color: #0f3466;
    line-height: 1.5;
    text-align: left;
}
.uet-takeaway.green {
    background: #edf6eb;
    border-color: #c5e0be;
    color: #1e5617;
}
.uet-takeaway.amber {
    background: #fef6e7;
    border-color: #f3d69b;
    color: #7c4a03;
}

/* ---- SOURCE FOOTER (Matches "Nguồn: ..." on every slide) ---- */
.uet-source {
    font-size: 0.88rem;
    color: #64748b;
    margin: 0.3rem 0 0.9rem 0.15rem;
    line-height: 1.45;
}

/* ---- BIG STAT HIGHLIGHT CARD (Slides 10, 13, 31, 33, 36 style) ---- */
.uet-stat-card {
    background: #eef3fb;
    border: 1px solid #d5e1f2;
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    text-align: center;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.uet-stat-kicker {
    font-size: 0.88rem;
    font-weight: 700;
    color: #0f3466;
    margin-bottom: 0.25rem;
}
.uet-stat-num {
    font-size: 1.8rem;
    font-weight: 800;
    color: #164e96;
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
    margin: 0.1rem 0 0.25rem 0;
    white-space: nowrap;
}
.uet-stat-num.green {
    color: #2f7d24;
}
.uet-stat-sub {
    font-size: 0.95rem;
    color: #334155;
    line-height: 1.42;
}

/* ---- PILL TAGS ("BÀI GỐC" blue / "NHÓM TÁI LẬP" green — Slides 16-18) ---- */
.uet-pill-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.6rem;
    margin: 0.55rem 0 0.45rem 0;
}
.uet-pill {
    display: inline-block;
    padding: 0.24rem 0.9rem;
    border-radius: 999px;
    font-size: 0.84rem;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.uet-pill.blue { background: #164e96; }
.uet-pill.green { background: #2f7d24; }
.uet-pill.navy { background: #0f3466; }
.uet-pill-caption {
    font-size: 0.96rem;
    color: #334155;
    font-weight: 500;
}

/* ---- STYLED ACADEMIC TABLE (Slides 19, 24, 37, 39 style) ---- */
.uet-table-wrap {
    width: 100%;
    overflow-x: auto;
    margin: 0.55rem 0 0.95rem 0;
    border-radius: 10px;
    border: 1px solid #d5e1f2;
}
.uet-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.99rem;
    font-variant-numeric: tabular-nums;
    background: #ffffff;
}
.uet-table thead th {
    background: #164e96;
    color: #ffffff;
    font-weight: 700;
    padding: 0.72rem 0.95rem;
    text-align: left;
    border-bottom: 2px solid #0f3466;
    line-height: 1.3;
}
.uet-table tbody td {
    padding: 0.66rem 0.95rem;
    color: #1e293b;
    border-bottom: 1px solid #e2eaf6;
    vertical-align: top;
    line-height: 1.45;
}
.uet-table tbody tr:nth-child(even) td {
    background: #f3f7fd;
}
.uet-table tbody tr:last-child td {
    border-bottom: none;
}
.uet-table td strong {
    color: #0f3466;
}

/* ---- 4-COLUMN METRIC STRIP (Restyled to pale UET cards) ---- */
.metric-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.2rem;
}
@media (max-width: 920px) {
    .metric-strip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
.metric-cell {
    background: #eef3fb;
    border: 1px solid #d5e1f2;
    border-top: 4px solid var(--m-accent, #164e96);
    border-radius: 12px;
    padding: 0.92rem 1.1rem;
    text-align: left;
}
.metric-lbl {
    color: #334155;
    font-size: 0.82rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}
.metric-val {
    color: #0f3466;
    font-size: 1.42rem;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    margin: 0.22rem 0 0.16rem 0;
    line-height: 1.22;
}
.metric-note {
    font-size: 0.9rem;
    color: #475569;
    line-height: 1.38;
}

/* ---- 3-COLUMN CONCEPT / PROBLEM CARDS (Slides 27-28 style) ---- */
.concept-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.95rem;
    margin: 0.65rem 0 1.1rem 0;
}
@media (max-width: 920px) {
    .concept-grid {
        grid-template-columns: 1fr;
    }
}
.concept-card {
    background: #eef3fb;
    border: 1px solid #d5e1f2;
    border-top: 4px solid #164e96;
    border-radius: 12px;
    padding: 1.05rem 1.2rem;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.concept-card.muted {
    border-top-color: #64748b;
}
.concept-card.accent {
    border-top-color: #2f7d24;
    background: #f1f8ef;
    border-color: #cde3c8;
}
.concept-title {
    font-size: 1.14rem;
    font-weight: 800;
    color: #0f3466;
    margin-bottom: 0.45rem;
}
.concept-card.accent .concept-title {
    color: #1e5617;
}
.concept-body {
    font-size: 1.02rem;
    color: #1e293b;
    line-height: 1.56;
}
.concept-chip {
    margin-top: 0.85rem;
    background: #164e96;
    color: #ffffff;
    font-weight: 700;
    font-size: 0.9rem;
    text-align: center;
    padding: 0.42rem 0.7rem;
    border-radius: 8px;
}
.concept-card.accent .concept-chip {
    background: #2f7d24;
}

/* ---- ARCHITECTURE PIPELINE FLOW (ARIMA -> Monte Carlo -> DP) ---- */
.arch-flow {
    display: grid;
    grid-template-columns: 1fr auto 1fr auto 1fr;
    align-items: stretch;
    gap: 0.55rem;
    margin: 0.65rem 0 1.05rem 0;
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
    background: #eef3fb;
    border: 1px solid #d5e1f2;
    border-radius: 12px;
    padding: 0.95rem 1.08rem;
}
.arch-tag {
    display: inline-block;
    background: #164e96;
    color: #ffffff;
    font-size: 0.8rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    padding: 0.16rem 0.58rem;
    border-radius: 999px;
    margin-bottom: 0.45rem;
}
.arch-name {
    font-size: 1.12rem;
    font-weight: 800;
    color: #0f3466;
    margin-bottom: 0.35rem;
}
.arch-desc {
    font-size: 0.99rem;
    color: #1e293b;
    line-height: 1.52;
    background: #ffffff;
    border: 1px solid #e2eaf6;
    border-radius: 8px;
    padding: 0.65rem 0.8rem;
}
.arch-arrow {
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.65rem;
    font-weight: 800;
    color: #164e96;
    padding: 0 0.15rem;
}

/* ---- TECHNICAL NOTE / CALLOUT BOX ---- */
.tech-note {
    background: #eef3fb;
    border: 1px solid #d5e1f2;
    border-left: 4.5px solid #164e96;
    border-radius: 10px;
    padding: 0.9rem 1.18rem;
    margin: 0.55rem 0 1.05rem 0;
    color: #1e293b;
    font-size: 1.02rem;
    line-height: 1.58;
}
.tech-note.caution {
    border-left-color: #d97706;
    background: #fef8ec;
    border-color: #f3d69b;
}

/* ---- Q&A APPENDIX CARDS (Slide 42 style) ---- */
.uet-qa-card {
    background: #eef3fb;
    border: 1px solid #d5e1f2;
    border-radius: 12px;
    padding: 0.95rem 1.25rem;
    margin-bottom: 0.72rem;
}
.uet-qa-q {
    font-size: 1.08rem;
    font-weight: 800;
    color: #164e96;
    margin-bottom: 0.3rem;
}
.uet-qa-a {
    font-size: 1.01rem;
    color: #1e293b;
    line-height: 1.55;
}

/* ---- CHART CAPTION TITLE ---- */
.chart-caption-title {
    font-size: 1.1rem;
    font-weight: 800;
    color: #0f3466;
    margin: 0.55rem 0 0.12rem 0;
    padding-left: 0.15rem;
}

/* ---- 32-GPU TECHNICAL NODE MATRIX ---- */
.rack-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.55rem;
    margin-bottom: 0.6rem;
    font-size: 1.0rem;
    color: #0f3466;
}
.rack-key {
    display: flex;
    flex-wrap: wrap;
    gap: 1.0rem;
    font-size: 0.93rem;
    color: #334155;
}
.key-item {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
}
.key-swatch {
    width: 14px;
    height: 14px;
    border-radius: 3px;
    display: inline-block;
}
.gpu-matrix {
    display: grid;
    grid-template-columns: repeat(8, minmax(0, 1fr));
    gap: 7px;
    background: #eef3fb;
    border: 1.5px solid #d5e1f2;
    border-radius: 12px;
    padding: 12px;
}
@media (max-width: 768px) {
    .gpu-matrix {
        grid-template-columns: repeat(4, minmax(0, 1fr));
    }
}
.node-cell {
    border-radius: 6px;
    padding: 8px 4px;
    text-align: center;
    min-height: 62px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    font-variant-numeric: tabular-nums;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
.node-cell.active {
    background: #dce8fa;
    border: 1.5px solid #164e96;
    color: #0f3466;
}
.node-cell.spare {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    color: #475569;
}
.node-cell.lost {
    background: #fee2e2;
    border: 1.5px solid #dc2626;
    color: #991b1b;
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
}

/* ---- PIPELINE TOPOLOGY PANEL ---- */
.topo-panel {
    background: #eef3fb;
    border: 1.5px solid #d5e1f2;
    border-radius: 12px;
    padding: 1.0rem 1.15rem;
    height: 100%;
}
.topo-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid #cbd8ee;
    padding-bottom: 0.5rem;
    margin-bottom: 0.7rem;
}
.topo-title {
    font-size: 1.06rem;
    font-weight: 800;
    color: #0f3466;
}
.topo-spec {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.9rem;
    font-weight: 700;
    color: #ffffff;
    background: #164e96;
    padding: 0.16rem 0.6rem;
    border-radius: 999px;
}
.topo-branch {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 5px;
    padding: 0.45rem 0.58rem;
    margin-bottom: 0.45rem;
    background: #ffffff;
    border: 1px solid #dce6f5;
    border-radius: 8px;
}
.topo-bname {
    font-size: 0.9rem;
    font-weight: 700;
    color: #0f3466;
    min-width: 68px;
}
.topo-stage {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.84rem;
    padding: 0.16rem 0.46rem;
    border-radius: 4px;
    background: #dce8fa;
    border: 1px solid #7aa3de;
    color: #0f3466;
    white-space: nowrap;
}
.topo-stage.lost {
    background: #fee2e2;
    border-color: #dc2626;
    color: #991b1b;
    text-decoration: line-through;
}
.topo-sep {
    color: #164e96;
    font-size: 0.88rem;
    font-weight: 700;
}
.topo-unassigned {
    margin-top: 0.5rem;
    padding: 0.45rem 0.55rem;
    border-top: 1px solid #cbd8ee;
    color: #334155;
    font-size: 0.92rem;
}

/* ---- COMPACT COUNTERS ---- */
.count-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.55rem;
    margin: 0.6rem 0 0.9rem 0;
}
.count-cell {
    background: #eef3fb;
    border: 1px solid #d5e1f2;
    border-radius: 10px;
    padding: 0.55rem 0.65rem;
    text-align: center;
}
.count-cell .v {
    font-size: 1.42rem;
    font-weight: 800;
    color: #164e96;
    font-variant-numeric: tabular-nums;
}
.count-cell .k {
    font-size: 0.85rem;
    color: #334155;
    font-weight: 600;
}

/* ---- TABS ---- */
div[data-baseweb="tab-list"] {
    gap: 0.55rem !important;
    border-bottom: 2px solid #dce6f5 !important;
}
button[data-baseweb="tab"] {
    font-weight: 700 !important;
    font-size: 0.96rem !important;
    color: #334155 !important;
    padding-left: 0.35rem !important;
    padding-right: 0.35rem !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #164e96 !important;
}
</style>
"""


def setup_page(title: str) -> None:
    st.set_page_config(page_title=title, layout="wide")
    st.markdown(THEME_CSS, unsafe_allow_html=True)
    seal_css = _dual_seal_css()
    if seal_css:
        st.markdown(f"<style>{seal_css}</style>", unsafe_allow_html=True)
    with st.sidebar:
        seal_html = '<span class="uet-sidebar-seal" aria-label="UET VNU"></span>' if _DUAL_SEAL_URI else ""
        st.markdown(
            f'<div style="border-bottom:2px solid #164e96;padding-bottom:0.45rem;margin-bottom:0.6rem;">'
            f'{seal_html}'
            f'<div style="font-size:0.76rem;font-weight:800;color:#2f7d24;letter-spacing:0.05em;text-transform:uppercase;">'
            f'ĐHQGHN · UET</div>'
            f'<div style="font-size:1.05rem;font-weight:800;color:#164e96;margin-top:0.1rem;">'
            f'Báo cáo Parcae</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "**Mục lục trình bày (5 trang / 10 phần):**\n"
            "1. **app** — 01–04: Bối cảnh, Liveput, Giải pháp & Demo 32 GPU\n"
            "2. **Macro Simulation** — 05–07: Vĩ mô 60s, ARIMA & ParcaeGuard\n"
            "3. **Micro SimPy DES** — 05–07: 1F1B, Gantt 120s & NVLink 2 tầng\n"
            "4. **Distributed 6CPU Gloo** — 07: PyTorch Gloo & Elastic Accum\n"
            "5. **Verification and Audit** — 08–10 & Phụ lục: Phản biện, Kết luận & Q&A"
        )


def render_cover(kicker: str, title: str, subtitle: str) -> None:
    if _BANNER_URI:
        top_html = f'<img src="{_BANNER_URI}" alt="UET & VNU Logo" class="uet-cover-banner-img" />'
    else:
        top_html = (
            '<div class="uet-cover-topbar">'
            '<div class="bar-blue"></div><div class="bar-green"></div>'
            '</div>'
        )
    st.markdown(
        f"""
        <div class="uet-cover">
            {top_html}
            <div class="uet-cover-body">
                <div class="uet-cover-kicker">{html.escape(kicker)}</div>
                <h1 class="uet-cover-title">{html.escape(title)}</h1>
                <p class="uet-cover-sub">{html.escape(subtitle)}</p>
            </div>
            <div class="uet-cover-ribbon"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_header(kicker: str, title: str, subtitle: str, authors: Optional[str] = None) -> None:
    author_html = f'<div style="margin-top:0.45rem;font-size:0.96rem;color:#475569;">{html.escape(authors)}</div>' if authors else ""
    seal_html = '<span class="uet-head-seal" aria-label="UET VNU Seal"></span>' if _DUAL_SEAL_URI else ""
    st.markdown(
        f"""
        <div class="uet-page-head">
            {seal_html}
            <div class="uet-kicker">{html.escape(kicker)}</div>
            <h1 class="uet-page-title">{html.escape(title)}</h1>
            <p class="uet-page-sub">{html.escape(subtitle)}</p>
            {author_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section(kicker_or_number: str, title: str) -> None:
    seal_html = '<span class="uet-sec-seal" aria-label="UET VNU"></span>' if _DUAL_SEAL_URI else ""
    st.markdown(
        f'<div class="uet-sec-head">'
        f'{seal_html}'
        f'<div class="uet-sec-kicker">{html.escape(kicker_or_number)}</div>'
        f'<div class="uet-sec-title">{html.escape(title)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_toc(items: Sequence[Tuple[str, str, str]]) -> None:
    cells = [
        f'<div class="uet-toc-item">'
        f'<div class="uet-badge-circle">{html.escape(num)}</div>'
        f'<div><div class="uet-toc-title">{html.escape(title)}</div>'
        f'<div class="uet-toc-desc">{html.escape(desc)}</div></div>'
        f'</div>'
        for num, title, desc in items
    ]
    st.markdown(f'<div class="uet-toc-grid">{"".join(cells)}</div>', unsafe_allow_html=True)


def render_numbered_rows(rows: Sequence[Tuple[str, str]]) -> None:
    html_rows = [
        f'<div class="uet-num-row">'
        f'<div class="uet-badge-circle">{html.escape(num)}</div>'
        f'<div class="uet-num-body">{body_html}</div>'
        f'</div>'
        for num, body_html in rows
    ]
    st.markdown(f'<div class="uet-num-list">{"".join(html_rows)}</div>', unsafe_allow_html=True)


def render_formula_banner(formula_html: str, subtitle: Optional[str] = None) -> None:
    sub_html = f'<div class="f-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="uet-formula-banner"><div class="f-main">{formula_html}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_takeaway(text_html: str, tone: str = "blue") -> None:
    cls = "uet-takeaway"
    if tone == "green":
        cls += " green"
    elif tone == "amber":
        cls += " amber"
    st.markdown(f'<div class="{cls}">{text_html}</div>', unsafe_allow_html=True)


def render_source(text: str) -> None:
    st.markdown(f'<div class="uet-source">Nguồn: {html.escape(text)}</div>', unsafe_allow_html=True)


def render_big_stat(value: str, label: str, sub: str = "", green: bool = False) -> None:
    num_cls = "uet-stat-num green" if green else "uet-stat-num"
    sub_html = f'<div class="uet-stat-sub">{sub}</div>' if sub else ""
    st.markdown(
        f'<div class="uet-stat-card">'
        f'<div class="uet-stat-kicker">{html.escape(label)}</div>'
        f'<div class="{num_cls}">{html.escape(value)}</div>'
        f'{sub_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_pill_label(badge: str, caption: str, tone: str = "blue") -> None:
    cls = tone if tone in ("blue", "green", "navy") else "blue"
    st.markdown(
        f'<div class="uet-pill-row">'
        f'<span class="uet-pill {cls}">{html.escape(badge)}</span>'
        f'<span class="uet-pill-caption">{caption}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_styled_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    align: Optional[Sequence[str]] = None,
) -> None:
    def _al(idx: int) -> str:
        if align and idx < len(align):
            return f' style="text-align:{align[idx]};"'
        return ""

    head_html = "".join(f'<th{_al(i)}>{html.escape(h)}</th>' for i, h in enumerate(headers))
    body_rows = []
    for r in rows:
        tds = "".join(f'<td{_al(i)}>{cell}</td>' for i, cell in enumerate(r))
        body_rows.append(f"<tr>{tds}</tr>")
    st.markdown(
        f'<div class="uet-table-wrap"><table class="uet-table">'
        f'<thead><tr>{head_html}</tr></thead>'
        f'<tbody>{"".join(body_rows)}</tbody>'
        f'</table></div>',
        unsafe_allow_html=True,
    )


def render_qa_cards(items: Sequence[Tuple[str, str]]) -> None:
    cards = [
        f'<div class="uet-qa-card">'
        f'<div class="uet-qa-q">{html.escape(q)}</div>'
        f'<div class="uet-qa-a">{a_html}</div>'
        f'</div>'
        for q, a_html in items
    ]
    st.markdown("".join(cards), unsafe_allow_html=True)


def render_metrics(items: Sequence[Tuple[str, str, str]]) -> None:
    accents = ("#164e96", "#2f7d24", "#0f3466", "#d97706")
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
            <div style="font-weight:800;">Phân bổ 32 nút GPU tại thời điểm thu hồi (Phút 2)</div>
            <div class="rack-key">
                <span class="key-item"><span class="key-swatch" style="background:#dce8fa;border:1.5px solid #164e96"></span>Trong pipeline ({len(active_set)})</span>
                <span class="key-item"><span class="key-swatch" style="background:#ffffff;border:1px solid #cbd5e1"></span>Ngoài pipeline ({len(survivors) - len(active_set)})</span>
                <span class="key-item"><span class="key-swatch" style="background:#fee2e2;border:1.5px solid #dc2626"></span>Bị thu hồi ({len(victim_set)})</span>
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
            '<div style="padding:0.7rem;border-radius:8px;background:#fee2e2;'
            'border:1px solid #dc2626;color:#991b1b;font-size:0.95rem;font-weight:600;">'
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
        height=height + 24,
        font=dict(size=14, color="#1e293b"),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        margin=dict(l=28, r=22, t=44, b=32),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=13, color="#1e293b"),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        showline=True,
        linewidth=1.2,
        linecolor="#94a3b8",
        fixedrange=True,
        title_font=dict(size=14, color="#0f3466"),
        tickfont=dict(size=13, color="#334155"),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#e2eaf6",
        zeroline=True,
        zerolinecolor="#94a3b8",
        showline=True,
        linewidth=1.2,
        linecolor="#94a3b8",
        fixedrange=True,
        title_font=dict(size=14, color="#0f3466"),
        tickfont=dict(size=13, color="#334155"),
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
            font=dict(size=13, color="#1e293b"),
        ),
    )
    st.plotly_chart(
        fig,
        width="stretch",
        theme="streamlit",
        config={"scrollZoom": False, "displaylogo": False},
    )


def render_page_nav(page_path: str, label: str) -> None:
    try:
        st.page_link(page_path, label=label)
    except Exception:
        st.markdown(f"**{html.escape(label)}**")


def render_model_extraction_box(model: ModelSpec, show_catalog_expander: bool = True) -> None:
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
        f"<b>{model.total_params / 1e6:,.2f} triệu tham số</b> × {bytes_per_param} byte (ước lượng bộ nhớ trạng thái: FP32 + {model.optim_state_cnt} trạng thái optimizer) = "
        f"<b>{total_state_gib:.2f} GiB trạng thái</b> (chia theo <i>P</i> tầng để tra độ trễ P2P 10 Gb/s), cộng chi phí "
        f"Rendezvous (<b>{model.rdzv_time_ms / 1000:.1f}s</b>), khởi tạo tiến trình (<b>{model.proc_time_ms:.0f} ms</b>), dựng mô hình và tạo nhóm NCCL.<br>"
        f"<span style='color:#475569'><i>Lưu ý:</i> Các giá trị <i>h_t</i> là ước lượng chi phí chuyển trạng thái theo mô hình; dashboard không huấn luyện GPT-2/GPT-3 thật trên 32 GPU vật lý.</span>"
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
