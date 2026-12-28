"""Page 4: Automated Verification (15 Unit Tests & 14 JSON Audit)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST_PATH = ROOT / "results" / "audit_manifest.json"

st.title("✅ Verification & Independent JSON Audit")

if not MANIFEST_PATH.exists():
    st.warning("Chưa có `results/audit_manifest.json`. Hãy chạy `python tests/audit_all_results.py`.")
else:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    c1, c2 = st.columns(2)
    c1.metric("JSON Files Passed", f"{manifest['total_passed']} / {manifest['total_expected']}")
    c2.metric("Overall Status", "ALL CLEAN" if manifest["all_passed"] else "FAILED")

    rows = []
    for fname, rep in manifest["files"].items():
        rows.append(
            {
                "JSON File": fname,
                "Status": rep["status"],
                "Size (bytes)": rep.get("size_bytes", 0),
                "Errors": ", ".join(rep.get("errors", [])) or "None",
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
