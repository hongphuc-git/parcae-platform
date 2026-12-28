"""Automated JSON audit across all 14 raw result artifacts (Section 6.2 & Table 6.1)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "results" / "raw"
MANIFEST_PATH = ROOT / "results" / "audit_manifest.json"

EXPECTED_FILES = [
    "predictor_eval.json",
    "macro_1h_summary.json",
    "macro_lookahead_ablation.json",
    "macro_preemption_intensity.json",
    "macro_6h_h6_cont.json",
    "macro_baseline_sensitivity.json",
    "macro_12h_guard.json",
    "macro_guard_stress.json",
    "des_bubble_scaling.json",
    "des_gantt_120s.json",
    "des_vs_macro.json",
    "des_hierarchical_topology.json",
    "gloo_6cpu_convergence.json",
    "gloo_elastic_accum.json",
]


def _check_finite(obj: Any, path: str = "root") -> List[str]:
    issues: List[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            issues.append(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            issues.extend(_check_finite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            issues.extend(_check_finite(v, f"{path}[{idx}]"))
    return issues


def audit_all() -> Dict[str, object]:
    file_reports: Dict[str, object] = {}
    all_ok = True

    for fname in EXPECTED_FILES:
        fpath = RAW_DIR / fname
        if not fpath.exists():
            file_reports[fname] = {"status": "MISSING", "errors": ["File does not exist"]}
            all_ok = False
            continue

        data = json.loads(fpath.read_text(encoding="utf-8"))
        errs = _check_finite(data)

        if data.get("validator_errors", 0) != 0:
            errs.append(f"validator_errors={data.get('validator_errors')}")

        # Specific structural checks
        if fname == "des_bubble_scaling.json":
            max_rel = max(r["rel_err"] for r in data.get("rows", []))
            if max_rel >= 1e-9:
                errs.append(f"DES analytical max_rel={max_rel} >= 1e-9")

        if fname == "des_gantt_120s.json":
            for pol, info in data.get("policies", {}).items():
                total_pct = sum(info.get("breakdown_pct", {}).values())
                if abs(total_pct - 100.0) > 0.1:
                    errs.append(f"{pol} breakdown_pct sum={total_pct:.4f} != 100")

        if fname == "gloo_elastic_accum.json":
            batches = data.get("runs", {}).get("Parcae-ElasticAccum", {}).get("unique_global_batches")
            if batches != [128]:
                errs.append(f"ElasticAccum unique_global_batches={batches} != [128]")

        status = "PASS" if not errs else "FAIL"
        if errs:
            all_ok = False
        file_reports[fname] = {
            "status": status,
            "size_bytes": fpath.stat().st_size,
            "errors": errs,
        }

    manifest = {
        "total_expected": len(EXPECTED_FILES),
        "total_passed": sum(1 for r in file_reports.values() if r["status"] == "PASS"),
        "all_passed": all_ok,
        "files": file_reports,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = audit_all()
    print(f"Audit: {m['total_passed']}/{m['total_expected']} files passed (all_passed={m['all_passed']})")
    if not m["all_passed"]:
        for fn, rep in m["files"].items():
            if rep["status"] != "PASS":
                print(f"  FAIL {fn}: {rep['errors']}")
        sys.exit(1)
