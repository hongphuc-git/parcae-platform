"""Phase 2C Runner: Improvement 1 (ParcaeGuard) on full 12h (708 min) & 3 stress regimes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np

from simulator.adaptive_guard import simulate_parcae_guard
from simulator.models import ALL_MODEL_KEYS, build_model_spec
from simulator.run_experiments import _aggregate_runs, run_policy
from simulator.traces import generate_synthetic_trace, get_trace_slice
from simulator.validator import validate_macro_run


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRACE = ROOT / "data" / "traces" / "p3trace.csv"
OUT_DIR = ROOT / "results" / "raw"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds-12h", type=int, default=10)
    parser.add_argument("--seeds-stress", type=int, default=15)
    parser.add_argument("--trace-path", type=Path, default=DEFAULT_TRACE)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    full_trace = get_trace_slice(args.trace_path, "FULL_12H")
    policies = [
        "On-Demand",
        "Varuna",
        "Bamboo",
        "Parcae-Proactive",
        "Parcae-Reactive",
        "ParcaeGuard",
        "Parcae-Ideal",
    ]

    res_12h: Dict[str, Dict[str, object]] = {}
    errs_12h = 0

    for m_key in ALL_MODEL_KEYS:
        model = build_model_spec(m_key)
        res_12h[m_key] = {}
        for pol in policies:
            runs = []
            for sd in range(args.seeds_12h):
                if pol == "ParcaeGuard":
                    r = simulate_parcae_guard(model, full_trace, look_ahead=4, seed=sd)
                else:
                    r = run_policy(pol, model, full_trace, seed=sd, look_ahead=12)
                errs_12h += len(validate_macro_run(r, model, full_trace))
                runs.append(r)
            res_12h[m_key][pol] = _aggregate_runs(runs)

    (OUT_DIR / "macro_12h_guard.json").write_text(
        json.dumps(
            {
                "trace_summary": full_trace.summary(),
                "seeds": args.seeds_12h,
                "total_runs": len(ALL_MODEL_KEYS) * len(policies) * args.seeds_12h,
                "validator_errors": errs_12h,
                "results": res_12h,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 3 synthetic stress regimes on GPT-2 1.5B (Table 5.1, Fig 5.1b & c)
    gpt2 = build_model_spec("gpt-1.5b")
    stress_regimes = [
        ("IID_30p", "IID", 30.0),
        ("MARKOV_BURST", "MARKOV_BURST", 0.0),
        ("DIURNAL_WAVE", "DIURNAL_WAVE", 0.0),
    ]
    stress_policies = ["Varuna", "Bamboo", "Parcae-Reactive", "Parcae-Proactive", "ParcaeGuard", "Parcae-Ideal"]
    stress_results: Dict[str, Dict[str, object]] = {}
    skill_traces: Dict[str, object] = {}
    errs_stress = 0

    for label, regime, rate in stress_regimes:
        stress_results[label] = {}
        for pol in stress_policies:
            runs = []
            for sd in range(args.seeds_stress):
                t = generate_synthetic_trace(regime, num_minutes=120, seed=2000 + sd, events_per_hour=rate)
                if pol == "ParcaeGuard":
                    r = simulate_parcae_guard(gpt2, t, look_ahead=4, seed=sd)
                    if sd == 0:
                        skill_traces[label] = {
                            "skill_history": r.extra.get("skill_history", []),
                            "proactive_rate_pct": r.extra.get("proactive_rate_pct", 0.0),
                        }
                else:
                    r = run_policy(pol, gpt2, t, seed=sd, look_ahead=8)
                errs_stress += len(validate_macro_run(r, gpt2, t))
                runs.append(r)
            stress_results[label][pol] = _aggregate_runs(runs)

    (OUT_DIR / "macro_guard_stress.json").write_text(
        json.dumps(
            {
                "model": "gpt-1.5b",
                "seeds": args.seeds_stress,
                "validator_errors": errs_stress,
                "results": stress_results,
                "guard_skill_traces": skill_traces,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Phase 2C complete. validator_errors={errs_12h + errs_stress}")


if __name__ == "__main__":
    main()
