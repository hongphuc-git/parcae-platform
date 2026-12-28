"""Phase 2B Runner: 6-hour continuous H6_CONT & baseline sensitivity sweeps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from simulator.models import ALL_MODEL_KEYS, build_model_spec
from simulator.policies import simulate_bamboo, simulate_varuna
from simulator.run_experiments import _aggregate_runs, run_policy
from simulator.traces import get_trace_slice
from simulator.validator import validate_macro_run


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRACE = ROOT / "data" / "traces" / "p3trace.csv"
OUT_DIR = ROOT / "results" / "raw"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10, help="Seeds for 6h continuous H6_CONT")
    parser.add_argument("--trace-path", type=Path, default=DEFAULT_TRACE)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    h6_trace = get_trace_slice(args.trace_path, "H6_CONT")
    policies = ["On-Demand", "Varuna", "Bamboo", "Parcae-Proactive", "Parcae-Ideal", "Parcae-Reactive"]

    h6_results: Dict[str, Dict[str, object]] = {}
    gpt2_cum_curves: Dict[str, List[float]] = {}
    errs = 0

    for m_key in ALL_MODEL_KEYS:
        model = build_model_spec(m_key)
        h6_results[m_key] = {}
        for pol in policies:
            runs = []
            for sd in range(args.seeds):
                res = run_policy(pol, model, h6_trace, seed=sd, look_ahead=12)
                errs += len(validate_macro_run(res, model, h6_trace))
                runs.append(res)
            h6_results[m_key][pol] = _aggregate_runs(runs)
            if m_key == "gpt-1.5b":
                # Average cumulative progress curve (billion tokens)
                mean_hist = np.mean([r.history_units for r in runs], axis=0) / 1e9
                gpt2_cum_curves[pol] = [float(v) for v in mean_hist]

    (OUT_DIR / "macro_6h_h6_cont.json").write_text(
        json.dumps(
            {
                "trace_summary": h6_trace.summary(),
                "trace_gpu_series": [x[0] for x in h6_trace.intervals],
                "seeds": args.seeds,
                "total_runs": len(ALL_MODEL_KEYS) * len(policies) * args.seeds,
                "validator_errors": errs,
                "gpt2_cumulative_billion_tokens": gpt2_cum_curves,
                "results": h6_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Baseline fairness sensitivity (GPT-2 1.5B HA_DP, 10 seeds, Fig 3.7)
    gpt2 = build_model_spec("gpt-1.5b")
    ha_dp = get_trace_slice(args.trace_path, "HA_DP")
    sens_errs = 0

    varuna_cadences = [20, 40, 60, 90, 120]
    varuna_sweep: Dict[str, object] = {}
    for cad in varuna_cadences:
        runs = []
        for sd in range(args.seeds):
            res = simulate_varuna(gpt2, ha_dp, seed=sd, ckpt_cadence_s=float(cad))
            sens_errs += len(validate_macro_run(res, gpt2, ha_dp))
            runs.append(res)
        varuna_sweep[str(cad)] = _aggregate_runs(runs)

    bamboo_overheads = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.42]
    bamboo_sweep: Dict[str, object] = {}
    for ov in bamboo_overheads:
        runs = []
        for sd in range(args.seeds):
            res = simulate_bamboo(gpt2, ha_dp, seed=sd, redundant_overhead=ov)
            sens_errs += len(validate_macro_run(res, gpt2, ha_dp))
            runs.append(res)
        bamboo_sweep[f"{int(round(ov*100))}"] = _aggregate_runs(runs)

    # Parcae-Proactive reference on same seeds
    parcae_ref = _aggregate_runs(
        [run_policy("Parcae-Proactive", gpt2, ha_dp, seed=sd, look_ahead=12) for sd in range(args.seeds)]
    )

    (OUT_DIR / "macro_baseline_sensitivity.json").write_text(
        json.dumps(
            {
                "model": "gpt-1.5b",
                "trace": "HA_DP",
                "seeds": args.seeds,
                "validator_errors": sens_errs,
                "parcae_proactive_ref": parcae_ref,
                "varuna_ckpt_cadence_s": varuna_sweep,
                "bamboo_redundant_overhead_pct": bamboo_sweep,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Phase 2B complete. validator_errors={errs + sens_errs}")


if __name__ == "__main__":
    main()
