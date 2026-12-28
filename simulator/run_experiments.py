"""Phase 2A Runner: 1h canonical traces (4x5x6), look-ahead ablation, and preemption intensity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from simulator.models import ALL_MODEL_KEYS, build_model_spec
from simulator.policies import (
    MacroRunResult,
    simulate_bamboo,
    simulate_ondemand,
    simulate_parcae,
    simulate_varuna,
)
from simulator.predictor import evaluate_predictors_l1, StabilizedARIMAPredictor
from simulator.traces import generate_synthetic_trace, get_trace_slice, load_p3trace_intervals
from simulator.validator import validate_macro_run


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRACE = ROOT / "data" / "traces" / "p3trace.csv"
OUT_DIR = ROOT / "results" / "raw"


def _aggregate_runs(runs: List[MacroRunResult]) -> Dict[str, object]:
    goodputs = [r.goodput for r in runs]
    costs = [r.cost_per_1m_units for r in runs if np.isfinite(r.cost_per_1m_units)]
    alloc_s = sum(r.allocated_gpu_seconds for r in runs)
    eff_pct = (100.0 * sum(r.effective_comp_s for r in runs) / alloc_s) if alloc_s > 0 else 0.0
    red_pct = (100.0 * sum(r.redundant_comp_s for r in runs) / alloc_s) if alloc_s > 0 else 0.0
    recfg_pct = (100.0 * sum(r.reconfig_s for r in runs) / alloc_s) if alloc_s > 0 else 0.0
    ckpt_pct = (100.0 * sum(r.checkpoint_s for r in runs) / alloc_s) if alloc_s > 0 else 0.0
    unutil_pct = (100.0 * sum(r.unutilized_s for r in runs) / alloc_s) if alloc_s > 0 else 0.0
    return {
        "mean_goodput": float(np.mean(goodputs)),
        "std_goodput": float(np.std(goodputs)),
        "median_goodput": float(np.median(goodputs)),
        "mean_cost_per_1m": float(np.mean(costs)) if costs else None,
        "eff_gpu_pct": float(eff_pct),
        "breakdown_pct": {
            "effective": float(eff_pct),
            "redundant": float(red_pct),
            "reconfig": float(recfg_pct),
            "checkpoint": float(ckpt_pct),
            "unutilized": float(unutil_pct),
        },
        "mean_migrations": float(np.mean([r.migrations for r in runs])),
        "mean_rollbacks": float(np.mean([r.rollbacks for r in runs])),
        "n_runs": len(runs),
    }


def run_policy(policy_name: str, model, trace, seed: int, look_ahead: int = 12) -> MacroRunResult:
    if policy_name == "On-Demand":
        return simulate_ondemand(model, trace, seed=seed)
    if policy_name == "Varuna":
        return simulate_varuna(model, trace, seed=seed)
    if policy_name == "Bamboo":
        return simulate_bamboo(model, trace, seed=seed)
    if policy_name == "Parcae-Reactive":
        return simulate_parcae(model, trace, mode="Reactive", look_ahead=1, seed=seed)
    if policy_name == "Parcae-Proactive":
        return simulate_parcae(model, trace, mode="Proactive", look_ahead=look_ahead, seed=seed)
    if policy_name == "Parcae-Ideal":
        return simulate_parcae(model, trace, mode="Ideal", look_ahead=look_ahead, seed=seed)
    raise ValueError(f"Unknown policy: {policy_name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20, help="Seeds for 1h canonical matrix")
    parser.add_argument("--intensity-seeds", type=int, default=15, help="Seeds for IID intensity sweep")
    parser.add_argument("--trace-path", type=Path, default=DEFAULT_TRACE)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    validator_errors = 0

    # 1. Predictor evaluation (Table 3.1 & Fig 3.1)
    full_intervals = load_p3trace_intervals(args.trace_path, pad_to_minutes=708)
    node_counts = [x[0] for x in full_intervals]
    l1_stats = evaluate_predictors_l1(node_counts, horizons=(2, 6, 12), past_window=12)

    arima = StabilizedARIMAPredictor()
    rolling_arima_pred = []
    for idx in range(len(node_counts)):
        if idx < 12:
            rolling_arima_pred.append(node_counts[idx])
        else:
            fc = arima.predict(node_counts[idx - 12 : idx], horizon=4)
            rolling_arima_pred.append(int(fc[0]))

    predictor_payload = {
        "l1_errors": l1_stats,
        "trace_12h_real": node_counts,
        "trace_12h_arima_h12_i4": rolling_arima_pred,
        "validator_errors": 0,
    }
    (OUT_DIR / "predictor_eval.json").write_text(json.dumps(predictor_payload, indent=2), encoding="utf-8")

    # 2. Canonical 1h matrix: 5 models x 4 traces x 6 policies x N seeds
    slices = ["HA_SP", "HA_DP", "LA_DP", "LA_SP"]
    policies = ["On-Demand", "Varuna", "Bamboo", "Parcae-Proactive", "Parcae-Ideal", "Parcae-Reactive"]
    matrix_results: Dict[str, Dict[str, Dict[str, object]]] = {}
    slice_summaries = {}

    for s_name in slices:
        trace = get_trace_slice(args.trace_path, s_name)
        slice_summaries[s_name] = trace.summary()
        for m_key in ALL_MODEL_KEYS:
            model = build_model_spec(m_key)
            matrix_results.setdefault(m_key, {}).setdefault(s_name, {})
            for pol in policies:
                runs = []
                for sd in range(args.seeds):
                    res = run_policy(pol, model, trace, seed=sd, look_ahead=12)
                    errs = validate_macro_run(res, model, trace)
                    validator_errors += len(errs)
                    runs.append(res)
                matrix_results[m_key][s_name][pol] = _aggregate_runs(runs)

    macro_1h_payload = {
        "seeds": args.seeds,
        "total_runs": len(ALL_MODEL_KEYS) * len(slices) * len(policies) * args.seeds,
        "validator_errors": validator_errors,
        "slice_summaries": slice_summaries,
        "results": matrix_results,
    }
    (OUT_DIR / "macro_1h_summary.json").write_text(json.dumps(macro_1h_payload, indent=2), encoding="utf-8")

    # 3. Look-ahead ablation I in {1, 4, 8, 12, 14} on GPT-2 1.5B HA_DP (Fig 3.5)
    gpt2 = build_model_spec("gpt-1.5b")
    ha_dp = get_trace_slice(args.trace_path, "HA_DP")
    lookaheads = [1, 4, 8, 12, 14]
    ablation_res: Dict[str, Dict[str, object]] = {"Parcae-Proactive": {}, "Parcae-Ideal": {}}
    ablation_errs = 0
    for i_val in lookaheads:
        for pol in ["Parcae-Proactive", "Parcae-Ideal"]:
            runs = []
            for sd in range(min(10, args.seeds)):
                res = run_policy(pol, gpt2, ha_dp, seed=sd, look_ahead=i_val)
                ablation_errs += len(validate_macro_run(res, gpt2, ha_dp))
                runs.append(res)
            ablation_res[pol][str(i_val)] = _aggregate_runs(runs)

    (OUT_DIR / "macro_lookahead_ablation.json").write_text(
        json.dumps(
            {
                "model": "gpt-1.5b",
                "trace": "HA_DP",
                "look_aheads": lookaheads,
                "validator_errors": ablation_errs,
                "results": ablation_res,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 4. Preemption intensity sweep on synthetic IID traces (3, 6, 9, 15, 30 / hr) (Table 3.4, Fig 3.6)
    rates = [3, 6, 9, 15, 30]
    intensity_res: Dict[str, Dict[str, object]] = {}
    int_errs = 0
    for rate in rates:
        intensity_res[str(rate)] = {}
        for pol in ["Parcae-Reactive", "Parcae-Proactive", "Parcae-Ideal"]:
            runs = []
            for sd in range(args.intensity_seeds):
                syn_trace = generate_synthetic_trace("IID", num_minutes=120, seed=1000 + sd, events_per_hour=rate)
                res = run_policy(pol, gpt2, syn_trace, seed=sd, look_ahead=8)
                int_errs += len(validate_macro_run(res, gpt2, syn_trace))
                runs.append(res)
            intensity_res[str(rate)][pol] = _aggregate_runs(runs)

    (OUT_DIR / "macro_preemption_intensity.json").write_text(
        json.dumps(
            {
                "model": "gpt-1.5b",
                "seeds": args.intensity_seeds,
                "rates_per_hour": rates,
                "validator_errors": int_errs,
                "results": intensity_res,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Phase 2A complete. validator_errors={validator_errors + ablation_errs + int_errs}")


if __name__ == "__main__":
    main()
