"""Phase 3 Runner: Exp 1 (1F1B Analytical), Exp 2 (Gantt 120s), Exp 3 (DES vs Macro), & NVLink DES."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from parallel_des.des_validator import validate_single_step_des, validate_window_des
from parallel_des.engine import (
    simulate_single_step_1f1b,
    simulate_window_des,
)
from parallel_des.fault_injector import build_gantt_120s_schedule, trace_to_fault_events
from parallel_des.topology import FLAT_10G_TOPOLOGY, HIERARCHICAL_NVLINK_TOPOLOGY
from parallel_des.workload import WORKLOAD_SPECS
from simulator.models import build_model_spec
from simulator.policies import simulate_bamboo, simulate_ondemand, simulate_parcae, simulate_varuna
from simulator.traces import SpotTrace, get_trace_slice


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRACE = ROOT / "data" / "traces" / "p3trace.csv"
OUT_DIR = ROOT / "results" / "raw"


def run_exp1_bubble_scaling() -> Dict[str, object]:
    configs = [
        ("bert", 16, 2),
        ("bert", 8, 4),
        ("bert", 4, 8),
        ("bert", 2, 16),
        ("bert", 1, 16),
        ("gpt-1.5b", 5, 6),
        ("gpt-1.5b", 4, 8),
        ("gpt-1.5b", 2, 16),
        ("gpt-1.5b", 1, 32),
    ]
    rows = []
    errs = 0
    for m_key, dp, pp in configs:
        spec = WORKLOAD_SPECS[m_key]
        no_p2p = simulate_single_step_1f1b(spec, dp, pp, FLAT_10G_TOPOLOGY, enable_p2p=False)
        with_p2p = simulate_single_step_1f1b(spec, dp, pp, FLAT_10G_TOPOLOGY, enable_p2p=True)
        errs += len(validate_single_step_des(no_p2p))
        errs += len(validate_single_step_des(with_p2p))

        rel_err = abs(no_p2p.step_duration_s - no_p2p.analytical_no_p2p_s) / no_p2p.analytical_no_p2p_s
        tot_p2p = with_p2p.fwd_s + with_p2p.bwd_s + with_p2p.bubble_s + with_p2p.allreduce_s
        naive_p2p_boundary = 2 * (pp - 1) * FLAT_10G_TOPOLOGY.p2p_delay_s(spec.p2p_act_bytes, 0, 1, True)
        p2p_wave = with_p2p.step_duration_s - no_p2p.step_duration_s - naive_p2p_boundary

        rows.append(
            {
                "model": spec.display_name,
                "model_key": m_key,
                "dp": dp,
                "pp": pp,
                "micro_batches": no_p2p.num_micro_batches,
                "des_no_p2p_s": no_p2p.step_duration_s,
                "analytical_no_p2p_s": no_p2p.analytical_no_p2p_s,
                "rel_err": rel_err,
                "des_10g_p2p_s": with_p2p.step_duration_s,
                "p2p_wave_s": p2p_wave,
                "compute_pct": 100.0 * (with_p2p.fwd_s + with_p2p.bwd_s) / tot_p2p,
                "bubble_pct": 100.0 * with_p2p.bubble_s / tot_p2p,
                "allreduce_pct": 100.0 * with_p2p.allreduce_s / tot_p2p,
            }
        )
    return {"validator_errors": errs, "rows": rows}


def run_exp2_gantt_120s() -> Dict[str, object]:
    spec = WORKLOAD_SPECS["bert"]
    faults = build_gantt_120s_schedule()
    policies = ["Varuna", "Bamboo", "Parcae-Proactive"]
    out: Dict[str, object] = {}
    errs = 0

    for pol in policies:
        res = simulate_window_des(
            spec, policy=pol, duration_s=120.0, initial_gpus=8, fault_events=faults, topology=FLAT_10G_TOPOLOGY
        )
        errs += len(validate_window_des(res))
        out[pol] = {
            "committed_steps": res.committed_steps,
            "goodput_tok_per_s": res.goodput_tok_per_s,
            "breakdown_pct": res.breakdown_pct,
            "events": [
                {"gpu_id": e.gpu_id, "state": e.state, "start_s": round(e.start_s, 4), "end_s": round(e.end_s, 4)}
                for e in res.events
            ],
        }
    return {"model": "BERT-Large", "duration_s": 120.0, "initial_gpus": 8, "validator_errors": errs, "policies": out}


def run_exp3_and_hierarchical(trace_path: Path) -> tuple[Dict[str, object], Dict[str, object]]:
    slices_10min = {}
    for s_name in ["HA_DP", "LA_DP"]:
        full_slice = get_trace_slice(trace_path, s_name)
        sub_intervals = full_slice.intervals[:10]
        slices_10min[s_name] = SpotTrace(sub_intervals, name=f"{s_name}_10min")

    policies = ["On-Demand", "Varuna", "Bamboo", "Parcae-Proactive", "Parcae-Reactive"]
    vs_macro_rows = []
    hier_rows = []
    errs = 0

    for m_key in ["bert", "gpt-1.5b"]:
        spec = WORKLOAD_SPECS[m_key]
        m_macro = build_model_spec(m_key)
        for s_name, tr in slices_10min.items():
            faults = trace_to_fault_events(tr.intervals, interval_s=60.0)
            init_g = tr.intervals[0][0]
            for pol in policies:
                if pol == "On-Demand":
                    macro_r = simulate_ondemand(m_macro, tr, seed=0)
                    des_flat = simulate_window_des(spec, "On-Demand", 600.0, 32, [], FLAT_10G_TOPOLOGY)
                    des_hier = simulate_window_des(spec, "On-Demand", 600.0, 32, [], HIERARCHICAL_NVLINK_TOPOLOGY)
                elif pol == "Varuna":
                    macro_r = simulate_varuna(m_macro, tr, seed=0)
                    des_flat = simulate_window_des(spec, "Varuna", 600.0, init_g, faults, FLAT_10G_TOPOLOGY)
                    des_hier = simulate_window_des(spec, "Varuna", 600.0, init_g, faults, HIERARCHICAL_NVLINK_TOPOLOGY)
                elif pol == "Bamboo":
                    macro_r = simulate_bamboo(m_macro, tr, seed=0)
                    des_flat = simulate_window_des(spec, "Bamboo", 600.0, init_g, faults, FLAT_10G_TOPOLOGY)
                    des_hier = simulate_window_des(spec, "Bamboo", 600.0, init_g, faults, HIERARCHICAL_NVLINK_TOPOLOGY)
                elif pol == "Parcae-Proactive":
                    macro_r = simulate_parcae(m_macro, tr, mode="Proactive", look_ahead=4, seed=0)
                    des_flat = simulate_window_des(spec, "Parcae-Proactive", 600.0, init_g, faults, FLAT_10G_TOPOLOGY)
                    des_hier = simulate_window_des(spec, "Parcae-Proactive", 600.0, init_g, faults, HIERARCHICAL_NVLINK_TOPOLOGY)
                else:
                    macro_r = simulate_parcae(m_macro, tr, mode="Reactive", look_ahead=1, seed=0)
                    des_flat = simulate_window_des(spec, "Parcae-Reactive", 600.0, init_g, faults, FLAT_10G_TOPOLOGY)
                    des_hier = simulate_window_des(spec, "Parcae-Reactive", 600.0, init_g, faults, HIERARCHICAL_NVLINK_TOPOLOGY)

                errs += len(validate_window_des(des_flat))
                errs += len(validate_window_des(des_hier))

                diff_flat_pct = 100.0 * (des_flat.goodput_tok_per_s - macro_r.goodput) / macro_r.goodput if macro_r.goodput > 0 else 0.0
                diff_hier_pct = 100.0 * (des_hier.goodput_tok_per_s - macro_r.goodput) / macro_r.goodput if macro_r.goodput > 0 else 0.0

                vs_macro_rows.append(
                    {
                        "model": spec.display_name,
                        "trace": s_name,
                        "policy": pol,
                        "macro_tok_s": macro_r.goodput,
                        "des_flat_tok_s": des_flat.goodput_tok_per_s,
                        "diff_pct": diff_flat_pct,
                        "bubble_pct": des_flat.breakdown_pct.get("BUBBLE", 0.0),
                        "allreduce_pct": des_flat.breakdown_pct.get("ALLREDUCE", 0.0),
                    }
                )
                hier_rows.append(
                    {
                        "model": spec.display_name,
                        "trace": s_name,
                        "policy": pol,
                        "macro_tok_s": macro_r.goodput,
                        "des_flat_tok_s": des_flat.goodput_tok_per_s,
                        "des_flat_ar_pct": des_flat.breakdown_pct.get("ALLREDUCE", 0.0),
                        "des_hier_tok_s": des_hier.goodput_tok_per_s,
                        "des_hier_ar_pct": des_hier.breakdown_pct.get("ALLREDUCE", 0.0),
                        "diff_flat_pct": diff_flat_pct,
                        "diff_hier_pct": diff_hier_pct,
                    }
                )

    return (
        {"validator_errors": errs, "rows": vs_macro_rows},
        {"validator_errors": errs, "rows": hier_rows},
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exp1 = run_exp1_bubble_scaling()
    (OUT_DIR / "des_bubble_scaling.json").write_text(json.dumps(exp1, indent=2), encoding="utf-8")

    exp2 = run_exp2_gantt_120s()
    (OUT_DIR / "des_gantt_120s.json").write_text(json.dumps(exp2, indent=2), encoding="utf-8")

    exp3, hier = run_exp3_and_hierarchical(DEFAULT_TRACE)
    (OUT_DIR / "des_vs_macro.json").write_text(json.dumps(exp3, indent=2), encoding="utf-8")
    (OUT_DIR / "des_hierarchical_topology.json").write_text(json.dumps(hier, indent=2), encoding="utf-8")

    total_errs = exp1["validator_errors"] + exp2["validator_errors"] + exp3["validator_errors"]
    print(f"Phase 3 DES complete. validator_errors={total_errs}")


if __name__ == "__main__":
    main()
