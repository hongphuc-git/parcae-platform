"""Physical invariant validator for Macro Simulator runs (Table 2.3 & 6.1)."""

from __future__ import annotations

import math
from typing import List

from simulator.models import ModelSpec
from simulator.policies import MacroRunResult
from simulator.traces import SpotTrace


def validate_macro_run(result: MacroRunResult, model: ModelSpec, trace: SpotTrace) -> List[str]:
    """Validate physical invariants: D*P<=N, P>=P_min, GPU-seconds conservation <= 1e-4."""
    errors: List[str] = []

    for val_name, val in [
        ("total_units", result.total_units),
        ("goodput", result.goodput),
        ("cost_usd", result.cost_usd),
        ("allocated_gpu_seconds", result.allocated_gpu_seconds),
    ]:
        if not math.isfinite(val):
            errors.append(f"{val_name} is not finite: {val}")

    # Strategy placement invariants per interval
    for idx, (d, p) in enumerate(result.strategy_trace):
        n_avail = 32 if result.policy == "On-Demand" else trace.get_interval(idx)[0]
        if d > 0:
            if d * p > n_avail:
                errors.append(f"interval {idx}: D*P={d*p} > N={n_avail}")
            if p < model.min_pp:
                errors.append(f"interval {idx}: P={p} < P_min={model.min_pp}")

    # GPU-seconds conservation: |sum(states) - T_alloc| <= 1e-4
    total_states = (
        result.effective_comp_s
        + result.redundant_comp_s
        + result.reconfig_s
        + result.checkpoint_s
        + result.unutilized_s
    )
    diff = abs(total_states - result.allocated_gpu_seconds)
    if diff > 1e-4:
        errors.append(f"GPU-seconds conservation violation: diff={diff:.6e}")

    # Physical consistency: cannot produce throughput with zero effective GPU compute time
    if result.total_units > 1e-9 and result.effective_comp_s <= 1e-9:
        errors.append(
            f"Non-zero output ({result.total_units:.2f}) with zero effective GPU-seconds ({result.effective_comp_s:.2f})"
        )

    return errors
