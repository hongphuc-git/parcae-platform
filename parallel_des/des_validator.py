"""Invariant validator for SimPy DES simulations (Table 2.3 & 6.1)."""

from __future__ import annotations

from typing import Dict, List

from parallel_des.engine import GPUEvent, SingleStepResult, WindowDESResult


def validate_single_step_des(res: SingleStepResult) -> List[str]:
    errors: List[str] = []

    # 1. Check non-overlapping intervals per GPU and GPU-seconds conservation
    by_gpu: Dict[int, List[GPUEvent]] = {}
    for ev in res.events:
        by_gpu.setdefault(ev.gpu_id, []).append(ev)

    expected_gpus = res.dp * res.pp
    if len(by_gpu) != expected_gpus:
        errors.append(f"Expected {expected_gpus} GPUs, found {len(by_gpu)}")

    total_dur = 0.0
    for gid, evs in by_gpu.items():
        evs_sorted = sorted(evs, key=lambda e: (e.start_s, e.end_s))
        for i in range(len(evs_sorted) - 1):
            if evs_sorted[i].end_s > evs_sorted[i + 1].start_s + 1e-9:
                errors.append(
                    f"GPU {gid} overlapping events: {evs_sorted[i]} vs {evs_sorted[i + 1]}"
                )
        gpu_dur = sum(e.duration_s for e in evs_sorted)
        total_dur += gpu_dur
        if abs(gpu_dur - res.step_duration_s) > 1e-6:
            errors.append(f"GPU {gid} total={gpu_dur:.6f} != step_duration={res.step_duration_s:.6f}")

    # 2. Check 1F1B memory bound: in_flight_activations(s) <= P - s
    for s, max_act in enumerate(res.max_in_flight_by_stage):
        limit = res.pp - s
        if max_act > limit:
            errors.append(f"Stage {s} 1F1B activation count {max_act} > P - s = {limit}")

    # 3. Check total conservation
    expected_alloc = expected_gpus * res.step_duration_s
    if abs(total_dur - expected_alloc) > 1e-2:
        errors.append(f"Conservation mismatch: {total_dur} != {expected_alloc}")

    return errors


def validate_window_des(res: WindowDESResult) -> List[str]:
    errors: List[str] = []
    by_gpu: Dict[int, List[GPUEvent]] = {}
    for ev in res.events:
        if ev.end_s < ev.start_s - 1e-9:
            errors.append(f"Negative event duration on GPU {ev.gpu_id}: {ev}")
        by_gpu.setdefault(ev.gpu_id, []).append(ev)

    for gid, evs in by_gpu.items():
        evs_sorted = sorted(evs, key=lambda e: (e.start_s, e.end_s))
        for i in range(len(evs_sorted) - 1):
            if evs_sorted[i].end_s > evs_sorted[i + 1].start_s + 1e-6:
                errors.append(
                    f"GPU {gid} overlap: {evs_sorted[i]} vs {evs_sorted[i + 1]}"
                )

    total_recorded = sum(res.breakdown_s.values())
    diff = abs(total_recorded - res.total_allocated_gpu_s)
    if diff > 1e-2:
        errors.append(
            f"DES GPU-seconds conservation diff={diff:.6f} > 1e-2 "
            f"(recorded={total_recorded:.4f}, alloc={res.total_allocated_gpu_s:.4f})"
        )
    return errors
