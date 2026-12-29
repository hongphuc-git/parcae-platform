"""Scheduling policies (On-Demand, Varuna, Bamboo, Parcae Reactive/Proactive/Ideal)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from simulator.models import (
    INF,
    ONDEMAND_GPU_PRICE_PER_HR,
    PARCAE_PS_CPU_PRICE_PER_HR,
    SPOT_GPU_PRICE_PER_HR,
    ModelSpec,
    p2p_cost_ms,
)
from simulator.optimizer import (
    LiveputOptimizer,
    TransitionModel,
    adjust_parallel_configuration,
)
from simulator.predictor import StabilizedARIMAPredictor, forecast_to_intervals
from simulator.traces import SpotTrace


@dataclass
class MacroRunResult:
    policy: str
    model_name: str
    trace_name: str
    seed: int
    unit_label: str
    total_units: float
    total_time_s: float
    goodput: float
    cost_usd: float
    cost_per_1m_units: float
    allocated_gpu_seconds: float
    effective_comp_s: float
    redundant_comp_s: float
    reconfig_s: float
    checkpoint_s: float
    unutilized_s: float
    migrations: int
    rollbacks: int
    proactive_decisions: int = 0
    history_units: List[float] = field(default_factory=list)
    strategy_trace: List[Tuple[int, int]] = field(default_factory=list)
    extra: Dict[str, object] = field(default_factory=dict)

    @property
    def effective_gpu_pct(self) -> float:
        if self.allocated_gpu_seconds <= 0:
            return 0.0
        return 100.0 * self.effective_comp_s / self.allocated_gpu_seconds


def _sample_lost_active(
    rng: np.random.Generator,
    prev_n: int,
    n_remove: int,
    d: int,
    p: int,
    victims: tuple[int, ...] | None = None,
) -> Tuple[np.ndarray, int]:
    """Sample preempted GPU indices and count how many active GPUs (< D*P) were lost."""
    if prev_n <= 0 or n_remove <= 0:
        return np.array([], dtype=int), 0
    k = min(n_remove, prev_n)
    lost = rng.choice(prev_n, size=k, replace=False) if victims is None else np.asarray(victims, dtype=int)
    active_lost = int(sum(1 for idx in lost if int(idx) < d * p))
    return lost, active_lost


def _finalize_result(
    policy: str,
    model: ModelSpec,
    trace: SpotTrace,
    seed: int,
    total_units: float,
    alloc_gpu_s: float,
    eff_s: float,
    red_s: float,
    recfg_s: float,
    ckpt_s: float,
    unutil_s: float,
    migrations: int,
    rollbacks: int,
    history_units: List[float],
    strategy_trace: List[Tuple[int, int]],
    is_ondemand: bool = False,
    uses_ps: bool = True,
    proactive_decisions: int = 0,
    extra: Optional[Dict[str, object]] = None,
) -> MacroRunResult:
    total_time_s = trace.num_intervals * float(trace.interval_duration)
    goodput = total_units / total_time_s if total_time_s > 0 else 0.0
    gpu_hours = alloc_gpu_s / 3600.0
    if is_ondemand:
        cost_usd = gpu_hours * ONDEMAND_GPU_PRICE_PER_HR
    else:
        cost_usd = gpu_hours * SPOT_GPU_PRICE_PER_HR
        if uses_ps:
            cost_usd += (total_time_s / 3600.0) * PARCAE_PS_CPU_PRICE_PER_HR
    cost_per_1m = (cost_usd / (total_units / 1e6)) if total_units > 0 else INF

    return MacroRunResult(
        policy=policy,
        model_name=model.name,
        trace_name=trace.name,
        seed=seed,
        unit_label=model.unit_label,
        total_units=float(total_units),
        total_time_s=float(total_time_s),
        goodput=float(goodput),
        cost_usd=float(cost_usd),
        cost_per_1m_units=float(cost_per_1m),
        allocated_gpu_seconds=float(alloc_gpu_s),
        effective_comp_s=float(eff_s),
        redundant_comp_s=float(red_s),
        reconfig_s=float(recfg_s),
        checkpoint_s=float(ckpt_s),
        unutilized_s=float(unutil_s),
        migrations=migrations,
        rollbacks=rollbacks,
        proactive_decisions=proactive_decisions,
        history_units=history_units,
        strategy_trace=strategy_trace,
        extra=extra or {},
    )


def simulate_ondemand(model: ModelSpec, trace: SpotTrace, seed: int = 0) -> MacroRunResult:
    """Fixed 32-GPU On-Demand baseline."""
    n_fixed = 32
    d, p = model.best_strategy(n_fixed) or (1, model.min_pp)
    tput = model.throughput_units(d, p)
    dt = float(trace.interval_duration)
    active_gpus = d * p

    total_units = 0.0
    alloc_s = eff_s = unutil_s = 0.0
    hist: List[float] = []
    strats: List[Tuple[int, int]] = []
    for _ in range(trace.num_intervals):
        total_units += tput * dt
        alloc_s += n_fixed * dt
        eff_s += active_gpus * dt
        unutil_s += (n_fixed - active_gpus) * dt
        hist.append(total_units)
        strats.append((d, p))

    return _finalize_result(
        "On-Demand", model, trace, seed, total_units,
        alloc_s, eff_s, 0.0, 0.0, 0.0, unutil_s,
        migrations=0, rollbacks=0, history_units=hist, strategy_trace=strats,
        is_ondemand=True, uses_ps=False,
    )


def simulate_varuna(
    model: ModelSpec,
    trace: SpotTrace,
    seed: int = 0,
    ckpt_cadence_s: float = 60.0,
    s3_load_s: float = 14.0,
) -> MacroRunResult:
    """Varuna reactive S3 checkpoint-restart policy (with Chapter 6 Bugfix #3)."""
    rng = np.random.default_rng(seed)
    dt = float(trace.interval_duration)
    total_units = 0.0
    alloc_s = eff_s = recfg_s = ckpt_s = unutil_s = 0.0
    migrations = rollbacks = 0
    hist: List[float] = []
    strats: List[Tuple[int, int]] = []

    d = p = 0
    prev_n = 0
    remain_ms = 0.0
    since_ckpt_s = 0.0

    for idx in range(trace.num_intervals):
        n_avail, n_add, n_rem = trace.get_interval(idx)
        _, active_lost = _sample_lost_active(rng, prev_n, n_rem, d, p, trace.victims[idx] if trace.victims is not None else None)

        # Bugfix #3: Only trigger rollback when an active GPU (idx < D*P) is lost,
        # or reconfigure when cluster grows and best strategy improves.
        new_best = model.best_strategy(n_avail) or (0, 0)
        need_recfg = (idx == 0) or (active_lost > 0) or (n_add > 0 and new_best != (d, p))

        if need_recfg and new_best != (0, 0):
            nd, np_ = new_best
            op = "add" if (idx == 0 or (n_add > 0 and active_lost == 0)) else "remove"
            cost_ms = model.restart_cost_ms(nd, np_, op_type=op)
            if idx > 0 and active_lost > 0:
                # Rollback lost progress since last checkpoint + S3 load + save overhead
                rollback_lost_s = min(since_ckpt_s, ckpt_cadence_s * 0.5)
                ckpt_overhead_ms = s3_load_s * 1000.0 + rollback_lost_s * 1000.0
                rollbacks += 1
                since_ckpt_s = 0.0
            elif idx > 0:
                ckpt_overhead_ms = s3_load_s * 1000.0
            else:
                ckpt_overhead_ms = 0.0

            if remain_ms > 0:
                remain_ms += cost_ms + ckpt_overhead_ms
            else:
                remain_ms = cost_ms + ckpt_overhead_ms
            if idx > 0:
                migrations += 1
            d, p = nd, np_
        elif new_best == (0, 0):
            d, p = (0, 0)

        active_gpus = d * p
        used_ms = min(dt * 1000.0, remain_ms)
        work_s = max(0.0, dt - used_ms / 1000.0)
        remain_ms = max(0.0, remain_ms - dt * 1000.0)

        # Periodic S3 checkpoint overhead during healthy execution (~4% when cadence=60s)
        ckpt_save_s = work_s * min(0.12, 2.5 / max(10.0, ckpt_cadence_s))
        effective_work_s = max(0.0, work_s - ckpt_save_s)
        since_ckpt_s = (since_ckpt_s + effective_work_s) % ckpt_cadence_s

        tput = model.throughput_units(d, p) if active_gpus > 0 else 0.0
        total_units += tput * effective_work_s

        alloc_s += n_avail * dt
        eff_s += active_gpus * effective_work_s
        ckpt_s += active_gpus * ckpt_save_s + (n_avail * (used_ms / 1000.0) if active_lost > 0 else 0.0)
        recfg_s += n_avail * (used_ms / 1000.0) if active_lost == 0 else 0.0
        unutil_s += max(0.0, (n_avail - active_gpus) * work_s)

        hist.append(total_units)
        strats.append((d, p))
        prev_n = n_avail

    return _finalize_result(
        "Varuna", model, trace, seed, total_units,
        alloc_s, eff_s, 0.0, recfg_s, ckpt_s, unutil_s,
        migrations=migrations, rollbacks=rollbacks, history_units=hist, strategy_trace=strats,
        uses_ps=False,
    )


def simulate_bamboo(
    model: ModelSpec,
    trace: SpotTrace,
    seed: int = 0,
    redundant_overhead: Optional[float] = None,
) -> MacroRunResult:
    """Bamboo redundant-computation policy (with Chapter 6 Bugfix #3 & #4)."""
    rng = np.random.default_rng(seed)
    dt = float(trace.interval_duration)
    overhead = model.bamboo_redundant_overhead if redundant_overhead is None else float(redundant_overhead)
    p_fixed = model.bamboo_default_pp

    total_units = 0.0
    alloc_s = eff_s = red_s = recfg_s = ckpt_s = unutil_s = 0.0
    migrations = rollbacks = 0
    hist: List[float] = []
    strats: List[Tuple[int, int]] = []

    d = 0
    prev_n = 0
    remain_ms = 0.0

    for idx in range(trace.num_intervals):
        n_avail, n_add, n_rem = trace.get_interval(idx)
        lost, _ = _sample_lost_active(rng, prev_n, n_rem, d, p_fixed, trace.victims[idx] if trace.victims is not None else None)

        # Bugfix #3: Bamboo fails only if N < P_fixed OR 2 adjacent stages in same pipeline fail
        adjacent_fail = False
        if d > 0 and len(lost) >= 2:
            lost_set = {int(x) for x in lost if int(x) < d * p_fixed}
            for branch in range(d):
                base = branch * p_fixed
                for s in range(p_fixed - 1):
                    if (base + s) in lost_set and (base + s + 1) in lost_set:
                        adjacent_fail = True
                        break
                if adjacent_fail:
                    break

        # Also check if enough GPUs remain for fixed P_fixed
        if n_avail < p_fixed:
            # Bamboo stalls completely when N < P_fixed (e.g., GPT-3 6.7B in LA_SP)
            d = 0
            alloc_s += n_avail * dt
            unutil_s += n_avail * dt
            hist.append(total_units)
            strats.append((0, p_fixed))
            prev_n = n_avail
            continue

        # Select D with fixed P_fixed (or nearest measured P at same D if P_fixed is unprofiled, e.g. GPT-3 P=23)
        valid_for_p = [
            dp for (dp, pp) in model.strategy_perf
            if pp == p_fixed and dp * pp <= n_avail and dp not in model.ignore_dp
        ]
        if valid_for_p:
            nd = max(valid_for_p)
            np_ = p_fixed
        else:
            max_d_fixed = n_avail // p_fixed
            cand_d = [dp for dp in range(max_d_fixed, 0, -1) if dp not in model.ignore_dp]
            if cand_d:
                nd = cand_d[0]
                np_ = p_fixed
            else:
                nd, np_ = (0, p_fixed)

        if idx == 0 or adjacent_fail or (nd != d and (n_add > 0 or len(lost) > 0)):
            if nd > 0:
                op = "add" if (idx == 0 or n_add > 0) else "remove"
                cost_ms = model.restart_cost_ms(nd, min(np_, max(model.model_build_cost_ms.keys())), op_type=op)
                if adjacent_fail:
                    rollbacks += 1
                    cost_ms += 14000.0
                if remain_ms > 0:
                    remain_ms += cost_ms
                else:
                    remain_ms = cost_ms
                if idx > 0:
                    migrations += 1
            d = nd
        else:
            np_ = p_fixed

        active_gpus = d * np_ if d > 0 else 0
        used_ms = min(dt * 1000.0, remain_ms)
        work_s = max(0.0, dt - used_ms / 1000.0)
        remain_ms = max(0.0, remain_ms - dt * 1000.0)

        # Effective vs redundant computation split (Bugfix #4: 15-22% default overhead)
        eff_frac = 1.0 - overhead
        eff_work_s = work_s * eff_frac
        red_work_s = work_s * overhead

        if d <= 0:
            base_tput = 0.0
        elif (d, np_) in model.strategy_perf:
            base_tput = model.throughput_units(d, np_)
        else:
            # Closest profiled P at the same data-parallel width D (e.g. GPT-3 D=1 uses (1,16) proxy for (1,23))
            same_d = [(dp, pp) for (dp, pp) in model.strategy_perf if dp == d]
            if same_d:
                proxy = min(same_d, key=lambda x: abs(x[1] - np_))
                base_tput = model.throughput_units(*proxy)
            else:
                base_tput = 0.0
        total_units += base_tput * eff_work_s

        alloc_s += n_avail * dt
        eff_s += active_gpus * eff_work_s
        red_s += active_gpus * red_work_s
        recfg_s += n_avail * (used_ms / 1000.0)
        unutil_s += max(0.0, (n_avail - active_gpus) * work_s)

        hist.append(total_units)
        strats.append((d, np_))
        prev_n = n_avail

    return _finalize_result(
        "Bamboo", model, trace, seed, total_units,
        alloc_s, eff_s, red_s, recfg_s, ckpt_s, unutil_s,
        migrations=migrations, rollbacks=rollbacks, history_units=hist, strategy_trace=strats,
        uses_ps=False,
    )


def _parcae_realized_migration(
    tm: TransitionModel,
    model: ModelSpec,
    rng: np.random.Generator,
    prev_n: int,
    prev_d: int,
    prev_p: int,
    n_in: int,
    n_out: int,
    target_d: int,
    target_p: int,
    is_first: bool,
    victims: tuple[int, ...] | None = None,
) -> Tuple[float, bool]:
    """Simulate realized 3-level migration cost (ms) on concrete preempted GPUs."""
    if is_first or prev_d == 0 or prev_p == 0:
        _, part_params = tm._get_parts(target_p)
        bcast = max(p2p_cost_ms(model.stage_model_state_bytes(sp)) for sp in part_params)
        return model.restart_cost_ms(target_d, target_p, "add") + bcast, False

    lost, active_lost = _sample_lost_active(rng, prev_n, n_out, prev_d, prev_p, victims)
    if active_lost == 0 and target_d == prev_d and target_p == prev_p:
        return 0.0, False

    c = tm._transition_cost_given_lost(prev_d, prev_p, lost, target_d, target_p, n_in)
    if c < INF:
        return c, False

    # Fallback via ParcaePS CPU parameter server (no rollback of committed steps, higher rebuild cost)
    _, part_params = tm._get_parts(target_p)
    ps_fetch_ms = max(p2p_cost_ms(model.stage_model_state_bytes(sp)) for sp in part_params) * 1.25
    return model.restart_cost_ms(target_d, target_p, "remove") + ps_fetch_ms, True


_SHARED_PREDICTOR = StabilizedARIMAPredictor()
_SHARED_TM_CACHE: Dict[Tuple[str, int], TransitionModel] = {}


def _get_shared_tm(model: ModelSpec, n_mc_sim: int) -> TransitionModel:
    key = (model.name, n_mc_sim)
    if key not in _SHARED_TM_CACHE:
        _SHARED_TM_CACHE[key] = TransitionModel(model, n_sim=n_mc_sim, seed=101)
    return _SHARED_TM_CACHE[key]


def simulate_parcae(
    model: ModelSpec,
    trace: SpotTrace,
    mode: str = "Proactive",  # "Reactive", "Proactive", "Ideal"
    look_ahead: int = 12,
    seed: int = 0,
    n_mc_sim: int = 80,
) -> MacroRunResult:
    """Parcae scheduler (Reactive / Proactive ARIMA / Ideal Oracle) with Chapter 6 Bugfixes #1-#2."""
    rng = np.random.default_rng(seed)
    tm = _get_shared_tm(model, n_mc_sim)
    dp_opt = LiveputOptimizer(model, tm, interval_s=trace.interval_duration)
    predictor = _SHARED_PREDICTOR

    dt = float(trace.interval_duration)
    total_units = 0.0
    alloc_s = eff_s = recfg_s = unutil_s = 0.0
    migrations = rollbacks = proactive_decisions = 0
    hist: List[float] = []
    strats: List[Tuple[int, int]] = []

    d = p = 0
    prev_n = trace.get_node_number(-1)
    remain_ms = 0.0
    minute_math = []

    for idx in range(trace.num_intervals):
        n_avail, n_add, n_rem = trace.get_interval(idx)

        if mode == "Ideal":
            future = trace.get_future_truth(idx, look_ahead=look_ahead)
            (plan_d, plan_p), _, _ = dp_opt.solve(prev_n, d, p, remain_ms, future)
        elif mode == "Proactive":
            if idx == 0:
                future = [(n_avail, n_add, n_rem)] + [(n_avail, 0, 0)] * max(0, look_ahead - 1)
            else:
                past = trace.get_prev_node_history(idx - 1, length=max(12, look_ahead))
                pred_counts = predictor.predict(past, horizon=look_ahead)
                future = forecast_to_intervals(prev_n, pred_counts)
            (plan_d, plan_p), _, _ = dp_opt.solve(prev_n, d, p, remain_ms, future)
            if (plan_d, plan_p) != (d, p) and idx > 0 and n_add == 0 and n_rem == 0:
                proactive_decisions += 1
        elif mode == "Reactive":
            # Reactive: optimize only over current known interval (look_ahead=1 with real n_avail)
            if idx == 0:
                plan_d, plan_p = model.best_strategy(n_avail) or (0, 0)
            else:
                future = [(n_avail, n_add, n_rem)]
                (plan_d, plan_p), _, _ = dp_opt.solve(prev_n, d, p, remain_ms, future)
        else:
            raise ValueError(f"Unknown Parcae mode: {mode}")

        # Bugfix #1: Adjust only when needed without harmful forced D expansion
        target_d, target_p = adjust_parallel_configuration(n_avail, plan_d, plan_p, model)

        mig_ms, used_ps = _parcae_realized_migration(
            tm, model, rng, prev_n, d, p, n_in=n_add, n_out=n_rem,
            target_d=target_d, target_p=target_p, is_first=(idx == 0),
            victims=trace.victims[idx] if trace.victims is not None else None,
        )
        if mig_ms > 0:
            if remain_ms > 0:
                remain_ms += mig_ms + model.restart_cost_ms(target_d, target_p, "remove")
            else:
                remain_ms = mig_ms
            if idx > 0:
                migrations += 1
        if used_ps:
            # Track ParcaePS fallback count without rolling back committed steps
            pass

        d, p = target_d, target_p
        active_gpus = d * p

        used_ms = min(dt * 1000.0, remain_ms)
        work_s = max(0.0, dt - used_ms / 1000.0)
        remain_ms = max(0.0, remain_ms - dt * 1000.0)

        tput = model.throughput_units(d, p) if active_gpus > 0 else 0.0
        total_units += tput * work_s
        minute_math.append(dict(d=d, p=p, throughput=tput,
                                downtime_s=used_ms / 1000.0, work_s=work_s, units=tput * work_s))

        alloc_s += n_avail * dt
        eff_s += active_gpus * work_s
        recfg_s += n_avail * (used_ms / 1000.0)
        unutil_s += max(0.0, (n_avail - active_gpus) * work_s)

        hist.append(total_units)
        strats.append((d, p))
        prev_n = n_avail

    label = f"Parcae-{mode}"
    return _finalize_result(
        label, model, trace, seed, total_units,
        alloc_s, eff_s, 0.0, recfg_s, 0.0, unutil_s,
        migrations=migrations, rollbacks=rollbacks, history_units=hist, strategy_trace=strats,
        uses_ps=True, proactive_decisions=proactive_decisions, extra={"minute_math": minute_math},
    )
