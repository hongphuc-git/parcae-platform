"""Improvement 1: ParcaeGuard causal adaptive gate controller."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from simulator.models import ModelSpec
from simulator.optimizer import LiveputOptimizer, TransitionModel, adjust_parallel_configuration
from simulator.policies import MacroRunResult, _SHARED_PREDICTOR, _finalize_result, _get_shared_tm, _parcae_realized_migration
from simulator.predictor import StabilizedARIMAPredictor, forecast_to_intervals
from simulator.traces import SpotTrace


class CausalSkillGate:
    """Strictly causal 1-step EMA forecast skill tracker (Section 5.1 of the report)."""

    def __init__(self, alpha: float = 0.30, skill_threshold: float = 0.05, warmup: int = 8) -> None:
        self.alpha = alpha
        self.skill_threshold = skill_threshold
        self.warmup = warmup
        self.err_persist = 0.0
        self.err_arima = 0.0
        self.steps_seen = 0
        self.last_pred_arima: int | None = None
        self.last_pred_persist: int | None = None
        self.skill_history: List[float] = []
        self.proactive_flags: List[bool] = []

    def update_with_observation(self, observed_n: int) -> float:
        """Update EMA errors using strictly past predictions vs newly observed N_t."""
        if self.last_pred_arima is not None and self.last_pred_persist is not None:
            e_p = abs(observed_n - self.last_pred_persist)
            e_a = abs(observed_n - self.last_pred_arima)
            if self.steps_seen == 0:
                self.err_persist = float(e_p)
                self.err_arima = float(e_a)
            else:
                self.err_persist = self.alpha * e_p + (1.0 - self.alpha) * self.err_persist
                self.err_arima = self.alpha * e_a + (1.0 - self.alpha) * self.err_arima
            self.steps_seen += 1

        skill = (self.err_persist - self.err_arima) / max(0.25, self.err_persist)
        self.skill_history.append(float(skill))
        return float(skill)

    def record_predictions(self, pred_persist_1step: int, pred_arima_1step: int) -> None:
        self.last_pred_persist = int(pred_persist_1step)
        self.last_pred_arima = int(pred_arima_1step)

    def should_use_proactive(self, has_config: bool, current_skill: float) -> bool:
        allow = bool(has_config and self.steps_seen >= self.warmup and current_skill > self.skill_threshold)
        self.proactive_flags.append(allow)
        return allow


def simulate_parcae_guard(
    model: ModelSpec,
    trace: SpotTrace,
    look_ahead: int = 4,
    seed: int = 0,
    n_mc_sim: int = 80,
    reconfig_gain_threshold: float = 1.015,
) -> MacroRunResult:
    """ParcaeGuard: uses ARIMA proactive planning only when causal skill_t > 0.05,
    and suppresses low-value reactive switches below 1.015x gain."""
    rng = np.random.default_rng(seed)
    tm = _get_shared_tm(model, n_mc_sim)
    dp_opt = LiveputOptimizer(model, tm, interval_s=trace.interval_duration)
    predictor = _SHARED_PREDICTOR
    gate = CausalSkillGate(alpha=0.30, skill_threshold=0.05, warmup=8)

    dt = float(trace.interval_duration)
    total_units = 0.0
    alloc_s = eff_s = recfg_s = unutil_s = 0.0
    migrations = proactive_decisions = 0
    hist: List[float] = []
    strats: List[Tuple[int, int]] = []

    d = p = 0
    prev_n = trace.get_node_number(-1)
    remain_ms = 0.0

    for idx in range(trace.num_intervals):
        n_avail, n_add, n_rem = trace.get_interval(idx)

        # 1. Strictly causal skill update on realized n_avail (at start of interval idx)
        #    Note: before making decision for interval idx, we only observed up to idx-1 for proactive;
        #    for reactive fallback after n_avail is revealed, we evaluate whether switch pays off.
        if idx > 0:
            skill_t = gate.update_with_observation(prev_n)
        else:
            skill_t = 0.0

        # Prepare strictly causal predictions for next step(s) using history up to idx-1
        if idx > 0:
            past = trace.get_prev_node_history(idx - 1, length=12)
            pred_counts = predictor.predict(past, horizon=look_ahead)
            gate.record_predictions(pred_persist_1step=prev_n, pred_arima_1step=pred_counts[0])
        else:
            pred_counts = [n_avail] * look_ahead

        use_proactive = gate.should_use_proactive(has_config=(d > 0 and p > 0), current_skill=skill_t)

        if idx == 0:
            target_d, target_p = model.best_strategy(n_avail) or (0, 0)
        elif use_proactive:
            future = forecast_to_intervals(prev_n, pred_counts)
            (plan_d, plan_p), _, _ = dp_opt.solve(prev_n, d, p, remain_ms, future)
            target_d, target_p = adjust_parallel_configuration(n_avail, plan_d, plan_p, model)
            if (target_d, target_p) != (d, p) and n_add == 0 and n_rem == 0:
                proactive_decisions += 1
        else:
            # Reactive path with 1.015x hysteresis gate when existing config is still valid & intact
            best_cand = model.best_strategy(n_avail) or (0, 0)
            if d * p <= n_avail and n_rem == 0 and (d, p) in model.strategy_perf and best_cand != (d, p):
                keep_units = model.throughput_units(d, p) * dt
                est_mig_ms = tm._transition_cost_given_lost(d, p, [], best_cand[0], best_cand[1], n_add)
                if est_mig_ms >= float("inf"):
                    switch_units = 0.0
                else:
                    switch_units = model.throughput_units(best_cand[0], best_cand[1]) * max(0.0, dt - est_mig_ms / 1000.0)
                if switch_units > reconfig_gain_threshold * keep_units:
                    target_d, target_p = best_cand
                else:
                    target_d, target_p = (d, p)
            else:
                future = [(n_avail, n_add, n_rem)]
                (plan_d, plan_p), _, _ = dp_opt.solve(prev_n, d, p, remain_ms, future)
                target_d, target_p = adjust_parallel_configuration(n_avail, plan_d, plan_p, model)

        mig_ms, _ = _parcae_realized_migration(
            tm, model, rng, prev_n, d, p, n_in=n_add, n_out=n_rem,
            target_d=target_d, target_p=target_p, is_first=(idx == 0),
        )
        if mig_ms > 0:
            if remain_ms > 0:
                remain_ms += mig_ms + model.restart_cost_ms(target_d, target_p, "remove")
            else:
                remain_ms = mig_ms
            if idx > 0:
                migrations += 1

        d, p = target_d, target_p
        active_gpus = d * p

        used_ms = min(dt * 1000.0, remain_ms)
        work_s = max(0.0, dt - used_ms / 1000.0)
        remain_ms = max(0.0, remain_ms - dt * 1000.0)

        tput = model.throughput_units(d, p) if active_gpus > 0 else 0.0
        total_units += tput * work_s

        alloc_s += n_avail * dt
        eff_s += active_gpus * work_s
        recfg_s += n_avail * (used_ms / 1000.0)
        unutil_s += max(0.0, (n_avail - active_gpus) * work_s)

        hist.append(total_units)
        strats.append((d, p))
        prev_n = n_avail

    proactive_rate = (
        100.0 * sum(1 for f in gate.proactive_flags if f) / len(gate.proactive_flags)
        if gate.proactive_flags else 0.0
    )
    return _finalize_result(
        "ParcaeGuard", model, trace, seed, total_units,
        alloc_s, eff_s, 0.0, recfg_s, 0.0, unutil_s,
        migrations=migrations, rollbacks=0, history_units=hist, strategy_trace=strats,
        uses_ps=True, proactive_decisions=proactive_decisions,
        extra={
            "proactive_rate_pct": proactive_rate,
            "skill_history": gate.skill_history,
        },
    )
