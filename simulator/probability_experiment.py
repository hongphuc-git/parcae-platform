"""Reproducible per-GPU preemption scenarios for the macro simulator."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from simulator.models import ALL_MODEL_KEYS, build_model_spec
from simulator.run_experiments import run_policy
from simulator.traces import SpotTrace
from simulator.validator import validate_macro_run

POLICIES = ('Varuna', 'Bamboo', 'Parcae-Reactive', 'Parcae-Proactive')


def probability_trace(minutes: int, capacity: int, p_loss: float, p_return: float, seed: int) -> SpotTrace:
    """Start full. Each later minute, independently draw losses and returns.

    Victims are slots in the previous interval (not physical GPU serial numbers).
    Only GPUs already absent at the start of a minute can return in that minute.
    """
    if minutes < 1 or not 1 <= capacity <= 32 or seed < 0:
        raise ValueError('Expected minutes >= 1, capacity in [1,32], seed >= 0')
    if not 0 <= p_loss <= 1 or not 0 <= p_return <= 1:
        raise ValueError('Probabilities must be in [0,1]')
    rng = np.random.default_rng(seed)
    available = capacity
    intervals = [[available, available, 0]]
    victims = [()]
    for _ in range(1, minutes):
        lost = tuple(map(int, np.flatnonzero(rng.random(available) < p_loss)))
        added = int(rng.binomial(capacity - available, p_return))
        available += added - len(lost)
        intervals.append([available, added, len(lost)])
        victims.append(lost)
    return SpotTrace(intervals, name=f'probability_seed_{seed}', victims=tuple(victims))


def run_scenario(model_key: str, minutes: int, capacity: int, p_loss: float, p_return: float, seed: int) -> dict:
    trace = probability_trace(minutes, capacity, p_loss, p_return, seed)
    model = build_model_spec(model_key)
    results = compare_policies(model_key, trace, seed)
    return dict(source='synthetic_probability', model=model_key, unit=model.unit_label,
                parameters=dict(minutes=minutes, capacity=capacity, p_loss=p_loss, p_return=p_return, seed=seed),
                summary=trace.summary(),
                timeline=[dict(minute=i, gpus=n, added=a if i else 0, removed=k, victims=trace.victims[i])
                          for i, (n, a, k) in enumerate(trace.intervals)], results=results)


def compare_policies(model_key: str, trace: SpotTrace, seed: int) -> list[dict]:
    model = build_model_spec(model_key)
    results = []
    for policy in POLICIES:
        r = run_policy(policy, model, trace, seed)
        violations = validate_macro_run(r, model, trace)
        if violations:
            raise ValueError(f'{policy}: {violations}')
        results.append(dict(policy=policy, goodput=r.goodput, total_units=r.total_units,
                            cost_usd=r.cost_usd, cost_per_1m=r.cost_per_1m_units if r.total_units > 0 else None,
                            migrations=r.migrations, rollbacks=r.rollbacks,
                            configuration=r.strategy_trace, cumulative_units=r.history_units,
                            gpu_seconds=r.allocated_gpu_seconds, duration_s=r.total_time_s,
                            minute_math=r.extra.get("minute_math", [])))
    return results


def single_preemption_trace(count: int, seed: int = 42) -> SpotTrace:
    """Five-minute demo: start full, lose exactly count GPUs at the second minute."""
    if not 0 <= count <= 32:
        raise ValueError('Expected 0 to 32 preempted GPUs')
    # Fixed priority order makes the victim set grow monotonically with the slider.
    order = np.random.default_rng(seed).permutation(32)
    lost = tuple(sorted(map(int, order[:count])))
    left = 32 - count
    return SpotTrace([[32, 32, 0], [left, 0, count], *([[left, 0, 0]] * 3)],
                     name='dashboard_single_preemption', victims=((), lost, (), (), ()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=ALL_MODEL_KEYS, default='gpt-1.5b')
    parser.add_argument('--minutes', type=int, default=60)
    parser.add_argument('--gpus', type=int, default=32)
    parser.add_argument('--p-loss', type=float, default=0.03)
    parser.add_argument('--p-return', type=float, default=0.20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path)
    a = parser.parse_args()
    try:
        out = run_scenario(a.model, a.minutes, a.gpus, a.p_loss, a.p_return, a.seed)
    except ValueError as e:
        parser.error(str(e))
    payload = json.dumps(out, indent=2, allow_nan=False)
    if a.output:
        a.output.write_text(payload + '\n', encoding='utf-8')
    else:
        print(payload)


if __name__ == '__main__':
    main()
