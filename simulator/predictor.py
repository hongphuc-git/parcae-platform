"""Time-series predictors for Spot GPU availability (ARIMA(1,1,0) and baselines)."""

from __future__ import annotations

import warnings
from typing import Dict, List, Sequence

import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")


def remove_outlier(arr: List[float], size: int = 1) -> List[float]:
    out = list(arr)
    if len(out) <= 2:
        return out
    for i in range(len(out) - 1 - size):
        if out[i] == out[i + 1 + size] and all(out[i] != out[i + j] for j in range(1, size + 1)):
            for j in range(1, size + 1):
                out[i + j] = out[i]
    return out


def remove_outlier_all(arr: Sequence[float], size: int = 3) -> List[float]:
    out = list(arr)
    for x in range(size, 0, -1):
        out = remove_outlier(out, size=x)
    return out


def handle_turnpoint(arr: Sequence[float]) -> List[float]:
    out = list(arr)
    if not out:
        return out
    l_val, r_val = out[0], out[-1]
    min_v, max_v = min(out), max(out)
    if min_v < min(l_val, r_val):
        pos = max(i for i, v in enumerate(out) if v == min_v)
        for i in range(pos):
            out[i] = min_v
    elif max_v > max(l_val, r_val):
        pos = max(i for i, v in enumerate(out) if v == max_v)
        for i in range(pos):
            out[i] = max_v
    return out


def _is_monotone(arr: Sequence[float], ascend: bool = True) -> bool:
    for i in range(len(arr) - 1):
        if ascend and arr[i] > arr[i + 1]:
            return False
        if not ascend and arr[i] < arr[i + 1]:
            return False
    return True


class BasePredictor:
    name: str = "base"

    def predict(self, past_history: Sequence[int], horizon: int) -> List[int]:
        raise NotImplementedError


class CurrentAvailablePredictor(BasePredictor):
    name = "CurrentAvailable"

    def predict(self, past_history: Sequence[int], horizon: int) -> List[int]:
        last = int(past_history[-1]) if past_history else 0
        return [last] * horizon


class MovingAveragePredictor(BasePredictor):
    name = "MovingAverage"

    def __init__(self, window: int = 6) -> None:
        self.window = window

    def predict(self, past_history: Sequence[int], horizon: int) -> List[int]:
        if not past_history:
            return [0] * horizon
        val = int(round(float(np.mean(past_history[-self.window :]))))
        val = max(0, min(32, val))
        return [val] * horizon


class ExponentialSmoothingPredictor(BasePredictor):
    name = "ExponentialSmoothing"

    def predict(self, past_history: Sequence[int], horizon: int) -> List[int]:
        if len(past_history) < 4 or np.std(past_history) == 0:
            last = int(past_history[-1]) if past_history else 0
            return [last] * horizon
        try:
            fit = ExponentialSmoothing(
                np.asarray(past_history, dtype=float),
                damped_trend=True,
                trend="add",
                initialization_method="estimated",
            ).fit(optimized=True)
            fc = fit.forecast(horizon)
            return [max(0, min(32, int(round(float(x))))) for x in fc]
        except Exception:
            last = int(past_history[-1])
            return [last] * horizon


class StabilizedARIMAPredictor(BasePredictor):
    """ARIMA(1,1,0) with stabilization clamping as used by Parcae."""

    name = "ARIMA"

    def __init__(
        self,
        lower_bound: int = 8,
        upper_bound: int = 32,
        in_grow_bound: int = 3,
        out_grow_bound: int = 3,
    ) -> None:
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.in_grow_bound = in_grow_bound
        self.out_grow_bound = out_grow_bound
        self._cache: Dict[tuple, List[int]] = {}

    def predict(self, past_history: Sequence[int], horizon: int) -> List[int]:
        if not past_history:
            return [0] * horizon
        cache_key = (tuple(int(x) for x in past_history), horizon)
        if cache_key in self._cache:
            return list(self._cache[cache_key])
        raw_last = int(past_history[-1])
        if len(past_history) < 5 or np.std(past_history) == 0:
            res = [raw_last] * horizon
            self._cache[cache_key] = res
            return list(res)

        cleaned = remove_outlier_all(past_history, size=3)
        cleaned = handle_turnpoint(cleaned)
        if np.std(cleaned) == 0:
            res = [int(round(cleaned[-1]))] * horizon
            self._cache[cache_key] = res
            return list(res)

        in_penalty = 1.0
        out_penalty = 1.0
        if _is_monotone(cleaned, ascend=True):
            delta = cleaned[-1] - min(cleaned)
            if delta >= 10:
                in_penalty = 0.5
            elif delta >= 5:
                in_penalty = 0.75
        if _is_monotone(cleaned, ascend=False):
            delta = max(cleaned) - cleaned[-1]
            if delta >= 10:
                out_penalty = 0.5
            elif delta >= 5:
                out_penalty = 0.75

        try:
            model = ARIMA(np.asarray(cleaned, dtype=float), order=(1, 1, 0))
            fit = model.fit()
            fc = np.rint(fit.forecast(horizon)).astype(int)
        except Exception:
            res = [raw_last] * horizon
            self._cache[cache_key] = res
            return list(res)

        first_elem = int(fc[0])
        for k in range(1, horizon):
            if fc[k] > first_elem + self.in_grow_bound:
                fc[k] = first_elem + self.in_grow_bound
            if fc[k] < first_elem - self.out_grow_bound:
                fc[k] = first_elem - self.out_grow_bound

        for k in range(horizon):
            fc[k] = max(self.lower_bound, min(self.upper_bound, int(fc[k])))

        # Apply directional damping relative to current available GPU count
        out: List[int] = []
        curr = cleaned[-1]
        for k in range(horizon):
            diff = int(fc[k]) - curr
            if diff > 0:
                curr = int(round(curr + diff * in_penalty))
            elif diff < 0:
                curr = int(round(curr + diff * out_penalty))
            curr = max(0, min(self.upper_bound, curr))
            out.append(curr)
        self._cache[cache_key] = out
        return list(out)


def forecast_to_intervals(cur_n: int, predicted_counts: Sequence[int]) -> List[tuple[int, int, int]]:
    """Convert predicted node counts into [(N_t, n_add, n_remove), ...]."""
    intervals = []
    prev = cur_n
    for nxt in predicted_counts:
        nxt_c = max(1, int(nxt))
        n_add = max(0, nxt_c - prev)
        n_rem = max(0, prev - nxt_c)
        intervals.append((nxt_c, n_add, n_rem))
        prev = nxt_c
    return intervals


def evaluate_predictors_l1(
    node_counts: Sequence[int],
    horizons: Sequence[int] = (2, 6, 12),
    past_window: int = 12,
) -> Dict[str, Dict[int, Dict[str, float]]]:
    """Evaluate L1 error (mean +- std in GPU count) across horizons (fit max horizon once per step)."""
    predictors: List[BasePredictor] = [
        MovingAveragePredictor(window=6),
        ExponentialSmoothingPredictor(),
        CurrentAvailablePredictor(),
        StabilizedARIMAPredictor(),
    ]
    max_h = max(horizons)
    errs_map: Dict[str, Dict[int, List[float]]] = {
        p.name: {h: [] for h in horizons} for p in predictors
    }
    n_total = len(node_counts)
    start = max(past_window, 12)

    for pred in predictors:
        for idx in range(start, n_total - max_h):
            hist = node_counts[max(0, idx - past_window + 1) : idx + 1]
            fc_max = pred.predict(hist, max_h)
            for h in horizons:
                truth = node_counts[idx + 1 : idx + 1 + h]
                errs_map[pred.name][h].append(
                    float(np.mean([abs(a - b) for a, b in zip(fc_max[:h], truth)]))
                )

    results: Dict[str, Dict[int, Dict[str, float]]] = {}
    for pred in predictors:
        results[pred.name] = {}
        for h in horizons:
            errs = errs_map[pred.name][h]
            results[pred.name][h] = {
                "mean_l1": float(np.mean(errs)) if errs else 0.0,
                "std_l1": float(np.std(errs)) if errs else 0.0,
                "samples": len(errs),
            }
    return results
