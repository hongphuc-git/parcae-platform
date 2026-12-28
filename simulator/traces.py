"""Trace loading, canonical AWS Spot slices, and synthetic stress trace generators."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np


@dataclass(frozen=True)
class TraceSliceSpec:
    name: str
    start_min: int
    end_min: int
    description: str


CANONICAL_SLICES = {
    "HA_SP": TraceSliceSpec("HA_SP", 90, 150, "High availability, sparse preemption (min 90-150)"),
    "HA_DP": TraceSliceSpec("HA_DP", 330, 390, "High availability, dense preemption (min 330-390)"),
    "LA_DP": TraceSliceSpec("LA_DP", 480, 540, "Low availability, dense preemption (min 480-540)"),
    "LA_SP": TraceSliceSpec("LA_SP", 600, 660, "Low availability, sparse decay (min 600-660)"),
    "H6_CONT": TraceSliceSpec("H6_CONT", 90, 450, "6-hour continuous AWS trace (min 90-450)"),
    "FULL_12H": TraceSliceSpec("FULL_12H", 0, 708, "Full ~12-hour AWS trace (padded to 708 min)"),
}


class SpotTrace:
    """Represents a 60-second-interval Spot GPU availability trace."""

    def __init__(
        self,
        intervals: List[List[int]],
        name: str = "custom",
        interval_duration: int = 60,
        full_history: List[List[int]] | None = None,
        start_idx: int = 0,
        victims: tuple[tuple[int, ...], ...] | None = None,
    ) -> None:
        # Each interval is [n_available, n_add, n_remove]
        self.intervals = [list(x) for x in intervals]
        self.name = name
        self.interval_duration = interval_duration
        self.full_history = [list(x) for x in full_history] if full_history is not None else self.intervals
        self.start_idx = start_idx
        self.victims = victims

    @property
    def num_intervals(self) -> int:
        return len(self.intervals)

    def get_node_number(self, interval_idx: int) -> int:
        if interval_idx < 0:
            global_idx = self.start_idx + interval_idx
            if 0 <= global_idx < len(self.full_history):
                return self.full_history[global_idx][0]
            return self.intervals[0][0]
        return self.intervals[interval_idx][0]

    def get_prev_node_history(self, current_interval_idx: int, length: int) -> List[int]:
        """Causal slice of available GPU counts up to and including current_interval_idx."""
        global_end = self.start_idx + current_interval_idx + 1
        global_start = max(0, global_end - length)
        hist = [self.full_history[i][0] for i in range(global_start, global_end)]
        return hist

    def get_interval(self, interval_idx: int) -> Tuple[int, int, int]:
        n_avail, n_add, n_rem = self.intervals[interval_idx]
        return int(n_avail), int(n_add), int(n_rem)

    def get_future_truth(self, start_idx: int, look_ahead: int) -> List[Tuple[int, int, int]]:
        end_idx = min(self.num_intervals, start_idx + look_ahead)
        out = [self.get_interval(i) for i in range(start_idx, end_idx)]
        while len(out) < look_ahead and out:
            out.append((out[-1][0], 0, 0))
        return out

    def summary(self) -> dict:
        avail = [x[0] for x in self.intervals]
        rem_events = sum(1 for x in self.intervals if x[2] > 0)
        rem_gpus = sum(x[2] for x in self.intervals)
        add_events = sum(1 for x in self.intervals if x[1] > 0)
        add_gpus = sum(x[1] for x in self.intervals)
        return {
            "name": self.name,
            "num_intervals": self.num_intervals,
            "avg_gpus": float(np.mean(avail)),
            "min_gpus": int(min(avail)),
            "max_gpus": int(max(avail)),
            "preemption_events": rem_events,
            "preempted_gpus": rem_gpus,
            "allocation_events": add_events,
            "allocated_gpus": add_gpus,
        }


def load_p3trace_intervals(
    trace_path: str | Path,
    interval_duration: int = 60,
    pad_to_minutes: int | None = None,
) -> List[List[int]]:
    """Parse p3trace.csv into padded [n_available, n_add, n_remove] 60s intervals."""
    timestamps: List[int] = []
    node_history: List[List[int]] = []
    total_nodes = 0

    with open(trace_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            t = int(row[0]) // 1000
            ev = str(row[1]).strip()
            if timestamps and t == timestamps[-1]:
                info = node_history[-1]
                if ev == "add":
                    info[1] += 1
                    total_nodes += 1
                else:
                    info[2] += 1
                    total_nodes -= 1
                info[0] = total_nodes
            else:
                timestamps.append(t)
                n_add = 1 if ev == "add" else 0
                n_rem = 1 if ev == "remove" else 0
                total_nodes += 1 if ev == "add" else -1
                node_history.append([total_nodes, n_add, n_rem])

    padded: List[List[int]] = []
    padded_ts: List[int] = []
    for i, item in enumerate(node_history):
        padded.append(list(item))
        padded_ts.append(timestamps[i])
        while i + 1 < len(node_history) and padded_ts[-1] + interval_duration < timestamps[i + 1]:
            padded_ts.append(padded_ts[-1] + interval_duration)
            padded.append([item[0], 0, 0])

    if pad_to_minutes is not None and len(padded) < pad_to_minutes:
        last_n = padded[-1][0]
        while len(padded) < pad_to_minutes:
            padded.append([last_n, 0, 0])

    return padded


def get_trace_slice(trace_path: str | Path, slice_name: str) -> SpotTrace:
    """Return one of the canonical AWS trace slices defined in the report."""
    if slice_name not in CANONICAL_SLICES:
        raise ValueError(f"Unknown trace slice '{slice_name}'. Valid: {list(CANONICAL_SLICES)}")
    spec = CANONICAL_SLICES[slice_name]
    pad_target = spec.end_min if slice_name == "FULL_12H" else None
    full = load_p3trace_intervals(trace_path, pad_to_minutes=pad_target)
    segment = full[spec.start_min : spec.end_min]
    return SpotTrace(
        intervals=segment,
        name=slice_name,
        interval_duration=60,
        full_history=full,
        start_idx=spec.start_min,
    )


def generate_synthetic_trace(
    regime: str,
    num_minutes: int = 120,
    seed: int = 42,
    events_per_hour: float = 30.0,
    base_gpus: int = 28,
    min_gpus: int = 8,
    max_gpus: int = 32,
) -> SpotTrace:
    """Generate synthetic Spot traces for stress testing (IID, Markov burst, Diurnal wave)."""
    rng = np.random.default_rng(seed)
    intervals: List[List[int]] = []
    cur = base_gpus

    if regime == "IID":
        p_event = min(0.9, events_per_hour / 60.0)
        for m in range(num_minutes):
            if m == 0:
                intervals.append([cur, cur, 0])
                continue
            n_add = 0
            n_rem = 0
            if rng.random() < p_event:
                delta = int(rng.integers(1, 5))
                if cur > min_gpus and (cur >= max_gpus or rng.random() < 0.55):
                    n_rem = min(delta, cur - min_gpus)
                    cur -= n_rem
                else:
                    n_add = min(delta, max_gpus - cur)
                    cur += n_add
            # Gentle mean reversion to keep cluster active over long horizons
            if cur < base_gpus - 8 and rng.random() < 0.35:
                rebound = min(2, max_gpus - cur)
                n_add += rebound
                cur += rebound
            intervals.append([cur, n_add, n_rem])
    elif regime == "MARKOV_BURST":
        state = "CALM"
        for m in range(num_minutes):
            if m == 0:
                intervals.append([cur, cur, 0])
                continue
            if state == "CALM" and rng.random() < 0.08:
                state = "STORM"
            elif state == "STORM" and rng.random() < 0.25:
                state = "CALM"

            n_add = 0
            n_rem = 0
            if state == "STORM":
                if cur > min_gpus and rng.random() < 0.70:
                    n_rem = min(int(rng.integers(2, 5)), cur - min_gpus)
                    cur -= n_rem
            else:
                if cur < max_gpus and rng.random() < 0.45:
                    n_add = min(int(rng.integers(1, 4)), max_gpus - cur)
                    cur += n_add
            intervals.append([cur, n_add, n_rem])
    elif regime == "DIURNAL_WAVE":
        for m in range(num_minutes):
            target = int(round(20 + 10 * math.sin(2 * math.pi * m / 60.0)))
            target = max(min_gpus, min(max_gpus, target))
            if m == 0:
                cur = target
                intervals.append([cur, cur, 0])
            else:
                diff = target - cur
                n_add = max(0, diff)
                n_rem = max(0, -diff)
                cur = target
                intervals.append([cur, n_add, n_rem])
    else:
        raise ValueError(f"Unknown synthetic regime: {regime}")

    return SpotTrace(intervals=intervals, name=f"{regime}_{int(events_per_hour)}p")
