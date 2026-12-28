"""Preemption and allocation fault event schedules for SimPy DES."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class FaultEvent:
    time_s: float
    event_type: str  # "preempt" or "allocate"
    delta_gpus: int
    new_total_gpus: int


def build_gantt_120s_schedule() -> List[FaultEvent]:
    """Canonical 120s 8-GPU BERT-Large scenario (Section 4.2):
    - Start with 8 GPUs
    - t = 42s: preempt 2 GPUs (8 -> 6)
    - t = 86s: preempt 1 GPU  (6 -> 5)
    """
    return [
        FaultEvent(time_s=42.0, event_type="preempt", delta_gpus=2, new_total_gpus=6),
        FaultEvent(time_s=86.0, event_type="preempt", delta_gpus=1, new_total_gpus=5),
    ]


def trace_to_fault_events(intervals: List[List[int]], interval_s: float = 60.0, mid_batch_offset_s: float = 13.7) -> List[FaultEvent]:
    """Convert a SpotTrace window into concrete mid-batch SimPy interrupt events."""
    events: List[FaultEvent] = []
    for idx in range(1, len(intervals)):
        n_avail, n_add, n_rem = intervals[idx]
        t_ev = idx * interval_s + mid_batch_offset_s
        if n_rem > 0:
            events.append(FaultEvent(time_s=t_ev, event_type="preempt", delta_gpus=n_rem, new_total_gpus=n_avail))
        elif n_add > 0:
            events.append(FaultEvent(time_s=t_ev, event_type="allocate", delta_gpus=n_add, new_total_gpus=n_avail))
    return events
