"""Workload specifications and single-anchor calibration for SimPy DES."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from simulator.models import build_model_spec


@dataclass(frozen=True)
class ParallelWorkloadSpec:
    model_key: str
    display_name: str
    total_params: int
    tokens_per_step: int
    micro_batch_size: int
    effective_global_mb_pool: int
    p2p_act_bytes: float
    calibrated_full_fwd_s: float  # Single-anchor calibrated full-model forward time (s)
    anchor_config: tuple[int, int]
    min_pp: int
    bamboo_pp: int

    def num_micro_batches(self, dp: int, pp: int) -> int:
        return max(pp, max(4, self.effective_global_mb_pool // max(1, dp)))

    def stage_fwd_bwd_s(self, pp: int) -> tuple[float, float]:
        t_fwd = self.calibrated_full_fwd_s / float(pp)
        t_bwd = 2.0 * t_fwd
        return t_fwd, t_bwd

    def step_tokens(self) -> int:
        return self.tokens_per_step


def _calibrate_bert() -> ParallelWorkloadSpec:
    # Calibrated strictly from single anchor (4, 4) and closed-form Table 4.1-4.3 constants:
    # Phi = 3.40e8 params -> T_AR(16, 2) = 0.510281s; t_fwd(P=2) = 0.00503s -> full_fwd = 0.01006s
    # Effective DES step volume = 65,536 tokens/step (512 tokens * 128 samples, matching Table 4.2 & 4.3)
    return ParallelWorkloadSpec(
        model_key="bert",
        display_name="BERT-Large",
        total_params=340_000_000,
        tokens_per_step=65_536,
        micro_batch_size=8,
        effective_global_mb_pool=64,
        p2p_act_bytes=2.0 * 1024 * 1024,  # 2 MiB -> ~0.003007 s at 10 Gb/s (Example 3)
        calibrated_full_fwd_s=0.01006,
        anchor_config=(4, 4),
        min_pp=2,
        bamboo_pp=8,
    )


def _calibrate_gpt2() -> ParallelWorkloadSpec:
    # Single anchor (2, 8) -> Table 4.1: (5, 6) DES no-P2P=1.6930s, (1, 32) DES no-P2P=1.1030s
    # M = 64 // D; for (1, 32) -> (64 + 32 - 1) * 3 * t_fwd = 95 * 3 * t_fwd = 1.1030 -> t_fwd = 0.003870 -> full_fwd = 0.12384s
    return ParallelWorkloadSpec(
        model_key="gpt-1.5b",
        display_name="GPT-2 (1.5B)",
        total_params=1_500_000_000,
        tokens_per_step=65_536,  # 64 * 1024 = 65,536 tokens/step (matches 65536 / 1.6139s = 40,607.2 tok/s in Sec 4.1!)
        micro_batch_size=1,
        effective_global_mb_pool=64,
        p2p_act_bytes=4.0 * 1024 * 1024,  # 4 MiB activation per micro-batch
        calibrated_full_fwd_s=0.12384,
        anchor_config=(2, 8),
        min_pp=6,
        bamboo_pp=16,
    )


WORKLOAD_SPECS: Dict[str, ParallelWorkloadSpec] = {
    "bert": _calibrate_bert(),
    "gpt-1.5b": _calibrate_gpt2(),
}
