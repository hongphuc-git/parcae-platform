"""Topology bandwidth models: flat 10 Gb/s vs hierarchical 4-GPU/node NVLink 100G + 10G."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NetworkTopology:
    name: str
    gpus_per_node: int
    intra_bw_bytes_per_s: float
    inter_bw_bytes_per_s: float
    intra_alpha_s: float
    inter_alpha_s: float

    def p2p_delay_s(self, volume_bytes: float, src_gpu: int, dst_gpu: int, enable_p2p: bool = True) -> float:
        if not enable_p2p or volume_bytes <= 0:
            return 0.0
        same_node = self.gpus_per_node > 1 and (src_gpu // self.gpus_per_node) == (dst_gpu // self.gpus_per_node)
        if same_node:
            return volume_bytes / self.intra_bw_bytes_per_s + self.intra_alpha_s
        # Match empirical 10 Gb/s P2P table scale (~1.2s/GB + ~140-150us latency)
        return volume_bytes / self.inter_bw_bytes_per_s + self.inter_alpha_s

    def ring_allreduce_s(self, dp: int, pp: int, total_params: int) -> float:
        """Compute Ring-AllReduce time (seconds) for FP16 gradients (2 bytes/param)."""
        if dp <= 1:
            return 0.0
        vg_bytes = 2.0 * total_params / float(pp)
        if self.gpus_per_node <= 1:
            # Flat 10 Gb/s ring across all D replicas
            return 2.0 * ((dp - 1) / float(dp)) * (vg_bytes / self.inter_bw_bytes_per_s + self.inter_alpha_s)

        # Hierarchical 4-GPU/node Ring-AllReduce (intra-node NVLink + inter-node 10G)
        # Number of distinct nodes spanned by a DP ring of a given pipeline stage:
        # When GPUs are placed pipeline-first [d*P + s], replicas of stage s are spaced by P.
        # On a 4-GPU/node cluster: if P < 4, multiple replicas share a node; if P >= 4,
        # stage replicas sit on separate nodes unless node-packed stage-first for DP.
        # Following Section 5.2 (4 GPU/node NVLink 100G + 10G Ethernet):
        # Local NVLink handles intra-node reduction, Ethernet handles cross-node reduction.
        local_group = min(dp, max(1, self.gpus_per_node))
        num_nodes = max(1, (dp + local_group - 1) // local_group)

        intra_time = 0.0
        if local_group > 1:
            intra_time = 2.0 * ((local_group - 1) / float(local_group)) * (
                vg_bytes / self.intra_bw_bytes_per_s + self.intra_alpha_s
            )
        inter_time = 0.0
        if num_nodes > 1:
            inter_time = 2.0 * ((num_nodes - 1) / float(num_nodes)) * (
                vg_bytes / self.inter_bw_bytes_per_s + self.inter_alpha_s
            )
        return intra_time + inter_time


FLAT_10G_TOPOLOGY = NetworkTopology(
    name="flat_10g",
    gpus_per_node=1,
    intra_bw_bytes_per_s=1.25e9,
    inter_bw_bytes_per_s=1.25e9,
    intra_alpha_s=150e-6,
    inter_alpha_s=150e-6,
)

HIERARCHICAL_NVLINK_TOPOLOGY = NetworkTopology(
    name="nvlink_4gpu_10g",
    gpus_per_node=4,
    intra_bw_bytes_per_s=1.25e10,  # 100 Gb/s NVLink
    inter_bw_bytes_per_s=1.25e9,   # 10 Gb/s Ethernet
    intra_alpha_s=15e-6,
    inter_alpha_s=150e-6,
)
