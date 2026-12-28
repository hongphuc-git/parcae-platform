"""Empirical V100 model profiles, AWS pricing, and P2P/restart cost models."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


MB = 1024 * 1024
INF = float("inf")

# AWS p3.2xlarge pricing ($/hr) from Table 2.3 of the report
SPOT_GPU_PRICE_PER_HR = 0.918
PARCAE_PS_CPU_PRICE_PER_HR = 0.680
ONDEMAND_GPU_PRICE_PER_HR = 3.060

# Empirical 10 Gb/s P2P latency profile (bytes -> microseconds) from JF-D/Parcae
P2P_VOLUME_TO_US: Dict[int, float] = {
    4: 142.907,
    8: 139.679,
    16: 143.102,
    32: 139.210,
    64: 143.954,
    128: 140.836,
    256: 141.442,
    512: 144.788,
    1024: 137.372,
    2048: 140.417,
    4096: 141.651,
    8192: 145.364,
    16384: 154.935,
    32768: 162.665,
    65536: 194.492,
    131072: 230.588,
    262144: 385.104,
    524288: 689.821,
    1048576: 1428.108,
    2097152: 3006.771,
    4194304: 5182.599,
    8388608: 9727.047,
    16777216: 18622.294,
    33554432: 38560.219,
    67108864: 74432.216,
    134217728: 153550.589,
    268435456: 305811.282,
    536870912: 601380.752,
    1073741824: 1198255.900,
}
_P2P_VOLUMES = sorted(P2P_VOLUME_TO_US.keys())


def p2p_cost_ms(volume_bytes: float) -> float:
    """Interpolate P2P transfer latency in milliseconds on 10 Gb/s link."""
    if volume_bytes <= 0:
        return 0.0
    idx = bisect.bisect_left(_P2P_VOLUMES, volume_bytes)
    if idx == 0:
        us = P2P_VOLUME_TO_US[_P2P_VOLUMES[0]]
    elif idx >= len(_P2P_VOLUMES):
        us = (volume_bytes / _P2P_VOLUMES[-1]) * P2P_VOLUME_TO_US[_P2P_VOLUMES[-1]]
    else:
        left, right = _P2P_VOLUMES[idx - 1], _P2P_VOLUMES[idx]
        us = P2P_VOLUME_TO_US[left] + (
            P2P_VOLUME_TO_US[right] - P2P_VOLUME_TO_US[left]
        ) * (volume_bytes - left) / (right - left)
    return us / 1000.0


@dataclass
class ModelSpec:
    name: str
    display_name: str
    unit_label: str  # "img/s" or "tok/s"
    seq_length: int
    micro_batch_size: int
    train_batch_size: int
    min_pp: int
    max_pp: int
    ignore_pp: List[int]
    ignore_dp: List[int]
    total_params: int
    layer_params: List[int]
    optim_state_cnt: int
    proc_time_ms: float
    rdzv_time_ms: float
    restart_extra_ms: float
    model_build_cost_ms: Dict[int, float]
    strategy_perf: Dict[Tuple[int, int], Tuple[float, float]]  # (D,P)->(step_ms, samples_per_s)
    bamboo_default_pp: int
    bamboo_redundant_overhead: float  # Default 15%-22% (0.18), per Chapter 6 bugfix #4

    @property
    def unit_multiplier(self) -> int:
        return self.seq_length if self.unit_label == "tok/s" else 1

    def throughput_units(self, dp: int, pp: int) -> float:
        """Return throughput in img/s or tok/s."""
        if (dp, pp) not in self.strategy_perf:
            return 0.0
        return self.strategy_perf[(dp, pp)][1] * self.unit_multiplier

    def step_time_ms(self, dp: int, pp: int) -> float:
        if (dp, pp) not in self.strategy_perf:
            return INF
        return self.strategy_perf[(dp, pp)][0]

    def valid_strategies(self, n_avail: int) -> List[Tuple[int, int]]:
        out = []
        for dp in range(1, n_avail + 1):
            if dp in self.ignore_dp:
                continue
            for pp in range(self.min_pp, min(self.max_pp, n_avail) + 1):
                if pp in self.ignore_pp:
                    continue
                if dp * pp <= n_avail and (dp, pp) in self.strategy_perf:
                    out.append((dp, pp))
        return out

    def best_strategy(self, n_avail: int) -> Optional[Tuple[int, int]]:
        best: Optional[Tuple[int, int]] = None
        best_tput = 0.0
        for dp, pp in self.valid_strategies(n_avail):
            t = self.throughput_units(dp, pp)
            if t > best_tput:
                best_tput = t
                best = (dp, pp)
        return best

    def partition(self, pp: int) -> Tuple[List[int], List[int]]:
        """Uniformly partition layers into pp stages (matching upstream ModelSpec.partition)."""
        n_layers = len(self.layer_params)
        if pp <= 0:
            return [0, n_layers], [sum(self.layer_params)]
        chunk_size = max(0, (n_layers - 1) // pp)
        chunks = [chunk_size + 1] + [chunk_size] * (pp - 1)
        for i in range((n_layers - 1) % pp):
            chunks[-i - 2] += 1
        prefix = [0]
        for c in chunks:
            prefix.append(min(n_layers, prefix[-1] + c))
        part_params = [sum(self.layer_params[prefix[i] : prefix[i + 1]]) for i in range(pp)]
        return prefix, part_params

    def stage_model_state_bytes(self, stage_params: int) -> float:
        return stage_params * (1 + self.optim_state_cnt) * 4.0

    def rebuild_comm_group_ms(self, dp: int, pp: int, op_type: str = "remove") -> float:
        init_time = 35.0
        if self.name in ("gpt-1.5b", "gpt-6.7b"):
            num_groups = dp + pp + 1 + dp * pp
            if op_type == "add":
                group_time = num_groups * 500.0
            elif self.name == "gpt-6.7b":
                group_time = num_groups * 115.6
            else:
                group_time = num_groups * 39.3
        elif self.name == "vgg19":
            group_time = (440.0 if op_type == "add" else 340.0) * dp * pp
        else:
            if dp >= 12:
                group_time = 2000.0
            elif dp >= 6:
                group_time = 1500.0
            else:
                group_time = 1000.0
            if op_type == "add":
                group_time *= 1.5
        return init_time + group_time

    def intra_stage_migration_ms(self, dp: int, pp: int) -> float:
        return self.rebuild_comm_group_ms(dp, pp, op_type="remove") + self.proc_time_ms

    def restart_cost_ms(self, dp: int, pp: int, op_type: str = "remove") -> float:
        cost = 0.0
        if op_type == "add":
            cost += self.rdzv_time_ms + self.restart_extra_ms
        cost += self.rebuild_comm_group_ms(dp, pp, op_type=op_type)
        cost += self.proc_time_ms
        if pp in self.model_build_cost_ms:
            cost += self.model_build_cost_ms[pp]
        else:
            nearest = min(self.model_build_cost_ms.keys(), key=lambda k: abs(k - pp))
            cost += self.model_build_cost_ms[nearest]
        return cost


def build_model_spec(model_key: str) -> ModelSpec:
    """Construct one of the 5 empirical V100 ModelSpecs from JF-D/Parcae."""
    if model_key == "gpt-1.5b":
        # 48 transformer layers + embedding + head
        layers = [82124800] + [30740800] * 48 + [82128000]
        vocab_comm_ms = p2p_cost_ms(50257 * 1024 * 4)
        build_cost = {pp: vocab_comm_ms + 430.0 * math.ceil(48 / pp) for pp in range(6, 49)}
        perf = {
            (4, 8): (2944.728, 43.468),
            (2, 16): (3090.862, 41.412),
            (1, 32): (3883.972, 32.956),
            (1, 31): (3766.091, 33.987),
            (5, 6): (3293.552, 38.864),
            (3, 10): (3084.387, 41.499),
            (2, 15): (3204.662, 39.942),
            (1, 30): (3882.985, 32.964),
            (1, 29): (3763.701, 34.009),
            (4, 7): (3178.165, 40.275),
            (2, 14): (3182.064, 40.225),
            (1, 28): (3754.538, 34.092),
            (3, 9): (3216.129, 39.799),
            (1, 27): (3841.799, 33.318),
            (2, 13): (3142.507, 40.732),
            (1, 26): (3720.695, 34.402),
            (1, 25): (3682.481, 34.759),
            (4, 6): (3617.366, 35.385),
            (3, 8): (3475.666, 36.827),
            (2, 12): (3595.727, 35.598),
            (1, 24): (4389.739, 29.159),
            (1, 23): (4343.359, 29.470),
            (2, 11): (3557.525, 35.980),
            (1, 22): (4365.984, 29.318),
            (3, 7): (3585.649, 35.698),
            (1, 21): (4350.159, 29.424),
            (2, 10): (3643.284, 35.133),
            (1, 20): (4379.651, 29.226),
            (1, 19): (4404.975, 29.058),
            (3, 6): (4122.628, 31.048),
            (2, 9): (3993.443, 32.053),
            (1, 18): (4404.035, 29.064),
            (1, 17): (4341.342, 29.484),
            (2, 8): (4341.314, 29.484),
            (1, 16): (5084.763, 25.173),
            (1, 15): (5094.605, 25.125),
            (2, 7): (4520.418, 28.316),
            (1, 14): (5103.003, 25.083),
            (1, 13): (5108.193, 25.058),
            (2, 6): (5281.473, 24.236),
            (1, 12): (5879.829, 21.769),
            (1, 11): (5863.490, 21.830),
            (1, 10): (5924.556, 21.605),
            (1, 9): (6622.823, 19.327),
            (1, 8): (7396.008, 17.307),
            (1, 7): (7431.253, 17.225),
            (1, 6): (8836.921, 14.485),
        }
        return ModelSpec(
            name="gpt-1.5b",
            display_name="GPT-2 (1.5B)",
            unit_label="tok/s",
            seq_length=1024,
            micro_batch_size=1,
            train_batch_size=128,
            min_pp=6,
            max_pp=32,
            ignore_pp=[],
            ignore_dp=[],
            total_params=sum(layers),
            layer_params=layers,
            optim_state_cnt=2,
            proc_time_ms=240.0,
            rdzv_time_ms=6600.0,
            restart_extra_ms=0.0,
            model_build_cost_ms=build_cost,
            strategy_perf=perf,
            bamboo_default_pp=16,
            bamboo_redundant_overhead=0.18,
        )

    if model_key == "gpt-6.7b":
        layers = [214433792] + [201379840] * 36 + [214441984]
        perf = {
            (2, 16): (8955.162, 7.147),
            (2, 15): (5809.847, 11.016),
            (2, 14): (5788.683, 11.056),
            (2, 13): (5187.500, 12.341),  # 12,637.2 tok/s at 26 GPUs (Eff. GPU% 81.2% in Table 3.3)
            (2, 12): (5768.424, 11.095),
            (1, 16): (7951.085, 8.049),
            (1, 15): (8270.736, 7.738),
            (1, 14): (8278.019, 7.731),
            (1, 13): (8179.646, 7.824),
            (1, 12): (8213.008, 7.793),
        }
        build_cost = {
            12: 7961.0,
            13: 6911.0,
            14: 6926.0,
            15: 7002.0,
            16: 7195.0,
            18: 4734.0,
            20: 5245.0,
            22: 4818.0,
            24: 4798.0,
            26: 4932.0,
        }
        return ModelSpec(
            name="gpt-6.7b",
            display_name="GPT-3 (6.7B)",
            unit_label="tok/s",
            seq_length=1024,
            micro_batch_size=1,
            train_batch_size=64,
            min_pp=12,
            max_pp=32,
            ignore_pp=[17, 19, 21, 23, 25, 27, 28, 29, 30, 31, 32],
            ignore_dp=[],
            total_params=sum(layers),
            layer_params=layers,
            optim_state_cnt=2,
            proc_time_ms=240.0,
            rdzv_time_ms=6600.0,
            restart_extra_ms=2000.0,
            model_build_cost_ms=build_cost,
            strategy_perf=perf,
            bamboo_default_pp=23,
            bamboo_redundant_overhead=0.20,
        )

    if model_key == "bert":
        layers = [31782912] + [12596224] * 24 + [31782912]
        perf = {
            (16, 2): (1928.780, 530.905),
            (8, 4): (1842.692, 555.709),
            (4, 8): (2239.956, 457.152),
            (2, 16): (4195.811, 244.053),
            (15, 2): (1976.095, 518.194),
            (10, 3): (1882.224, 544.037),
            (6, 5): (2052.494, 498.905),
            (5, 6): (2101.000, 487.387),
            (3, 10): (3098.485, 330.484),
            (14, 2): (2095.227, 488.730),
            (7, 4): (2082.496, 491.718),
            (4, 7): (2617.539, 391.207),
            (2, 14): (4041.531, 253.369),
            (9, 3): (2032.958, 503.700),
            (13, 2): (2097.290, 488.249),
            (5, 5): (2390.736, 428.320),
            (12, 2): (2157.026, 474.728),
            (8, 3): (2126.731, 481.490),
            (6, 4): (2238.342, 457.482),
            (4, 6): (2457.851, 416.624),
            (3, 8): (2786.690, 367.461),
            (2, 12): (3664.781, 279.416),
            (11, 2): (2292.430, 446.688),
            (7, 3): (2388.554, 428.711),
            (3, 7): (3320.790, 308.360),
            (10, 2): (2406.792, 425.463),
            (5, 4): (3177.684, 322.247),
            (4, 5): (4821.904, 212.364),
            (2, 10): (7588.531, 134.940),
            (9, 2): (4890.962, 209.366),
            (6, 3): (5239.774, 195.428),
            (3, 6): (6213.866, 164.793),
            (8, 2): (3697.554, 276.940),
            (4, 4): (2924.602, 350.133),
            (2, 8): (3739.280, 273.850),
            (1, 16): (7517.714, 136.212),
            (5, 3): (2936.808, 348.678),
            (3, 5): (3375.818, 303.334),
            (7, 2): (3070.357, 333.512),
            (2, 7): (4420.231, 231.662),
            (1, 14): (6665.442, 153.628),
            (6, 2): (3380.595, 302.905),
            (4, 3): (3427.963, 298.720),
            (3, 4): (3662.597, 279.583),
            (2, 6): (4188.049, 244.505),
            (1, 12): (6382.114, 160.448),
            (5, 2): (3975.457, 257.580),
            (2, 5): (4706.355, 217.578),
            (1, 10): (7837.865, 130.648),
            (3, 3): (4400.076, 232.723),
            (4, 2): (4421.307, 231.606),
            (2, 4): (5109.908, 200.395),
            (1, 8): (6809.831, 150.371),
            (1, 7): (8352.620, 122.596),
            (3, 2): (5686.611, 180.072),
            (2, 3): (6145.639, 166.622),
            (1, 6): (7904.890, 129.540),
            (1, 5): (8655.977, 118.300),
            (2, 2): (7892.681, 129.740),
            (1, 4): (9703.712, 105.527),
            (1, 3): (11482.680, 89.178),
            (1, 2): (15020.448, 68.174),
        }
        build_cost = {
            2: 1752.0,
            3: 1123.0,
            4: 1095.0,
            5: 854.0,
            6: 860.0,
            7: 767.0,
            8: 754.0,
            10: 633.0,
            12: 626.0,
            14: 505.0,
            16: 531.0,
        }
        return ModelSpec(
            name="bert",
            display_name="BERT-Large",
            unit_label="tok/s",
            seq_length=512,
            micro_batch_size=8,
            train_batch_size=1024,
            min_pp=2,
            max_pp=16,
            ignore_pp=[9, 11, 13, 15],
            ignore_dp=[],
            total_params=sum(layers),
            layer_params=layers,
            optim_state_cnt=2,
            proc_time_ms=30.0,
            rdzv_time_ms=6600.0,
            restart_extra_ms=0.0,
            model_build_cost_ms=build_cost,
            strategy_perf=perf,
            bamboo_default_pp=8,
            bamboo_redundant_overhead=0.18,
        )

    if model_key == "resnet152":
        layers = [1162876] * 51 + [204900]
        perf = {
            (16, 2): (653.656, 3133.148),
            (8, 4): (810.049, 2528.243),
            (4, 8): (1598.497, 1281.204),
            (2, 16): (8870.886, 230.868),
            (15, 2): (1133.822, 1806.280),
            (5, 6): (1369.234, 1495.727),
            (3, 10): (2550.251, 803.058),
            (14, 2): (754.400, 2714.738),
            (7, 4): (998.178, 2051.738),
            (2, 14): (4889.175, 418.885),
            (13, 2): (1057.509, 1936.626),
            (12, 2): (907.552, 2256.621),
            (6, 4): (1074.642, 1905.750),
            (4, 6): (1677.455, 1220.897),
            (3, 8): (2109.949, 970.639),
            (2, 12): (3317.650, 617.305),
            (11, 2): (1022.771, 2002.403),
            (10, 2): (2691.287, 760.974),
            (5, 4): (1986.311, 1031.057),
            (2, 10): (11302.191, 181.204),
            (9, 2): (1078.618, 1898.726),
            (3, 6): (6142.403, 333.420),
            (8, 2): (1059.615, 1932.777),
            (4, 4): (1434.724, 1427.452),
            (2, 8): (5517.274, 371.198),
            (1, 16): (9759.287, 209.851),
            (7, 2): (1302.532, 1572.322),
            (1, 14): (32943.566, 62.167),
            (6, 2): (1518.270, 1348.904),
            (3, 4): (1984.695, 1031.896),
            (2, 6): (3298.679, 620.855),
            (1, 12): (6878.105, 297.756),
            (5, 2): (1922.970, 1065.019),
            (1, 10): (35107.824, 58.335),
            (4, 2): (2955.415, 692.965),
            (2, 4): (3835.129, 534.011),
            (1, 8): (7881.612, 259.845),
            (3, 2): (4802.160, 426.475),
            (1, 6): (15978.146, 128.175),
            (2, 2): (7535.594, 271.777),
            (1, 4): (8920.462, 229.585),
            (1, 2): (14011.118, 146.170),
        }
        build_cost = {2: 110.0, 4: 90.0, 6: 133.0, 8: 135.0, 10: 120.0, 12: 55.0, 14: 120.0, 16: 125.0}
        return ModelSpec(
            name="resnet152",
            display_name="ResNet-152",
            unit_label="img/s",
            seq_length=1,
            micro_batch_size=32,
            train_batch_size=2048,
            min_pp=2,
            max_pp=16,
            ignore_pp=[3, 5, 7, 9, 11, 13, 15],
            ignore_dp=[],
            total_params=sum(layers),
            layer_params=layers,
            optim_state_cnt=2,
            proc_time_ms=30.0,
            rdzv_time_ms=6600.0,
            restart_extra_ms=3360.374,
            model_build_cost_ms=build_cost,
            strategy_perf=perf,
            bamboo_default_pp=4,
            bamboo_redundant_overhead=0.18,
        )

    if model_key == "vgg19":
        layers = [1251524] * 16 + [102764544, 16781312, 409700]
        perf = {
            (16, 2): (934.320, 2191.969),
            (8, 4): (1676.564, 1221.546),
            (4, 8): (3063.508, 668.515),
            (15, 2): (1107.182, 1849.740),
            (10, 3): (1464.817, 1398.127),
            (6, 5): (3550.522, 576.817),
            (5, 6): (4124.107, 496.592),
            (14, 2): (1140.193, 1796.187),
            (7, 4): (2126.479, 963.094),
            (4, 7): (5051.454, 405.428),
            (9, 3): (1708.575, 1198.660),
            (3, 9): (3831.677, 534.492),
            (13, 2): (1223.350, 1674.091),
            (5, 5): (4424.361, 462.892),
            (12, 2): (1353.433, 1513.189),
            (8, 3): (1680.982, 1218.336),
            (6, 4): (2261.728, 905.502),
            (4, 6): (5177.933, 395.525),
            (3, 8): (3981.333, 514.401),
            (11, 2): (1374.094, 1490.436),
            (7, 3): (1960.802, 1044.470),
            (3, 7): (6722.477, 304.650),
            (10, 2): (1461.242, 1401.547),
            (5, 4): (2557.545, 800.768),
            (4, 5): (5038.254, 406.490),
            (9, 2): (1578.952, 1297.063),
            (6, 3): (2049.112, 999.457),
            (3, 6): (6716.539, 304.919),
            (2, 9): (5332.671, 384.048),
            (8, 2): (1554.607, 1317.375),
            (4, 4): (2982.630, 686.642),
            (2, 8): (5691.896, 359.810),
            (5, 3): (2321.948, 882.018),
            (3, 5): (6810.109, 300.729),
            (7, 2): (1802.591, 1136.142),
            (2, 7): (9527.675, 214.953),
            (6, 2): (1896.590, 1079.833),
            (4, 3): (2701.110, 758.207),
            (3, 4): (3887.169, 526.862),
            (2, 6): (9941.914, 205.997),
            (5, 2): (2072.841, 988.016),
            (2, 5): (9733.998, 210.397),
            (3, 3): (3589.008, 570.631),
            (4, 2): (2370.673, 863.890),
            (2, 4): (5605.076, 365.383),
            (3, 2): (3024.927, 677.041),
            (2, 3): (5004.662, 409.218),
            (2, 2): (4024.426, 508.892),
        }
        build_cost = {2: 110.0, 3: 94.0, 4: 90.0, 5: 105.0, 6: 133.0, 7: 90.0, 8: 120.0, 9: 106.0}
        return ModelSpec(
            name="vgg19",
            display_name="VGG-19",
            unit_label="img/s",
            seq_length=1,
            micro_batch_size=32,
            train_batch_size=2048,
            min_pp=2,
            max_pp=9,
            ignore_pp=[],
            ignore_dp=[1],
            total_params=sum(layers),
            layer_params=layers,
            optim_state_cnt=2,
            proc_time_ms=30.0,
            rdzv_time_ms=6600.0,
            restart_extra_ms=2000.0,
            model_build_cost_ms=build_cost,
            strategy_perf=perf,
            bamboo_default_pp=4,
            bamboo_redundant_overhead=0.18,
        )

    raise ValueError(f"Unknown model key: {model_key}")


ALL_MODEL_KEYS = ["resnet152", "vgg19", "bert", "gpt-1.5b", "gpt-6.7b"]
