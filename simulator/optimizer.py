"""Liveput metric, Monte Carlo transition estimator, and Dynamic Programming optimizer."""

from __future__ import annotations

import itertools
import math
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from simulator.models import INF, ModelSpec, p2p_cost_ms


def compute_exact_liveput(
    dp: int,
    pp: int,
    k: int,
    throughput_fn: Callable[[int, int], float],
) -> float:
    """Exact combinatorial Liveput(D, P | k) = E_{v ~ U(C(D*P, k))}[Throughput(D_v, P_v)].

    Used to verify Figure 3 hand-calculations (e.g. (2,3) vs (3,2) on 6 GPUs).
    """
    total_gpus = dp * pp
    if k <= 0:
        return float(throughput_fn(dp, pp))
    if k >= total_gpus:
        return 0.0

    # Grid layout: node i belongs to dp_idx = i // pp, stage = i % pp
    total_combos = 0
    total_tput = 0.0
    for lost in itertools.combinations(range(total_gpus), k):
        lost_set = set(lost)
        surviving_dp = 0
        for d in range(dp):
            branch_alive = all((d * pp + p) not in lost_set for p in range(pp))
            if branch_alive:
                surviving_dp += 1
        if surviving_dp > 0:
            total_tput += float(throughput_fn(surviving_dp, pp))
        total_combos += 1
    return total_tput / total_combos if total_combos > 0 else 0.0


def adjust_parallel_configuration(
    n_avail: int,
    d_opt: int,
    p_opt: int,
    model: ModelSpec,
) -> Tuple[int, int]:
    """Adjust (D, P) when real availability differs from predicted availability.

    Implements Chapter 6 Bugfix #1:
    - Never force-expand D up to n_avail // P if doing so reduces throughput
      (e.g. ResNet-152 (14, 2) = 2714.7 img/s > (15, 2) = 1806.3 img/s).
    - Shrink D only when d_opt * p_opt > n_avail, or pick best valid config if needed.
    """
    if n_avail <= 0:
        return (0, 0)

    if d_opt > 0 and p_opt > 0 and d_opt * p_opt <= n_avail and (d_opt, p_opt) in model.strategy_perf:
        return (d_opt, p_opt)

    if p_opt > 0 and p_opt <= n_avail:
        max_d = n_avail // p_opt
        best_d = 0
        best_t = -1.0
        for d in range(min(d_opt if d_opt > 0 else max_d, max_d), 0, -1):
            if d in model.ignore_dp:
                continue
            if (d, p_opt) in model.strategy_perf:
                t = model.throughput_units(d, p_opt)
                if t > best_t:
                    best_t = t
                    best_d = d
        if best_d > 0:
            return (best_d, p_opt)

    best = model.best_strategy(n_avail)
    return best if best is not None else (0, 0)


class TransitionModel:
    """Fast cached Monte Carlo transition probability and migration cost estimator.

    Implements Chapter 6 Bugfix #2:
    Separates direct P2P migration feasibility probability p_direct <= 1.0
    from ParcaePS fallback recovery cost.
    """

    def __init__(self, model: ModelSpec, n_sim: int = 120, seed: int = 0) -> None:
        self.model = model
        self.n_sim = n_sim
        self.rng = np.random.default_rng(seed)
        self._cache: Dict[Tuple[int, int, int, int, int], Dict[Tuple[int, int], Tuple[float, float]]] = {}
        self._parts_cache: Dict[int, Tuple[List[int], List[int]]] = {}

    def _get_parts(self, pp: int) -> Tuple[List[int], List[int]]:
        if pp not in self._parts_cache:
            self._parts_cache[pp] = self.model.partition(pp)
        return self._parts_cache[pp]

    def evaluate_transition(
        self,
        cur_n: int,
        cur_d: int,
        cur_p: int,
        n_in: int,
        n_out: int,
    ) -> Dict[Tuple[int, int], Tuple[float, float]]:
        """Return {(new_d, new_p): (survival_prob, expected_mig_cost_ms)}."""
        key = (cur_n, cur_d, cur_p, n_in, n_out)
        if key in self._cache:
            return self._cache[key]

        next_n = max(0, cur_n + n_in - n_out)
        candidates = self.model.valid_strategies(next_n)
        if not candidates:
            self._cache[key] = {}
            return {}

        # Cold start (no running cluster yet)
        if cur_d == 0 or cur_p == 0 or cur_n == 0:
            res: Dict[Tuple[int, int], Tuple[float, float]] = {}
            for dp, pp in candidates:
                _, part_params = self._get_parts(pp)
                bcast_ms = max(
                    p2p_cost_ms(self.model.stage_model_state_bytes(sp)) for sp in part_params
                )
                init_ms = self.model.restart_cost_ms(dp, pp, op_type="add") + bcast_ms
                res[(dp, pp)] = (1.0, init_ms)
            self._cache[key] = res
            return res

        # Deterministic case: no preemptions
        if n_out == 0:
            res = {}
            for dp, pp in candidates:
                cost = self._transition_cost_given_lost(cur_d, cur_p, [], dp, pp, n_in)
                res[(dp, pp)] = (1.0, cost)
            self._cache[key] = res
            return res

        # Monte Carlo sampling of n_out preempted GPUs from cur_n GPUs
        eff_out = min(n_out, cur_n)
        costs_by_strat: Dict[Tuple[int, int], List[float]] = {s: [] for s in candidates}
        for _ in range(self.n_sim):
            lost = self.rng.choice(cur_n, size=eff_out, replace=False)
            for dp, pp in candidates:
                c = self._transition_cost_given_lost(cur_d, cur_p, lost, dp, pp, n_in)
                if c < INF:
                    costs_by_strat[(dp, pp)].append(c)

        res = {}
        for strat, c_list in costs_by_strat.items():
            prob = len(c_list) / float(self.n_sim)
            mean_c = float(np.mean(c_list)) if c_list else INF
            res[strat] = (prob, mean_c)
        self._cache[key] = res
        return res

    def _transition_cost_given_lost(
        self,
        cur_d: int,
        cur_p: int,
        lost_nodes: Sequence[int] | np.ndarray,
        dp: int,
        pp: int,
        n_in: int,
    ) -> float:
        """Compute 3-level live migration cost (ms), or INF if direct P2P cannot recover a lost stage."""
        active_lost = [int(x) for x in lost_nodes if int(x) < cur_d * cur_p]
        if not active_lost and dp == cur_d and pp == cur_p:
            return 0.0

        # Same pipeline depth: Level 1 (Intra-stage) or Level 2 (Inter-stage)
        if pp == cur_p:
            remain = [cur_d] * cur_p
            for node_id in active_lost:
                remain[node_id % cur_p] -= 1

            if min(remain) >= dp:
                # Level 1: Intra-stage (0 model bytes transferred)
                if not active_lost and dp <= cur_d:
                    # Purely shrinking DP or dropping idle GPUs, only comm group rebuild
                    return self.model.intra_stage_migration_ms(dp, pp)
                return self.model.intra_stage_migration_ms(dp, pp)

            # Level 2: Inter-stage (at least one stage lost too many replicas)
            # If ANY stage has 0 surviving replicas, direct P2P cannot supply weights -> INF (must fallback)
            if min(remain) <= 0:
                return INF

            _, part_params = self._get_parts(pp)
            stage_cost = 0.0
            for s_id in range(pp):
                need_replicas = max(0, dp - remain[s_id])
                if need_replicas > 0:
                    vol = self.model.stage_model_state_bytes(part_params[s_id])
                    stage_cost = max(stage_cost, p2p_cost_ms(vol))
            op = "add" if (dp * pp > cur_d * cur_p - len(active_lost) or n_in > 0) else "remove"
            return stage_cost + self.model.restart_cost_ms(dp, pp, op_type=op)

        # Level 3: Pipeline migration (repartition across pp stages)
        old_parts, _ = self._get_parts(cur_p)
        new_parts, new_part_params = self._get_parts(pp)

        surviving_layers: List[set[int]] = []
        active_lost_set = set(active_lost)
        for node_id in range(cur_d * cur_p):
            if node_id not in active_lost_set:
                s_id = node_id % cur_p
                surviving_layers.append(set(range(old_parts[s_id], old_parts[s_id + 1])))

        if not surviving_layers:
            return INF

        # Check if all layers still exist on at least one surviving GPU
        union_layers = set().union(*surviving_layers)
        all_layers = set(range(len(self.model.layer_params)))
        if not all_layers.issubset(union_layers):
            return INF

        # Greedy layer matching from surviving nodes
        available = list(surviving_layers)
        extra_params = 0
        for s_id in range(pp):
            need = set(range(new_parts[s_id], new_parts[s_id + 1]))
            best_idx = -1
            best_missing = INF
            for idx, has_layers in enumerate(available):
                missing_layers = need.difference(has_layers)
                missing_p = sum(self.model.layer_params[l] for l in missing_layers)
                if missing_p < best_missing:
                    best_missing = missing_p
                    best_idx = idx
            if best_idx >= 0:
                available.pop(best_idx)
                extra_params += best_missing

        p2p_ms = p2p_cost_ms(self.model.stage_model_state_bytes(int(extra_params)))
        bcost_ms = 0.0
        if dp > 1:
            bcost_ms = max(
                p2p_cost_ms(self.model.stage_model_state_bytes(sp)) for sp in new_part_params
            )
        op = "add" if (dp * pp > cur_d * cur_p - len(active_lost) or n_in > 0) else "remove"
        return p2p_ms + bcost_ms + self.model.restart_cost_ms(dp, pp, op_type=op)


class LiveputOptimizer:
    """Dynamic Programming optimizer maximizing expected surviving samples/tokens over look-ahead I."""

    def __init__(self, model: ModelSpec, transition_model: TransitionModel, interval_s: int = 60) -> None:
        self.model = model
        self.tm = transition_model
        self.interval_s = interval_s

    def solve(
        self,
        cur_n: int,
        cur_d: int,
        cur_p: int,
        cur_remain_ms: float,
        future_intervals: List[Tuple[int, int, int]],
    ) -> Tuple[Tuple[int, int], float, float]:
        """Return (best_strategy, predicted_prob, predicted_mig_cost_ms) for next interval."""
        if not future_intervals:
            best = self.model.best_strategy(cur_n)
            return (best if best else (0, 0)), 1.0, 0.0

        # State: (d, p, in_mig_status) -> (cum_units, remain_ms)
        dpf: List[Dict[Tuple[int, int, int], Tuple[float, float]]] = [{}]
        back: List[Dict[Tuple[int, int, int], Optional[Tuple[int, int, int]]]] = [{}]

        init_status = 1 if cur_remain_ms > 0 else 0
        init_key = (cur_d, cur_p, init_status)
        dpf[0][init_key] = (0.0, cur_remain_ms)
        back[0][init_key] = None

        nnodes = cur_n
        for step_idx, (next_n_pred, n_in, n_out) in enumerate(future_intervals):
            dpf.append({})
            back.append({})
            # Limit branching to top 10 strategies per state for fast DP execution
            for prev_key, (prev_units, prev_rem_ms) in dpf[step_idx].items():
                pd, pp, p_status = prev_key
                transitions = self.tm.evaluate_transition(nnodes, pd, pp, n_in, n_out)
                if not transitions:
                    continue

                # Score heuristic to keep DP compact
                ranked = sorted(
                    transitions.items(),
                    key=lambda kv: self.model.throughput_units(kv[0][0], kv[0][1]) * kv[1][0],
                    reverse=True,
                )[:12]

                for (nd, np_), (prob, mig_ms) in ranked:
                    if prob <= 0.0 or mig_ms >= INF:
                        continue
                    tput = self.model.throughput_units(nd, np_)
                    if p_status == 1:
                        total_mig = (mig_ms + self.model.restart_cost_ms(nd, np_, "remove")) if mig_ms > 0 else prev_rem_ms
                    else:
                        total_mig = mig_ms

                    eff_work_s = self.interval_s * prob - total_mig / 1000.0
                    if eff_work_s >= 0.0:
                        new_units = prev_units + tput * eff_work_s
                        nxt_key = (nd, np_, 0)
                        cand = (new_units, 0.0)
                    else:
                        nxt_key = (nd, np_, 1)
                        cand = (prev_units, -eff_work_s * 1000.0)

                    cur_best = dpf[step_idx + 1].get(nxt_key)
                    if cur_best is None or cand[0] > cur_best[0] or (
                        cand[0] == cur_best[0] and cand[1] < cur_best[1]
                    ):
                        dpf[step_idx + 1][nxt_key] = cand
                        back[step_idx + 1][nxt_key] = prev_key

            nnodes = next_n_pred

        last_layer = dpf[-1]
        if not last_layer:
            n1 = future_intervals[0][0]
            fallback = adjust_parallel_configuration(n1, cur_d, cur_p, self.model)
            return fallback, 1.0, 0.0

        best_key = max(last_layer.keys(), key=lambda k: (last_layer[k][0], -last_layer[k][1]))
        curr = best_key
        for idx in range(len(future_intervals), 1, -1):
            prev_k = back[idx][curr]
            if prev_k is None:
                break
            curr = prev_k

        chosen_d, chosen_p, _ = curr
        _, n_in_0, n_out_0 = future_intervals[0]
        trans0 = self.tm.evaluate_transition(cur_n, cur_d, cur_p, n_in_0, n_out_0)
        prob0, cost0 = trans0.get((chosen_d, chosen_p), (1.0, 0.0))
        return (chosen_d, chosen_p), prob0, cost0
