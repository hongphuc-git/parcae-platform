"""15-test unit & integration suite covering Macro, Micro SimPy DES, Improvements 1-3, and Gloo."""

from __future__ import annotations

import copy
import importlib.util
import math
import tempfile
import unittest
from pathlib import Path
from parallel_des.des_validator import validate_single_step_des, validate_window_des
from parallel_des.engine import analytical_1f1b_step_s, simulate_single_step_1f1b, simulate_window_des
from parallel_des.fault_injector import build_gantt_120s_schedule
from parallel_des.topology import FLAT_10G_TOPOLOGY, HIERARCHICAL_NVLINK_TOPOLOGY
from parallel_des.workload import WORKLOAD_SPECS
from simulator.adaptive_guard import simulate_parcae_guard
from simulator.models import ALL_MODEL_KEYS, build_model_spec
from simulator.optimizer import TransitionModel, adjust_parallel_configuration, compute_exact_liveput
from simulator.policies import simulate_bamboo, simulate_ondemand, simulate_parcae, simulate_varuna
from simulator.predictor import StabilizedARIMAPredictor
from simulator.traces import SpotTrace, get_trace_slice
from simulator.validator import validate_macro_run


TRACE_PATH = Path(__file__).resolve().parent.parent / "data" / "traces" / "p3trace.csv"


class TestParcaePlatform(unittest.TestCase):
    def test_01_exact_figure_3_liveput(self) -> None:
        # Example 2: {2,3} (50/branch) vs {3,2} (30/branch) on 6 GPUs
        def tput(d: int, p: int) -> float:
            if p == 3:
                return 50.0 * d
            if p == 2:
                return 30.0 * d
            return 0.0

        lp_23 = [compute_exact_liveput(2, 3, k, tput) for k in (0, 1, 2)]
        lp_32 = [compute_exact_liveput(3, 2, k, tput) for k in (0, 1, 2)]
        for a, b in zip(lp_23, [100.0, 50.0, 20.0]):
            self.assertAlmostEqual(a, b, delta=1e-6)
        for a, b in zip(lp_32, [90.0, 60.0, 36.0]):
            self.assertAlmostEqual(a, b, delta=1e-6)

    def test_02_canonical_trace_slices_stats(self) -> None:
        expected = {
            "HA_SP": 29.633,
            "HA_DP": 27.483,
            "LA_DP": 16.817,
            "LA_SP": 14.633,
            "H6_CONT": 27.961,
        }
        for name, exp_avg in expected.items():
            s = get_trace_slice(TRACE_PATH, name).summary()
            self.assertAlmostEqual(s["avg_gpus"], exp_avg, places=2)

    def test_03_all_five_models_profiles(self) -> None:
        for m_key in ALL_MODEL_KEYS:
            m = build_model_spec(m_key)
            best = m.best_strategy(32)
            self.assertIsNotNone(best)
            self.assertGreater(m.throughput_units(*best), 0.0)

    def test_04_bugfix1_no_harmful_d_expansion(self) -> None:
        resnet = build_model_spec("resnet152")
        # At N=30, (14, 2) = 2714.7 img/s > (15, 2) = 1806.3 img/s
        d, p = adjust_parallel_configuration(30, 14, 2, resnet)
        self.assertEqual((d, p), (14, 2))

    def test_05_bugfix2_direct_p2p_probability_bounded(self) -> None:
        gpt2 = build_model_spec("gpt-1.5b")
        tm = TransitionModel(gpt2, n_sim=100, seed=7)
        # On 16 GPUs running (2, 8), losing 6 GPUs can wipe out both replicas of a stage -> prob < 1.0
        res = tm.evaluate_transition(cur_n=16, cur_d=2, cur_p=8, n_in=0, n_out=6)
        for prob, _cost in res.values():
            self.assertGreaterEqual(prob, 0.0)
            self.assertLessEqual(prob, 1.0)
        self.assertTrue(any(prob < 1.0 for prob, _ in res.values()))

    def test_06_bugfix3_varuna_idle_pool_preemption(self) -> None:
        # GPT-3 6.7B uses (2, 13) = 26 GPUs on 32 GPUs (6 GPUs idle: indices 26..31)
        gpt3 = build_model_spec("gpt-6.7b")
        intervals = [[32, 32, 0]] + [[31, 0, 1]] + [[31, 0, 0]] * 5
        tr = SpotTrace(intervals, name="idle_test")
        # Across multiple seeds, at least one seed hits an idle GPU (no rollback)
        rollbacks = [simulate_varuna(gpt3, tr, seed=s).rollbacks for s in range(25)]
        self.assertIn(0, rollbacks)

    def test_07_bugfix3_bamboo_stall_and_overhead(self) -> None:
        gpt3 = build_model_spec("gpt-6.7b")
        self.assertTrue(0.15 <= gpt3.bamboo_redundant_overhead <= 0.22)
        la_sp = get_trace_slice(TRACE_PATH, "LA_SP")  # avg 14.633 < bamboo_default_pp=23
        res = simulate_bamboo(gpt3, la_sp, seed=0)
        self.assertEqual(res.goodput, 0.0)
        # When N >= 23 (e.g. HA_SP), Bamboo must account for active P=23 GPU-seconds consistently
        ha_sp = get_trace_slice(TRACE_PATH, "HA_SP")
        res_hi = simulate_bamboo(gpt3, ha_sp, seed=0)
        self.assertEqual(validate_macro_run(res_hi, gpt3, ha_sp), [])
        self.assertGreater(res_hi.goodput, 0.0)
        self.assertGreater(res_hi.effective_gpu_pct, 0.0)
        self.assertGreater(res_hi.redundant_comp_s, 0.0)

    def test_08_macro_validator_all_policies(self) -> None:
        gpt2 = build_model_spec("gpt-1.5b")
        ha_dp = get_trace_slice(TRACE_PATH, "HA_DP")
        runs = [
            simulate_ondemand(gpt2, ha_dp, seed=0),
            simulate_varuna(gpt2, ha_dp, seed=0),
            simulate_bamboo(gpt2, ha_dp, seed=0),
            simulate_parcae(gpt2, ha_dp, mode="Reactive", look_ahead=1, seed=0),
            simulate_parcae(gpt2, ha_dp, mode="Proactive", look_ahead=4, seed=0),
            simulate_parcae(gpt2, ha_dp, mode="Ideal", look_ahead=4, seed=0),
            simulate_parcae_guard(gpt2, ha_dp, look_ahead=4, seed=0),
        ]
        for r in runs:
            self.assertEqual(validate_macro_run(r, gpt2, ha_dp), [])

    def test_09_parcae_guard_strict_causality(self) -> None:
        gpt2 = build_model_spec("gpt-1.5b")
        base_intervals = [[28, 28, 0]] + [[28, 0, 0]] * 19 + [[16, 0, 12]] * 10
        alt_intervals = copy.deepcopy(base_intervals)
        for i in range(20, 30):
            alt_intervals[i] = [32, 4 if i == 20 else 0, 0]

        tr_a = SpotTrace(base_intervals, name="causal_a")
        tr_b = SpotTrace(alt_intervals, name="causal_b")
        res_a = simulate_parcae_guard(gpt2, tr_a, look_ahead=4, seed=0)
        res_b = simulate_parcae_guard(gpt2, tr_b, look_ahead=4, seed=0)

        # Decisions & cumulative units for intervals 0..19 MUST be bit-for-bit identical
        self.assertEqual(res_a.strategy_trace[:20], res_b.strategy_trace[:20])
        self.assertEqual(res_a.history_units[:20], res_b.history_units[:20])

    def test_10_arima_stabilized_bounds(self) -> None:
        pred = StabilizedARIMAPredictor(lower_bound=8, upper_bound=32)
        fc_flat = pred.predict([24] * 12, horizon=8)
        self.assertEqual(fc_flat, [24] * 8)
        fc_drop = pred.predict([32, 30, 28, 24, 20, 16, 12, 10, 8, 8, 8, 8], horizon=6)
        self.assertTrue(all(0 <= v <= 32 for v in fc_drop))

    def test_11_des_analytical_1f1b_match(self) -> None:
        configs = [
            ("bert", 16, 2), ("bert", 8, 4), ("bert", 4, 8), ("bert", 2, 16), ("bert", 1, 16),
            ("gpt-1.5b", 5, 6), ("gpt-1.5b", 4, 8), ("gpt-1.5b", 2, 16), ("gpt-1.5b", 1, 32),
        ]
        for m_key, dp, pp in configs:
            spec = WORKLOAD_SPECS[m_key]
            res = simulate_single_step_1f1b(spec, dp, pp, FLAT_10G_TOPOLOGY, enable_p2p=False)
            self.assertEqual(validate_single_step_des(res), [])
            theory = analytical_1f1b_step_s(spec, dp, pp, FLAT_10G_TOPOLOGY)
            rel_err = abs(res.step_duration_s - theory) / theory
            self.assertLess(rel_err, 1e-9)

    def test_12_des_p2p_roundtrip_wave_bert_16_2(self) -> None:
        spec = WORKLOAD_SPECS["bert"]
        no_p2p = simulate_single_step_1f1b(spec, 16, 2, FLAT_10G_TOPOLOGY, enable_p2p=False)
        with_p2p = simulate_single_step_1f1b(spec, 16, 2, FLAT_10G_TOPOLOGY, enable_p2p=True)
        tp2p = FLAT_10G_TOPOLOGY.p2p_delay_s(spec.p2p_act_bytes, 0, 1, True)
        # Multi-cycle propagation exceeds naive 2*(P-1)*tp2p boundary
        self.assertGreater(with_p2p.step_duration_s - no_p2p.step_duration_s, 2.5 * tp2p)

    def test_13_des_120s_gantt_validator(self) -> None:
        spec = WORKLOAD_SPECS["bert"]
        faults = build_gantt_120s_schedule()
        r_var = simulate_window_des(spec, "Varuna", 120.0, 8, faults, FLAT_10G_TOPOLOGY)
        r_bam = simulate_window_des(spec, "Bamboo", 120.0, 8, faults, FLAT_10G_TOPOLOGY)
        r_par = simulate_window_des(spec, "Parcae-Proactive", 120.0, 8, faults, FLAT_10G_TOPOLOGY)
        for r in (r_var, r_bam, r_par):
            self.assertEqual(validate_window_des(r), [])
        self.assertGreater(r_par.goodput_tok_per_s, r_bam.goodput_tok_per_s)
        self.assertGreater(r_par.goodput_tok_per_s, r_var.goodput_tok_per_s)

    def test_14_des_hierarchical_nvlink_reduces_allreduce(self) -> None:
        spec = WORKLOAD_SPECS["bert"]
        flat = simulate_window_des(spec, "On-Demand", 120.0, 32, [], FLAT_10G_TOPOLOGY)
        hier = simulate_window_des(spec, "On-Demand", 120.0, 32, [], HIERARCHICAL_NVLINK_TOPOLOGY)
        self.assertLess(hier.breakdown_pct["ALLREDUCE"], flat.breakdown_pct["ALLREDUCE"])
        self.assertGreater(hier.goodput_tok_per_s, flat.goodput_tok_per_s)

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "PyTorch not installed in this environment")
    def test_15_gloo_elastic_grad_accum_batch_invariance(self) -> None:
        from multi_cpu_prototype.dist_runtime import run_gloo_experiment

        with tempfile.TemporaryDirectory(prefix="parcae_test_ckpt_") as ckpt_dir:
            res = run_gloo_experiment("Parcae", elastic_grad_accum=True, port=29599, ckpt_dir=ckpt_dir)
        self.assertEqual(res["unique_global_batches"], [128])
        self.assertGreaterEqual(res["final_accuracy_pct"], 90.0)


if __name__ == "__main__":
    unittest.main()
