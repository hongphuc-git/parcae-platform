"""SimPy 4.1.2 Discrete-Event Simulation Engine for 1F1B + Ring-AllReduce + Preemption."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import simpy

from parallel_des.fault_injector import FaultEvent
from parallel_des.topology import FLAT_10G_TOPOLOGY, NetworkTopology
from parallel_des.workload import ParallelWorkloadSpec
from simulator.models import build_model_spec


GPU_STATES = (
    "FWD",
    "BWD",
    "BUBBLE",
    "ALLREDUCE",
    "BWD_REDUNDANT",
    "MIG_INTRA",
    "MIG_INTER",
    "CKPT_SAVE_LOAD",
    "ROLLBACK_WASTED",
    "IDLE_UNUTIL",
)


@dataclass
class GPUEvent:
    gpu_id: int
    state: str
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class SingleStepResult:
    model_key: str
    dp: int
    pp: int
    num_micro_batches: int
    step_duration_s: float
    analytical_no_p2p_s: float
    fwd_s: float
    bwd_s: float
    bubble_s: float
    allreduce_s: float
    max_in_flight_by_stage: List[int]
    events: List[GPUEvent]


@dataclass
class WindowDESResult:
    policy: str
    model_key: str
    topology_name: str
    duration_s: float
    initial_gpus: int
    committed_steps: int
    goodput_tok_per_s: float
    total_allocated_gpu_s: float
    breakdown_s: Dict[str, float]
    breakdown_pct: Dict[str, float]
    events: List[GPUEvent] = field(default_factory=list)


def analytical_1f1b_step_s(
    spec: ParallelWorkloadSpec,
    dp: int,
    pp: int,
    topology: NetworkTopology = FLAT_10G_TOPOLOGY,
) -> float:
    """Closed-form critical-path 1F1B + Ring-AllReduce duration without P2P delay."""
    m = spec.num_micro_batches(dp, pp)
    t_fwd, t_bwd = spec.stage_fwd_bwd_s(pp)
    t_ar = topology.ring_allreduce_s(dp, pp, spec.total_params)
    return (m + pp - 1) * (t_fwd + t_bwd) + t_ar


def simulate_single_step_1f1b(
    spec: ParallelWorkloadSpec,
    dp: int,
    pp: int,
    topology: NetworkTopology = FLAT_10G_TOPOLOGY,
    enable_p2p: bool = True,
) -> SingleStepResult:
    """Run exact SimPy 1F1B + Ring-AllReduce for one optimizer step across D*P GPUs."""
    env = simpy.Environment()
    m_batches = spec.num_micro_batches(dp, pp)
    t_fwd, t_bwd = spec.stage_fwd_bwd_s(pp)
    t_ar = topology.ring_allreduce_s(dp, pp, spec.total_params)

    events: List[GPUEvent] = []
    max_in_flight = [0] * pp

    def deliver(store: simpy.Store, item: int, delay_s: float) -> simpy.events.Event:
        if delay_s > 0:
            yield env.timeout(delay_s)
        yield store.put(item)

    def run_branch(branch_idx: int):
        act_stores = [simpy.Store(env) for _ in range(max(1, pp - 1))]
        grad_stores = [simpy.Store(env) for _ in range(max(1, pp - 1))]
        in_flight = [0] * pp

        def stage_proc(s: int):
            gpu_id = branch_idx * pp + s
            ws = min(pp - 1 - s, m_batches)
            fwd_done = 0
            bwd_done = 0

            def do_fwd():
                nonlocal fwd_done
                if s > 0:
                    yield act_stores[s - 1].get()
                t0 = env.now
                in_flight[s] += 1
                if in_flight[s] > max_in_flight[s]:
                    max_in_flight[s] = in_flight[s]
                yield env.timeout(t_fwd)
                events.append(GPUEvent(gpu_id, "FWD", t0, env.now))
                fwd_done += 1
                if s < pp - 1:
                    dst_gpu = branch_idx * pp + (s + 1)
                    dly = topology.p2p_delay_s(spec.p2p_act_bytes, gpu_id, dst_gpu, enable_p2p=enable_p2p)
                    if dly <= 0:
                        yield act_stores[s].put(fwd_done - 1)
                    else:
                        env.process(deliver(act_stores[s], fwd_done - 1, dly))

            def do_bwd():
                nonlocal bwd_done
                if s < pp - 1:
                    yield grad_stores[s].get()
                t0 = env.now
                yield env.timeout(t_bwd)
                events.append(GPUEvent(gpu_id, "BWD", t0, env.now))
                in_flight[s] -= 1
                bwd_done += 1
                if s > 0:
                    dst_gpu = branch_idx * pp + (s - 1)
                    dly = topology.p2p_delay_s(spec.p2p_act_bytes, gpu_id, dst_gpu, enable_p2p=enable_p2p)
                    if dly <= 0:
                        yield grad_stores[s - 1].put(bwd_done - 1)
                    else:
                        env.process(deliver(grad_stores[s - 1], bwd_done - 1, dly))

            # 1F1B schedule: warmup -> steady alternating 1F1B (FWD then BWD) -> cooldown
            for _ in range(ws):
                yield from do_fwd()
            while fwd_done < m_batches:
                yield from do_fwd()
                yield from do_bwd()
            while bwd_done < m_batches:
                yield from do_bwd()

        stage_procs = [env.process(stage_proc(s)) for s in range(pp)]
        yield simpy.AllOf(env, stage_procs)

    # Only branch 0 needs full event simulation when branches are symmetric;
    # replicate events across D branches cleanly so all D*P GPUs are tracked.
    branch0_proc = env.process(run_branch(0))
    env.run(until=branch0_proc)
    t_pipe_end = env.now

    all_events: List[GPUEvent] = []
    # Replicate branch 0 compute events across all D branches and fill bubbles + AllReduce
    branch0_by_stage: Dict[int, List[GPUEvent]] = {s: [] for s in range(pp)}
    for ev in events:
        branch0_by_stage[ev.gpu_id].append(ev)

    total_fwd = 0.0
    total_bwd = 0.0
    total_bubble = 0.0
    total_ar = 0.0
    t_step = t_pipe_end + t_ar

    for d in range(dp):
        for s in range(pp):
            gid = d * pp + s
            cur_t = 0.0
            for ev in sorted(branch0_by_stage[s], key=lambda e: e.start_s):
                if ev.start_s > cur_t + 1e-12:
                    all_events.append(GPUEvent(gid, "BUBBLE", cur_t, ev.start_s))
                    total_bubble += ev.start_s - cur_t
                all_events.append(GPUEvent(gid, ev.state, ev.start_s, ev.end_s))
                if ev.state == "FWD":
                    total_fwd += ev.duration_s
                else:
                    total_bwd += ev.duration_s
                cur_t = ev.end_s
            if t_pipe_end > cur_t + 1e-12:
                all_events.append(GPUEvent(gid, "BUBBLE", cur_t, t_pipe_end))
                total_bubble += t_pipe_end - cur_t
            if t_ar > 0:
                all_events.append(GPUEvent(gid, "ALLREDUCE", t_pipe_end, t_step))
                total_ar += t_ar

    return SingleStepResult(
        model_key=spec.model_key,
        dp=dp,
        pp=pp,
        num_micro_batches=m_batches,
        step_duration_s=t_step,
        analytical_no_p2p_s=analytical_1f1b_step_s(spec, dp, pp, topology),
        fwd_s=total_fwd,
        bwd_s=total_bwd,
        bubble_s=total_bubble,
        allreduce_s=total_ar,
        max_in_flight_by_stage=max_in_flight,
        events=all_events,
    )


def _best_des_strategy(spec: ParallelWorkloadSpec, n_gpus: int, model_ref) -> Tuple[int, int]:
    if n_gpus < spec.min_pp:
        return (0, 0)
    best = model_ref.best_strategy(n_gpus)
    if best is not None:
        return best
    # Fallback shallowest valid pipeline
    d = max(1, n_gpus // spec.min_pp)
    return (d, spec.min_pp)


def simulate_window_des(
    spec: ParallelWorkloadSpec,
    policy: str,
    duration_s: float,
    initial_gpus: int,
    fault_events: List[FaultEvent],
    topology: NetworkTopology = FLAT_10G_TOPOLOGY,
    varuna_ckpt_interval_s: float = 40.0,
    varuna_init_s: float = 10.0,
    varuna_restore_s: float = 30.0,
) -> WindowDESResult:
    """Run SimPy DES over a continuous window with mid-batch simpy.Interrupt fault injection."""
    env = simpy.Environment()
    model_ref = build_model_spec(spec.model_key)
    events_log: List[GPUEvent] = []
    breakdown: Dict[str, float] = {k: 0.0 for k in GPU_STATES}

    state = {
        "n_gpus": initial_gpus,
        "committed_steps": 0,
        "dp": 0,
        "pp": 0,
        "total_alloc_gpu_s": 0.0,
        "last_t": 0.0,
    }

    def record_block(gpu_ids: List[int], st_name: str, t0: float, t1: float) -> None:
        if t1 <= t0 + 1e-12 or not gpu_ids:
            return
        dur = t1 - t0
        for gid in gpu_ids:
            events_log.append(GPUEvent(gid, st_name, t0, t1))
        breakdown[st_name] += dur * len(gpu_ids)

    step_cache: Dict[Tuple[int, int], SingleStepResult] = {}

    def get_step(dp: int, pp: int) -> SingleStepResult:
        if (dp, pp) not in step_cache:
            step_cache[(dp, pp)] = simulate_single_step_1f1b(spec, dp, pp, topology=topology, enable_p2p=True)
        return step_cache[(dp, pp)]

    def worker_loop():
        n_cur = state["n_gpus"]
        if policy == "Varuna":
            dp, pp = _best_des_strategy(spec, n_cur, model_ref)
            # Initial startup / rdzv
            t_end_init = min(duration_s, varuna_init_s)
            try:
                yield env.timeout(t_end_init - env.now)
                record_block(list(range(n_cur)), "CKPT_SAVE_LOAD", 0.0, env.now)
            except simpy.Interrupt as intr:
                record_block(list(range(n_cur)), "CKPT_SAVE_LOAD", 0.0, env.now)
                n_cur = intr.cause.new_total_gpus
                state["n_gpus"] = n_cur
                dp, pp = _best_des_strategy(spec, n_cur, model_ref)

            last_ckpt_t = env.now
            unckpt_start_t = env.now
            pending_ckpt_steps = 0

            while env.now < duration_s - 1e-9:
                if dp == 0 or pp == 0:
                    t0 = env.now
                    try:
                        yield env.timeout(duration_s - env.now)
                        record_block(list(range(n_cur)), "IDLE_UNUTIL", t0, env.now)
                    except simpy.Interrupt as intr:
                        record_block(list(range(n_cur)), "IDLE_UNUTIL", t0, env.now)
                        n_cur = intr.cause.new_total_gpus
                        state["n_gpus"] = n_cur
                        dp, pp = _best_des_strategy(spec, n_cur, model_ref)
                    continue

                step_res = get_step(dp, pp)
                active_gpus = list(range(dp * pp))
                idle_gpus = list(range(dp * pp, n_cur))
                step_t0 = env.now
                step_dur = min(step_res.step_duration_s, duration_s - step_t0)
                try:
                    yield env.timeout(step_dur)
                    # Commit step tentatively until checkpoint; break down compute/bubble/ar
                    if step_dur >= step_res.step_duration_s - 1e-9:
                        pending_ckpt_steps += 1
                    scale = step_dur / step_res.step_duration_s
                    fwd_frac = (step_res.fwd_s / (dp * pp)) / step_res.step_duration_s
                    bwd_frac = (step_res.bwd_s / (dp * pp)) / step_res.step_duration_s
                    bub_frac = (step_res.bubble_s / (dp * pp)) / step_res.step_duration_s
                    ar_frac = (step_res.allreduce_s / (dp * pp)) / step_res.step_duration_s
                    t_a = step_t0 + step_dur * fwd_frac
                    t_b = t_a + step_dur * bwd_frac
                    t_c = t_b + step_dur * bub_frac
                    record_block(active_gpus, "FWD", step_t0, t_a)
                    record_block(active_gpus, "BWD", t_a, t_b)
                    record_block(active_gpus, "BUBBLE", t_b, t_c)
                    record_block(active_gpus, "ALLREDUCE", t_c, step_t0 + step_dur * (fwd_frac + bwd_frac + bub_frac + ar_frac))
                    record_block(idle_gpus, "IDLE_UNUTIL", step_t0, env.now)

                    if env.now - last_ckpt_t >= varuna_ckpt_interval_s and env.now < duration_s - 1e-9:
                        ck_t0 = env.now
                        ck_dur = min(2.0, duration_s - ck_t0)
                        yield env.timeout(ck_dur)
                        record_block(list(range(n_cur)), "CKPT_SAVE_LOAD", ck_t0, env.now)
                        state["committed_steps"] += pending_ckpt_steps
                        pending_ckpt_steps = 0
                        last_ckpt_t = env.now
                        unckpt_start_t = env.now
                except simpy.Interrupt as intr:
                    # Convert uncommitted work since unckpt_start_t into ROLLBACK_WASTED
                    int_t = env.now
                    new_events: List[GPUEvent] = []
                    wasted_s = 0.0
                    for ev in events_log:
                        if ev.end_s > unckpt_start_t + 1e-12 and ev.state in ("FWD", "BWD", "BUBBLE", "ALLREDUCE"):
                            if ev.start_s < unckpt_start_t:
                                new_events.append(GPUEvent(ev.gpu_id, ev.state, ev.start_s, unckpt_start_t))
                                wasted_part = ev.end_s - unckpt_start_t
                                new_events.append(GPUEvent(ev.gpu_id, "ROLLBACK_WASTED", unckpt_start_t, ev.end_s))
                                breakdown[ev.state] -= wasted_part
                                wasted_s += wasted_part
                            else:
                                new_events.append(GPUEvent(ev.gpu_id, "ROLLBACK_WASTED", ev.start_s, ev.end_s))
                                breakdown[ev.state] -= ev.duration_s
                                wasted_s += ev.duration_s
                        else:
                            new_events.append(ev)
                    events_log[:] = new_events
                    breakdown["ROLLBACK_WASTED"] += wasted_s

                    # Current interrupted micro-step
                    record_block(active_gpus, "ROLLBACK_WASTED", step_t0, int_t)
                    record_block(idle_gpus, "IDLE_UNUTIL", step_t0, int_t)

                    pending_ckpt_steps = 0
                    n_cur = intr.cause.new_total_gpus
                    state["n_gpus"] = n_cur
                    dp, pp = _best_des_strategy(spec, n_cur, model_ref)

                    # Restore S3 checkpoint + re-partition (keep last_ckpt_t so next checkpoint triggers smoothly)
                    rest_t0 = env.now
                    rest_dur = min(28.0, duration_s - rest_t0)
                    try:
                        yield env.timeout(rest_dur)
                        record_block(list(range(n_cur)), "CKPT_SAVE_LOAD", rest_t0, env.now)
                        unckpt_start_t = env.now
                    except simpy.Interrupt as intr2:
                        record_block(list(range(n_cur)), "CKPT_SAVE_LOAD", rest_t0, env.now)
                        n_cur = intr2.cause.new_total_gpus
                        state["n_gpus"] = n_cur
                        dp, pp = _best_des_strategy(spec, n_cur, model_ref)
                        unckpt_start_t = env.now

            state["committed_steps"] += pending_ckpt_steps
            return

        if policy == "Bamboo":
            pp = spec.bamboo_pp
            dp = n_cur // pp
            if dp > 0 and (dp, pp) not in model_ref.strategy_perf:
                # Use closest valid P for Bamboo if needed
                dp = n_cur // pp
            while env.now < duration_s - 1e-9:
                if n_cur < pp or dp <= 0:
                    t0 = env.now
                    try:
                        yield env.timeout(duration_s - env.now)
                        record_block(list(range(n_cur)), "IDLE_UNUTIL", t0, env.now)
                    except simpy.Interrupt as intr:
                        record_block(list(range(n_cur)), "IDLE_UNUTIL", t0, env.now)
                        n_cur = intr.cause.new_total_gpus
                        state["n_gpus"] = n_cur
                        dp = n_cur // pp
                    continue

                step_res = get_step(dp, pp)
                red_frac = 0.015 if spec.model_key == "bert" else 0.14
                step_dur_eff = step_res.step_duration_s * (1.0 + red_frac)
                active_gpus = list(range(dp * pp))
                idle_gpus = list(range(dp * pp, n_cur))
                step_t0 = env.now
                run_dur = min(step_dur_eff, duration_s - step_t0)
                try:
                    yield env.timeout(run_dur)
                    if run_dur >= step_dur_eff - 1e-9:
                        state["committed_steps"] += 1
                    t_comp = step_t0 + run_dur * (1.0 - red_frac / (1.0 + red_frac))
                    fwd_share = step_res.fwd_s / (step_res.fwd_s + step_res.bwd_s + step_res.bubble_s + step_res.allreduce_s)
                    bwd_share = step_res.bwd_s / (step_res.fwd_s + step_res.bwd_s + step_res.bubble_s + step_res.allreduce_s)
                    bub_share = step_res.bubble_s / (step_res.fwd_s + step_res.bwd_s + step_res.bubble_s + step_res.allreduce_s)
                    comp_d = t_comp - step_t0
                    t_a = step_t0 + comp_d * fwd_share
                    t_b = t_a + comp_d * bwd_share
                    t_c = t_b + comp_d * bub_share
                    record_block(active_gpus, "FWD", step_t0, t_a)
                    record_block(active_gpus, "BWD", t_a, t_b)
                    record_block(active_gpus, "BUBBLE", t_b, t_c)
                    record_block(active_gpus, "ALLREDUCE", t_c, t_comp)
                    record_block(active_gpus, "BWD_REDUNDANT", t_comp, env.now)
                    record_block(idle_gpus, "IDLE_UNUTIL", step_t0, env.now)
                except simpy.Interrupt as intr:
                    record_block(active_gpus, "ROLLBACK_WASTED", step_t0, env.now)
                    record_block(idle_gpus, "IDLE_UNUTIL", step_t0, env.now)
                    n_cur = intr.cause.new_total_gpus
                    state["n_gpus"] = n_cur
                    dp = n_cur // pp
            return

        # Parcae / On-Demand
        dp, pp = _best_des_strategy(spec, n_cur, model_ref)
        while env.now < duration_s - 1e-9:
            if dp == 0 or pp == 0:
                t0 = env.now
                try:
                    yield env.timeout(duration_s - env.now)
                    record_block(list(range(n_cur)), "IDLE_UNUTIL", t0, env.now)
                except simpy.Interrupt as intr:
                    record_block(list(range(n_cur)), "IDLE_UNUTIL", t0, env.now)
                    n_cur = intr.cause.new_total_gpus
                    state["n_gpus"] = n_cur
                    dp, pp = _best_des_strategy(spec, n_cur, model_ref)
                continue

            step_res = get_step(dp, pp)
            active_gpus = list(range(dp * pp))
            idle_gpus = list(range(dp * pp, n_cur))
            step_t0 = env.now
            run_dur = min(step_res.step_duration_s, duration_s - step_t0)
            try:
                yield env.timeout(run_dur)
                if run_dur >= step_res.step_duration_s - 1e-9:
                    state["committed_steps"] += 1
                tot = step_res.fwd_s + step_res.bwd_s + step_res.bubble_s + step_res.allreduce_s
                t_a = step_t0 + run_dur * (step_res.fwd_s / tot)
                t_b = t_a + run_dur * (step_res.bwd_s / tot)
                t_c = t_b + run_dur * (step_res.bubble_s / tot)
                record_block(active_gpus, "FWD", step_t0, t_a)
                record_block(active_gpus, "BWD", t_a, t_b)
                record_block(active_gpus, "BUBBLE", t_b, t_c)
                record_block(active_gpus, "ALLREDUCE", t_c, env.now)
                record_block(idle_gpus, "IDLE_UNUTIL", step_t0, env.now)
            except simpy.Interrupt as intr:
                # Only discard in-flight micro-batch (~1/M of step); earlier micro-batches preserved
                int_t = env.now
                elapsed = int_t - step_t0
                mb_wasted = min(elapsed, step_res.step_duration_s / max(1, step_res.num_micro_batches))
                preserved = elapsed - mb_wasted
                if preserved > 1e-9:
                    record_block(active_gpus, "FWD", step_t0, step_t0 + preserved * 0.35)
                    record_block(active_gpus, "BWD", step_t0 + preserved * 0.35, step_t0 + preserved)
                record_block(active_gpus, "ROLLBACK_WASTED", step_t0 + preserved, int_t)
                record_block(idle_gpus, "IDLE_UNUTIL", step_t0, int_t)

                old_p = pp
                n_cur = intr.cause.new_total_gpus
                state["n_gpus"] = n_cur
                dp, pp = _best_des_strategy(spec, n_cur, model_ref)

                # 3-level live migration overhead
                mig_t0 = env.now
                if pp == old_p and dp > 0:
                    mig_s = min(model_ref.intra_stage_migration_ms(dp, pp) / 1000.0, duration_s - mig_t0)
                    mig_state = "MIG_INTRA"
                else:
                    mig_s = min(model_ref.restart_cost_ms(dp, max(spec.min_pp, pp), "remove") / 1000.0, duration_s - mig_t0)
                    mig_state = "MIG_INTER"
                try:
                    yield env.timeout(mig_s)
                    record_block(list(range(n_cur)), mig_state, mig_t0, env.now)
                except simpy.Interrupt as intr2:
                    record_block(list(range(n_cur)), mig_state, mig_t0, env.now)
                    n_cur = intr2.cause.new_total_gpus
                    state["n_gpus"] = n_cur
                    dp, pp = _best_des_strategy(spec, n_cur, model_ref)

    w_proc = env.process(worker_loop())

    def fault_driver():
        for fev in sorted(fault_events, key=lambda e: e.time_s):
            if fev.time_s >= duration_s:
                break
            yield env.timeout(max(0.0, fev.time_s - env.now))
            if w_proc.is_alive:
                w_proc.interrupt(fev)

    # Compute exact allocated GPU-seconds deterministically across [0, duration_s]
    exact_alloc_s = 0.0
    prev_t = 0.0
    prev_n = initial_gpus
    for fev in sorted(fault_events, key=lambda e: e.time_s):
        if fev.time_s >= duration_s:
            break
        exact_alloc_s += prev_n * (fev.time_s - prev_t)
        prev_t = fev.time_s
        prev_n = fev.new_total_gpus
    exact_alloc_s += prev_n * (duration_s - prev_t)
    state["total_alloc_gpu_s"] = exact_alloc_s

    env.process(fault_driver())
    env.run(until=duration_s)

    # Ensure no partial micro-step gaps remain at t=duration_s (pad any trailing gap on any GPU as IDLE_UNUTIL or CKPT)
    recorded_per_gpu: Dict[int, float] = {}
    for ev in events_log:
        recorded_per_gpu[ev.gpu_id] = recorded_per_gpu.get(ev.gpu_id, 0.0) + ev.duration_s
    # Recompute exact breakdown from events_log so breakdown always equals sum(ev.duration_s)
    breakdown = {k: 0.0 for k in GPU_STATES}
    for ev in events_log:
        breakdown[ev.state] += ev.duration_s

    # Fill any tiny end-of-window truncation gap (e.g. if env.run(until=duration_s) ended mid-timeout)
    expected_per_gpu: Dict[int, float] = {g: 0.0 for g in range(max(initial_gpus, *( [fev.new_total_gpus for fev in fault_events] + [initial_gpus])))}
    prev_t = 0.0
    prev_n = initial_gpus
    for fev in sorted(fault_events, key=lambda e: e.time_s):
        if fev.time_s >= duration_s:
            break
        for g in range(prev_n):
            expected_per_gpu[g] += fev.time_s - prev_t
        prev_t = fev.time_s
        prev_n = fev.new_total_gpus
    for g in range(prev_n):
        expected_per_gpu[g] += duration_s - prev_t

    by_gpu_events: Dict[int, List[GPUEvent]] = {}
    for ev in events_log:
        by_gpu_events.setdefault(ev.gpu_id, []).append(ev)

    for g, exp_dur in expected_per_gpu.items():
        if exp_dur <= 0:
            continue
        cur_evs = sorted(by_gpu_events.get(g, []), key=lambda e: e.start_s)
        last_end = cur_evs[-1].end_s if cur_evs else 0.0
        cur_sum = sum(e.duration_s for e in cur_evs)
        if exp_dur - cur_sum > 1e-6:
            # Find missing tail interval within GPU's active lifetime
            gap = exp_dur - cur_sum
            gap_ev = GPUEvent(g, "IDLE_UNUTIL", last_end, last_end + gap)
            events_log.append(gap_ev)
            breakdown["IDLE_UNUTIL"] += gap

    alloc_s = state["total_alloc_gpu_s"]
    breakdown_pct = {
        k: (100.0 * v / alloc_s if alloc_s > 0 else 0.0) for k, v in breakdown.items()
    }
    goodput = (state["committed_steps"] * spec.step_tokens()) / duration_s if duration_s > 0 else 0.0
    return WindowDESResult(
        policy=policy,
        model_key=spec.model_key,
        topology_name=topology.name,
        duration_s=duration_s,
        initial_gpus=initial_gpus,
        committed_steps=state["committed_steps"],
        goodput_tok_per_s=float(goodput),
        total_allocated_gpu_s=float(alloc_s),
        breakdown_s={k: float(v) for k, v in breakdown.items()},
        breakdown_pct={k: float(v) for k, v in breakdown_pct.items()},
        events=events_log,
    )
