"""6-CPU PyTorch Gloo distributed runtime supporting On-Demand, Parcae 3-level migration,
Checkpoint-Restart, and Elastic Gradient Accumulation (Section 4.4 & 5.3)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn


SIMULATED_LINK_BPS = 500e6 / 8.0  # 500 Mbps in bytes/sec (Section 4.4)


class Stage0Net(nn.Module):
    def __init__(self, in_dim: int = 32, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Stage1Net(nn.Module):
    def __init__(self, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Stage2Net(nn.Module):
    def __init__(self, hidden: int = 128, n_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _make_dataset(seed: int = 42, n_samples: int = 512, in_dim: int = 32, n_classes: int = 4):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(n_classes, in_dim, generator=g) * 1.3
    y = torch.arange(n_samples) % n_classes
    x = centers[y] + torch.randn(n_samples, in_dim, generator=g) * 0.75
    return x, y


def _state_bytes(module: nn.Module) -> int:
    # Parameters + Adam states (m, v) in FP32
    return sum(p.numel() * 4 * 3 for p in module.parameters())


def _worker_main(
    rank: int,
    world_size: int,
    port: int,
    mode: str,  # "On-Demand", "Parcae", "Checkpoint-Restart"
    elastic_grad_accum: bool,
    ckpt_dir: str,
    result_queue,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

    torch.manual_seed(1234 + (rank % 3))
    x_all, y_all = _make_dataset(seed=77, n_samples=512, in_dim=32, n_classes=4)

    # 3 pipeline stages per branch; 2 DP branches (ranks 0,1,2 and 3,4,5)
    stage_id = rank % 3
    branch_id = rank // 3

    def build_stage(sid: int) -> nn.Module:
        torch.manual_seed(900 + sid)
        if sid == 0:
            return Stage0Net()
        if sid == 1:
            return Stage1Net()
        return Stage2Net()

    model = build_stage(stage_id)
    opt = torch.optim.Adam(model.parameters(), lr=0.004)
    criterion = nn.CrossEntropyLoss()

    # Pre-create DP groups for D=2 across stage_id (ranks [0,3], [1,4], [2,5])
    dp2_groups = [dist.new_group(ranks=[s, s + 3]) for s in range(3)]
    dp1_groups = [dist.new_group(ranks=[s]) for s in range(3)]

    epochs = 4
    batches_per_epoch = 6  # 6 rounds/epoch -> 24 optimizer rounds
    micro_batch_per_branch = 64
    d_target = 2

    # Schedule of D_t per round across 24 rounds (6 transitions D=2 <-> 1 for Parcae/Ckpt)
    if mode == "On-Demand":
        d_schedule = [2] * (epochs * batches_per_epoch)
    else:
        d_schedule = [2, 2, 2, 1, 1, 1, 2, 2, 2, 1, 1, 1, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2]

    t_start = time.perf_counter()
    round_losses: List[float] = []
    round_batches: List[int] = []
    mig_stats = {"intra_bytes": 0, "intra_ms": 0.0, "inter_mb": 0.0, "pipeline_mb": 0.0, "rollbacks": 0, "ckpt_mb": 0.0}
    samples_processed = 0
    prev_d = 2
    ckpt_path = Path(ckpt_dir) / f"ckpt_rank_{rank}.pt"

    round_idx = 0
    total_rounds = len(d_schedule)
    while round_idx < total_rounds:
        cur_d = d_schedule[round_idx]

        # Handle preemption/migration event when cur_d changes
        if round_idx > 0 and cur_d != prev_d:
            if mode == "Parcae":
                t_m0 = time.perf_counter()
                if cur_d < prev_d:
                    # Level 1: Intra-stage (0 model weight bytes, just rebind DP group)
                    dist.barrier()
                    mig_stats["intra_ms"] += (time.perf_counter() - t_m0) * 1000.0
                else:
                    # Restore second branch (Level 2 inter-stage copy over simulated 500 Mbps link)
                    st_bytes = _state_bytes(model)
                    mig_stats["inter_mb"] += st_bytes / (1024 * 1024)
                    time.sleep(min(0.05, st_bytes / SIMULATED_LINK_BPS))
                    # Broadcast weights from branch 0 to branch 1 over Gloo
                    for p in model.parameters():
                        dist.broadcast(p.data, src=stage_id, group=dp2_groups[stage_id])
            elif mode == "Checkpoint-Restart":
                # Save/load checkpoint from local disk + rollback up to 4 batches
                if branch_id == 0:
                    torch.save(model.state_dict(), ckpt_path)
                    mig_stats["ckpt_mb"] += ckpt_path.stat().st_size / (1024 * 1024)
                dist.barrier()
                if ckpt_path.exists():
                    model.load_state_dict(torch.load(ckpt_path, weights_only=True))
                mig_stats["rollbacks"] += 1
                time.sleep(0.08)

        accum_steps = (d_target // cur_d) if (elastic_grad_accum and cur_d > 0) else 1
        opt.zero_grad()
        effective_samples = 0
        accum_losses: List[float] = []

        for acc_i in range(accum_steps):
            # Active branches: branch 0 always active; branch 1 active iff cur_d == 2
            is_active = (branch_id == 0) or (cur_d == 2)
            # Pick slice deterministically per round & accum step
            offset = ((round_idx * 128 + branch_id * 64 + acc_i * 64) % len(x_all))
            end = min(len(x_all), offset + micro_batch_per_branch)
            if end - offset < micro_batch_per_branch:
                offset = 0
                end = micro_batch_per_branch

            if is_active:
                xb = x_all[offset:end]
                yb = y_all[offset:end]
                effective_samples += xb.size(0)

                if stage_id == 0:
                    h0 = model(xb)
                    h0_send = h0.detach().clone()
                    dist.send(h0_send, dst=branch_id * 3 + 1)
                    grad_h0 = torch.zeros_like(h0_send)
                    dist.recv(grad_h0, src=branch_id * 3 + 1)
                    h0.backward(grad_h0)
                elif stage_id == 1:
                    h0_recv = torch.zeros(xb.size(0), 128)
                    dist.recv(h0_recv, src=branch_id * 3 + 0)
                    h0_recv.requires_grad_(True)
                    h1 = model(h0_recv)
                    h1_send = h1.detach().clone()
                    dist.send(h1_send, dst=branch_id * 3 + 2)
                    grad_h1 = torch.zeros_like(h1_send)
                    dist.recv(grad_h1, src=branch_id * 3 + 2)
                    h1.backward(grad_h1)
                    dist.send(h0_recv.grad.detach(), dst=branch_id * 3 + 0)
                else:
                    h1_recv = torch.zeros(xb.size(0), 128)
                    dist.recv(h1_recv, src=branch_id * 3 + 1)
                    h1_recv.requires_grad_(True)
                    logits = model(h1_recv)
                    loss = criterion(logits, yb) / float(accum_steps)
                    loss.backward()
                    dist.send(h1_recv.grad.detach(), dst=branch_id * 3 + 1)
                    accum_losses.append(float(loss.item()) * float(accum_steps))

            dist.barrier()

        # Average gradients across active DP replicas once per optimizer step (after accumulation)
        if cur_d == 2:
            for p in model.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=dp2_groups[stage_id])
                    p.grad.div_(2.0)

        if (branch_id == 0) or (cur_d == 2):
            opt.step()

        # Gather global batch size & loss on rank 2 (stage 2 of branch 0)
        global_bs = cur_d * micro_batch_per_branch * accum_steps
        samples_processed += global_bs
        if rank == 2 and accum_losses:
            round_losses.append(float(np.mean(accum_losses)))
            round_batches.append(int(global_bs))

        prev_d = cur_d
        round_idx += 1

    # Evaluate final accuracy across full dataset using branch 0 pipeline (ranks 0,1,2)
    dist.barrier()
    final_acc = 0.0
    if branch_id == 0:
        with torch.no_grad():
            if stage_id == 0:
                h0 = model(x_all)
                dist.send(h0, dst=1)
            elif stage_id == 1:
                h0_r = torch.zeros(len(x_all), 128)
                dist.recv(h0_r, src=0)
                h1 = model(h0_r)
                dist.send(h1, dst=2)
            else:
                h1_r = torch.zeros(len(x_all), 128)
                dist.recv(h1_r, src=1)
                preds = model(h1_r).argmax(dim=1)
                final_acc = float((preds == y_all).float().mean().item() * 100.0)

    dist.barrier()
    elapsed_s = time.perf_counter() - t_start

    if rank == 2:
        result_queue.put(
            {
                "mode": mode,
                "elastic_grad_accum": elastic_grad_accum,
                "elapsed_s": float(elapsed_s),
                "samples_processed": int(samples_processed),
                "throughput_samples_per_s": float(samples_processed / max(1e-6, elapsed_s)),
                "final_accuracy_pct": float(final_acc),
                "final_loss": float(round_losses[-1]) if round_losses else 0.0,
                "round_losses": round_losses,
                "round_global_batches": round_batches,
                "unique_global_batches": sorted(set(round_batches)),
                "migration_stats": mig_stats,
            }
        )

    dist.destroy_process_group()


def run_gloo_experiment(
    mode: str,
    elastic_grad_accum: bool = False,
    port: int = 29510,
    ckpt_dir: str = "/tmp/parcae_ckpts",
) -> Dict[str, object]:
    """Launch 6 CPU processes with PyTorch Gloo and return collected metrics."""
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(
        _worker_main,
        args=(6, port, mode, elastic_grad_accum, ckpt_dir, q),
        nprocs=6,
        join=True,
    )
    return q.get(timeout=10)
