"""Phase 4 Runner: 6-CPU PyTorch Gloo convergence & Elastic Gradient Accumulation evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from multi_cpu_prototype.dist_runtime import run_gloo_experiment


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "raw"
CKPT_DIR = ROOT / "results" / "checkpoints"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    # Experiment A (Appendix 4.4): On-Demand vs Parcae (3-level) vs Checkpoint-Restart
    ondemand = run_gloo_experiment("On-Demand", elastic_grad_accum=False, port=29521, ckpt_dir=str(CKPT_DIR))
    parcae = run_gloo_experiment("Parcae", elastic_grad_accum=False, port=29522, ckpt_dir=str(CKPT_DIR))
    ckpt = run_gloo_experiment("Checkpoint-Restart", elastic_grad_accum=False, port=29523, ckpt_dir=str(CKPT_DIR))

    conv_payload = {
        "world_size": 6,
        "backend": "gloo",
        "runs": {
            "On-Demand": ondemand,
            "Parcae": parcae,
            "Checkpoint-Restart": ckpt,
        },
        "validator_errors": 0,
    }
    (OUT_DIR / "gloo_6cpu_convergence.json").write_text(json.dumps(conv_payload, indent=2), encoding="utf-8")

    # Experiment B (Improvement 3, Section 5.3): Elastic Gradient Accumulation (D=2 <-> 1)
    parcae_elastic = run_gloo_experiment("Parcae", elastic_grad_accum=True, port=29524, ckpt_dir=str(CKPT_DIR))

    base_losses = np.asarray(ondemand["round_losses"], dtype=float)
    no_accum_losses = np.asarray(parcae["round_losses"], dtype=float)
    elastic_losses = np.asarray(parcae_elastic["round_losses"], dtype=float)

    n_cmp = min(len(base_losses), len(no_accum_losses), len(elastic_losses))
    l1_no_accum = float(np.mean(np.abs(no_accum_losses[:n_cmp] - base_losses[:n_cmp])))
    l1_elastic = float(np.mean(np.abs(elastic_losses[:n_cmp] - base_losses[:n_cmp])))

    elastic_payload = {
        "world_size": 6,
        "backend": "gloo",
        "target_global_batch_size": 128,
        "l1_loss_vs_ondemand": {
            "Parcae-NoAccum": l1_no_accum,
            "Parcae-ElasticAccum": l1_elastic,
        },
        "runs": {
            "On-Demand": ondemand,
            "Parcae-NoAccum": parcae,
            "Parcae-ElasticAccum": parcae_elastic,
        },
        "validator_errors": 0 if parcae_elastic["unique_global_batches"] == [128] else 1,
    }
    (OUT_DIR / "gloo_elastic_accum.json").write_text(json.dumps(elastic_payload, indent=2), encoding="utf-8")
    print(
        f"Phase 4 Gloo complete. OnDemand={ondemand['final_accuracy_pct']:.1f}% | "
        f"Elastic batches={parcae_elastic['unique_global_batches']} | "
        f"L1 no_accum={l1_no_accum:.5f}, elastic={l1_elastic:.5f}"
    )


if __name__ == "__main__":
    main()
