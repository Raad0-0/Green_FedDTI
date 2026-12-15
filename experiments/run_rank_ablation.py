"""LoRA rank ablation, fixed drop-in for ``experiments/run_rank_ablation.py``
(repo commit 7ab04b9).

Sweep r in {4, 8, 16} under the SAME federated budget as the paper
(Green__2.pdf Table 6): T=10 rounds, E=3 local epochs, K=4 clients,
batch 64, AdamW lr 1e-3, cached embeddings, independent A/B aggregation.

Fixes vs. the repo version:
  * argparse --rounds 10 --epochs 3 --seed 42 (was hardcoded 3 rounds,
    1 epoch, no seed). The seed is reset at the start of EACH rank, so
    the three ranks start from identical data order and LoRA
    initialisation and are directly comparable.
  * Metrics: PCC, SCC, Raw RMSE, Raw MAE, R2 (was PCC/SCC/RMSE only).
  * Uplink is computed from the rounds/epochs actually used
    (params x 4 bytes x 4 clients x rounds), not a hardcoded 3.
  * Uses the fixed client_train_lora (BatchNorm frozen) via the fixed
    run_federated_lora.py.
  * Saves results/lora_rank_ablation.json as a list (same top-level
    shape as before), each entry now also carrying mae/r2/rounds/epochs/seed.

NOTE: the PDF's Table 6 (r=8: PCC 0.8519, RMSE 1.4703) does NOT match
the PDF's Table 2 for the same r=8 run (0.8485 / 1.5634) and does not
match the repo's 3-round rank sweep either (0.8436 / 1.5346). It came
from a different file-based table. This re-run is the honest sweep:
report whatever it measures, do not force it to match Table 6.

Run from the repo root:
    python experiments/run_rank_ablation.py --rounds 10 --epochs 3 --seed 42
"""

import argparse
import copy
import json
import random
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.run_federated_lora import (  # noqa: E402
    CLIENT_CONFIGS,
    CachedEmbeddingDataset,
    client_train_lora,
    evaluate_cached,
    set_seed,
)
from src.lora import LoRAFusionRegressor, aggregate_lora_independent  # noqa: E402
from src.model import GreenFedDTIModel  # noqa: E402

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROCESSED_DIR / "splits"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def evaluate_rank(rank: int, device: torch.device, args) -> dict:
    # Reset the seed per rank so all ranks are directly comparable.
    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    with open(PROCESSED_DIR / "target_norm_stats.json", "r") as f:
        norm_stats = json.load(f)
        y_mean, y_std = float(norm_stats["mean"]), float(norm_stats["std"])

    drug_embs = torch.load(
        PROCESSED_DIR / "cached_drug_embeddings.pt",
        map_location="cpu",
        weights_only=False,
    )
    cell_embs = torch.load(
        PROCESSED_DIR / "cached_cell_embeddings.pt",
        map_location="cpu",
        weights_only=False,
    )

    clients = []
    for cfg in CLIENT_CONFIGS:
        ds = CachedEmbeddingDataset(
            SPLITS_DIR / cfg["train"], drug_embs, cell_embs, y_mean, y_std
        )
        clients.append({
            "loader": DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                 generator=torch.Generator().manual_seed(args.seed + cfg["id"])),
            "num_samples": len(ds),
        })
    total_samples = sum(c["num_samples"] for c in clients)

    test_ds = CachedEmbeddingDataset(
        SPLITS_DIR / "stageB_other_lineages_test.csv",
        drug_embs, cell_embs, y_mean, y_std,
    )
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    base_model = GreenFedDTIModel(
        node_features=9, mirna_dim=734, hidden_dim=128, gin_layers=3, dropout=0.2,
    )
    ckpt = torch.load(
        CHECKPOINT_DIR / "stageA_best.pt", map_location="cpu", weights_only=False,
    )
    base_model.load_state_dict(ckpt["model_state_dict"])

    global_lora = LoRAFusionRegressor(
        base_model.regressor, rank=rank, alpha=16.0
    ).to(device)

    trainable_params = sum(
        p.numel() for p in global_lora.parameters() if p.requires_grad
    )
    # Uplink from the rounds actually run (not a hardcoded 3).
    payload_mb = (trainable_params * 4.0 * len(clients) * args.rounds) / (1024.0 * 1024.0)

    for r in range(1, args.rounds + 1):
        g_state = global_lora.get_lora_state_dict()
        client_states = []
        client_weights = []
        for client in clients:
            local_m = copy.deepcopy(global_lora)
            local_m.load_lora_state_dict(g_state)
            updated = client_train_lora(
                local_m, client["loader"], args.epochs, args.lr, 1e-5, device
            )
            client_states.append(updated)
            client_weights.append(client["num_samples"] / total_samples)
        agg = aggregate_lora_independent(client_states, client_weights)
        global_lora.load_lora_state_dict(agg)

    metrics = evaluate_cached(global_lora, test_loader, device, y_std)

    return {
        "rank": rank,
        "trainable_params": trainable_params,
        "comm_payload_mb": round(payload_mb, 4),
        "rounds": args.rounds,
        "epochs_per_round": args.epochs,
        "seed": args.seed,
        "test_pcc": round(metrics["pcc"], 4),
        "test_scc": round(metrics["scc"], 4),
        "test_rmse_raw": round(metrics["rmse_raw"], 4),
        "test_mae_raw": round(metrics["mae_raw"], 4),
        "test_r2": round(metrics["r2"], 4),
    }


def main():
    parser = argparse.ArgumentParser(description="LoRA rank ablation (fixed).")
    parser.add_argument("--rounds", type=int, default=10,
                        help="Federated rounds T (PDF Table 6 budget: 10).")
    parser.add_argument("--epochs", type=int, default=3,
                        help="Local epochs E per round (PDF: 3).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ranks", type=int, nargs="+", default=[4, 8, 16])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running LoRA Rank Ablation on: {device} "
          f"({args.rounds} rounds x {args.epochs} epochs, seed {args.seed})")

    ablation_results = []
    for r in args.ranks:
        print(f"Evaluating rank r={r}...")
        res = evaluate_rank(r, device, args)
        print(f"  r={r} | Params: {res['trainable_params']} | Comm: {res['comm_payload_mb']} MB | "
              f"PCC: {res['test_pcc']:.4f} | Raw RMSE: {res['test_rmse_raw']:.4f} | "
              f"Raw MAE: {res['test_mae_raw']:.4f} | R2: {res['test_r2']:.4f}")
        ablation_results.append(res)

    out_file = RESULTS_DIR / "lora_rank_ablation.json"
    with open(out_file, "w") as f:
        json.dump(ablation_results, f, indent=4)

    print("\n================ LORA RANK ABLATION SUMMARY ================")
    print(f"{'Rank':<6} | {'Params':<8} | {'Comm (MB)':<10} | {'PCC':<8} | {'Raw RMSE':<10} | {'Raw MAE':<10} | {'R2':<8}")
    print("-" * 78)
    for res in ablation_results:
        print(f"{res['rank']:<6} | {res['trainable_params']:<8} | {res['comm_payload_mb']:<10} | "
              f"{res['test_pcc']:<8.4f} | {res['test_rmse_raw']:<10.4f} | "
              f"{res['test_mae_raw']:<10.4f} | {res['test_r2']:<8.4f}")
    print("============================================================\n")
    print(f"Saved to: {out_file}")


if __name__ == "__main__":
    main()
