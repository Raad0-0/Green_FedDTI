import copy
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.run_federated_lora import (
    CLIENT_CONFIGS,
    CachedEmbeddingDataset,
    client_train_lora,
    evaluate_cached,
)
from src.lora import LoRAFusionRegressor, aggregate_lora_independent
from src.model import GreenFedDTIModel

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROCESSED_DIR / "splits"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def evaluate_rank(rank: int, device: torch.device):
    with open(PROCESSED_DIR / "target_norm_stats.json", "r") as f:
        norm_stats = json.load(f)
        y_mean, y_std = norm_stats["mean"], norm_stats["std"]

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
            "loader": DataLoader(ds, batch_size=64, shuffle=True),
            "num_samples": len(ds),
        })
    total_samples = sum(c["num_samples"] for c in clients)

    test_ds = CachedEmbeddingDataset(
        SPLITS_DIR / "stageB_other_lineages_test.csv",
        drug_embs,
        cell_embs,
        y_mean,
        y_std,
    )
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    base_model = GreenFedDTIModel(
        node_features=9,
        mirna_dim=734,
        hidden_dim=128,
        gin_layers=3,
        dropout=0.2,
    )
    ckpt = torch.load(
        CHECKPOINT_DIR / "stageA_best.pt",
        map_location="cpu",
        weights_only=False,
    )
    base_model.load_state_dict(ckpt["model_state_dict"])

    global_lora = LoRAFusionRegressor(
        base_model.regressor, rank=rank, alpha=16.0
    ).to(device)
    trainable_params = sum(
        p.numel() for p in global_lora.parameters() if p.requires_grad
    )
    payload_mb = (trainable_params * 4.0 * len(clients) * 3) / (1024.0 * 1024.0)

    # 3-round training loop
    for r in range(1, 4):
        g_state = global_lora.get_lora_state_dict()
        client_states = []
        client_weights = []

        for client in clients:
            local_m = copy.deepcopy(global_lora)
            local_m.load_lora_state_dict(g_state)
            updated = client_train_lora(
                local_m, client["loader"], 1, 1e-3, 1e-5, device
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
        "test_pcc": round(metrics["pcc"], 4),
        "test_scc": round(metrics["scc"], 4),
        "test_rmse_raw": round(metrics["rmse_raw"], 4),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running LoRA Rank Ablation on: {device}")

    ranks = [4, 8, 16]
    ablation_results = []

    for r in ranks:
        print(f"Evaluating rank r={r}...")
        res = evaluate_rank(r, device)
        print(
            f"  r={r} | Params: {res['trainable_params']} | Comm: {res['comm_payload_mb']} MB | PCC: {res['test_pcc']:.4f} | Raw RMSE: {res['test_rmse_raw']:.4f}"
        )
        ablation_results.append(res)

    out_file = RESULTS_DIR / "lora_rank_ablation.json"
    with open(out_file, "w") as f:
        json.dump(ablation_results, f, indent=4)

    print("\n================ LORA RANK ABLATION SUMMARY ================")
    print(f"{'Rank':<6} | {'Params':<8} | {'Comm (MB)':<10} | {'PCC':<8} | {'Raw RMSE':<10}")
    print("-" * 52)
    for res in ablation_results:
        print(
            f"{res['rank']:<6} | {res['trainable_params']:<8} | {res['comm_payload_mb']:<10} | {res['test_pcc']:<8.4f} | {res['test_rmse_raw']:<10.4f}"
        )
    print("============================================================\n")


if __name__ == "__main__":
    main()