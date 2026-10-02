import copy
import json
from pathlib import Path
import sys
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.run_federated_lora import CachedEmbeddingDataset
from src.dataset import DrugResponseDataset, collate_fn
from src.energy_tracker import get_energy_tracker
from src.lora import LoRAFusionRegressor, aggregate_lora_independent
from src.model import GreenFedDTIModel

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROCESSED_DIR / "splits"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CLIENT_CONFIGS = [
    {"id": 1, "name": "Lung", "train": "client_1_lung_train.csv"},
    {"id": 2, "name": "Lymphoid", "train": "client_2_lymphoid_train.csv"},
    {"id": 3, "name": "Breast", "train": "client_3_breast_train.csv"},
    {
        "id": 4,
        "name": "Esophagus/Stomach",
        "train": "client_4_esophagus_stomach_train.csv",
    },
]


def profile_run2_fedavg_full(device):
    """Profiles 1 round of standard full-model backprop over raw graphs and miRNA."""
    print("\n--- Profiling Run 2: Full-Model FedAvg (No Caching, Full Graph Backprop) ---")

    clients = []
    for cfg in CLIENT_CONFIGS:
        ds = DrugResponseDataset(SPLITS_DIR / cfg["train"])
        clients.append(
            DataLoader(ds, batch_size=64, shuffle=True, collate_fn=collate_fn)
        )

    model = GreenFedDTIModel(
        node_features=9,
        mirna_dim=734,
        hidden_dim=128,
        gin_layers=3,
        dropout=0.2,
    ).to(device)
    stageA_ckpt = torch.load(
        CHECKPOINT_DIR / "stageA_best.pt", map_location=device, weights_only=False
    )
    model.load_state_dict(stageA_ckpt["model_state_dict"])
    criterion = nn.MSELoss()

    tracker = get_energy_tracker("run2_full_fedavg_round")
    tracker.start()
    t0 = time.time()

    # 1 Round: Train all 4 clients for 1 epoch
    for client_loader in clients:
        client_model = copy.deepcopy(model)
        client_model.train()
        opt = torch.optim.AdamW(client_model.parameters(), lr=5e-4)

        for batch in client_loader:
            graphs = batch["drug_graph"].to(device)
            mirna = batch["cell_mirna"].to(device)
            targets = batch["target"].to(device)

            opt.zero_grad()
            preds = client_model(graphs, mirna)
            loss = criterion(preds, targets)
            loss.backward()
            opt.step()

    wall_clock = time.time() - t0
    tracker.stop()

    energy_kwh = tracker.final_emissions_data.energy_consumed
    energy_mwh = energy_kwh * 1e6
    return wall_clock, energy_mwh


def profile_run4_green_feddti(device):
    """Profiles 1 round of Green-FedDTI (LoRA r=8 over precomputed cached embeddings)."""
    print("\n--- Profiling Run 4: Green-FedDTI (LoRA r=8 on Cached Embeddings) ---")

    with open(PROCESSED_DIR / "target_norm_stats.json", "r") as f:
        norm_stats = json.load(f)
        y_mean = norm_stats["mean"]
        y_std = norm_stats["std"]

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
        clients.append(DataLoader(ds, batch_size=64, shuffle=True))

    base_model = GreenFedDTIModel(
        node_features=9,
        mirna_dim=734,
        hidden_dim=128,
        gin_layers=3,
        dropout=0.2,
    )
    stageA_ckpt = torch.load(
        CHECKPOINT_DIR / "stageA_best.pt", map_location="cpu", weights_only=False
    )
    base_model.load_state_dict(stageA_ckpt["model_state_dict"])

    global_lora = LoRAFusionRegressor(base_model.regressor, rank=8, alpha=16.0).to(
        device
    )
    criterion = nn.MSELoss()

    tracker = get_energy_tracker("run4_green_feddti_round")
    tracker.start()
    t0 = time.time()

    # 1 Round: Train all 4 clients for 1 epoch on cached embeddings
    for client_loader in clients:
        client_lora = copy.deepcopy(global_lora)
        client_lora.train()
        opt = torch.optim.AdamW(
            [p for p in client_lora.parameters() if p.requires_grad], lr=1e-3
        )

        for features, targets in client_loader:
            features = features.to(device)
            targets = targets.to(device)

            opt.zero_grad()
            preds = client_lora(features)
            loss = criterion(preds, targets)
            loss.backward()
            opt.step()

    wall_clock = time.time() - t0
    tracker.stop()

    energy_kwh = tracker.final_emissions_data.energy_consumed
    energy_mwh = energy_kwh * 1e6
    return wall_clock, energy_mwh


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing Physical Profiling Benchmark on Device: {device}")

    # Run profiles
    run2_time, run2_energy = profile_run2_fedavg_full(device)
    run4_time, run4_energy = profile_run4_green_feddti(device)

    speedup = run2_time / run4_time if run4_time > 0 else 0.0
    energy_reduction = (
        ((run2_energy - run4_energy) / run2_energy) * 100.0
        if run2_energy > 0
        else 0.0
    )

    summary = {
        "run2_full_fedavg": {
            "wall_clock_sec_per_round": round(run2_time, 2),
            "energy_mwh_per_round": round(run2_energy, 4),
        },
        "run4_green_feddti": {
            "wall_clock_sec_per_round": round(run4_time, 2),
            "energy_mwh_per_round": round(run4_energy, 4),
        },
        "speedup_factor": round(speedup, 2),
        "energy_reduction_pct": round(energy_reduction, 2),
    }

    out_file = RESULTS_DIR / "hardware_energy_profiling.json"
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=4)

    print("\n================ PHYSICAL PROFILING SUMMARY (PER ROUND) ================")
    print(
        f"{'Paradigm':<32} | {'Time (sec)':<12} | {'Energy (mWh)':<14} | {'Payload (MB)':<12}"
    )
    print("-" * 78)
    print(
        f"{'Run 2: Full FedAvg':<32} | {run2_time:<12.2f} | {run2_energy:<14.4f} | {'5.82 MB':<12}"
    )
    print(
        f"{'Run 4: Green-FedDTI (LoRA+Cache)':<32} | {run4_time:<12.2f} | {run4_energy:<14.4f} | {'0.078 MB':<12}"
    )
    print("-" * 78)
    print(f"Wall-Clock Speedup:       {speedup:.2f}x faster")
    print(f"Local Compute Energy Cut: {energy_reduction:.2f}% reduction")
    print(
        "========================================================================\n"
    )
    print(f"Detailed logs saved to {out_file}")


if __name__ == "__main__":
    main()