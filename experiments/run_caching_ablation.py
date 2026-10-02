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
from src.lora import LoRAFusionRegressor
from src.model import GreenFedDTIModel

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROCESSED_DIR / "splits"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def run_cache_on(device, epochs=1):
    with open(PROCESSED_DIR / "target_norm_stats.json", "r") as f:
        stats_data = json.load(f)
        y_mean, y_std = stats_data["mean"], stats_data["std"]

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

    # Profile Client 1 (Lung)
    ds = CachedEmbeddingDataset(
        SPLITS_DIR / "client_1_lung_train.csv",
        drug_embs,
        cell_embs,
        y_mean,
        y_std,
    )
    loader = DataLoader(ds, batch_size=64, shuffle=True)

    base_model = GreenFedDTIModel(
        node_features=9,
        mirna_dim=734,
        hidden_dim=128,
        gin_layers=3,
        dropout=0.2,
    )
    ckpt = torch.load(
        CHECKPOINT_DIR / "stageA_best.pt", map_location="cpu", weights_only=False
    )
    base_model.load_state_dict(ckpt["model_state_dict"])
    lora_model = LoRAFusionRegressor(
        base_model.regressor, rank=8, alpha=16.0
    ).to(device)

    opt = torch.optim.AdamW(
        [p for p in lora_model.parameters() if p.requires_grad], lr=1e-3
    )
    criterion = nn.MSELoss()

    tracker = get_energy_tracker("ablation_cache_on")
    tracker.start()
    t0 = time.time()

    lora_model.train()
    for _ in range(epochs):
        for features, targets in loader:
            features, targets = features.to(device), targets.to(device)
            opt.zero_grad()
            preds = lora_model(features)
            loss = criterion(preds, targets)
            loss.backward()
            opt.step()

    duration = time.time() - t0
    tracker.stop()
    energy_mwh = tracker.final_emissions_data.energy_consumed * 1e6
    return duration, energy_mwh


def run_cache_off(device, epochs=1):
    ds = DrugResponseDataset(SPLITS_DIR / "client_1_lung_train.csv")
    loader = DataLoader(
        ds, batch_size=64, shuffle=True, collate_fn=collate_fn
    )

    model = GreenFedDTIModel(
        node_features=9,
        mirna_dim=734,
        hidden_dim=128,
        gin_layers=3,
        dropout=0.2,
    ).to(device)
    ckpt = torch.load(
        CHECKPOINT_DIR / "stageA_best.pt",
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])

    # Freeze encoders, inject LoRA into regressor
    for p in model.drug_encoder.parameters():
        p.requires_grad = False
    for p in model.cell_encoder.parameters():
        p.requires_grad = False

    lora_regressor = LoRAFusionRegressor(
        model.regressor, rank=8, alpha=16.0
    ).to(device)
    model.regressor = lora_regressor

    opt = torch.optim.AdamW(
        [p for p in model.regressor.parameters() if p.requires_grad], lr=1e-3
    )
    criterion = nn.MSELoss()

    tracker = get_energy_tracker("ablation_cache_off")
    tracker.start()
    t0 = time.time()

    model.train()
    for _ in range(epochs):
        for batch in loader:
            graphs = batch["drug_graph"].to(device)
            mirna = batch["cell_mirna"].to(device)
            targets = batch["target"].to(device)

            opt.zero_grad()
            preds = model(graphs, mirna)
            loss = criterion(preds, targets)
            loss.backward()
            opt.step()

    duration = time.time() - t0
    tracker.stop()
    energy_mwh = tracker.final_emissions_data.energy_consumed * 1e6
    return duration, energy_mwh


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Embedding Caching Ablation on Device: {device}...")

    time_on, energy_on = run_cache_on(device, epochs=1)
    print(f"Cache ON  -> Duration: {time_on:.2f}s | Energy: {energy_on:.4f} mWh")

    time_off, energy_off = run_cache_off(device, epochs=1)
    print(f"Cache OFF -> Duration: {time_off:.2f}s | Energy: {energy_off:.4f} mWh")

    speedup = time_off / time_on if time_on > 0 else 0.0
    energy_saving = (
        ((energy_off - energy_on) / energy_off) * 100.0 if energy_off > 0 else 0.0
    )

    result = {
        "cache_on": {
            "duration_sec": round(time_on, 2),
            "energy_mwh": round(energy_on, 4),
        },
        "cache_off": {
            "duration_sec": round(time_off, 2),
            "energy_mwh": round(energy_off, 4),
        },
        "speedup_ratio": round(speedup, 2),
        "energy_reduction_pct": round(energy_saving, 2),
    }

    out_file = RESULTS_DIR / "caching_ablation_benchmark.json"
    with open(out_file, "w") as f:
        json.dump(result, f, indent=4)

    print("\n================ CACHING ABLATION SUMMARY ================")
    print(f"Speedup Ratio:        {speedup:.2f}x")
    print(f"Compute Energy Saved: {energy_saving:.2f}%")
    print(f"Saved to:             {out_file}")
    print("==========================================================\n")


if __name__ == "__main__":
    main()