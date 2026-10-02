import copy
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
    {"id": 4, "name": "Esophagus/Stomach", "train": "client_4_esophagus_stomach_train.csv"},
]


class CachedEmbeddingDataset(Dataset):
    def __init__(self, split_csv: Path, drug_emb_dict: dict, cell_emb_dict: dict, y_mean: float, y_std: float):
        self.df = pd.read_csv(split_csv)
        self.drug_embs = drug_emb_dict
        self.cell_embs = cell_emb_dict

        valid_mask = self.df["DRUG_ID"].astype(str).isin(self.drug_embs) & self.df["ModelID"].astype(str).isin(self.cell_embs)
        self.df = self.df[valid_mask].reset_index(drop=True)

        self.drug_ids = self.df["DRUG_ID"].astype(str).tolist()
        self.cell_ids = self.df["ModelID"].astype(str).tolist()

        raw_targets = self.df["LN_IC50"].values
        norm_targets = (raw_targets - y_mean) / y_std
        self.targets = torch.tensor(norm_targets, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        drug_z = self.drug_embs[self.drug_ids[idx]]
        cell_z = self.cell_embs[self.cell_ids[idx]]
        target = self.targets[idx]
        return torch.cat([drug_z, cell_z], dim=-1), target


def evaluate_cached(model, loader, device, y_std):
    model.eval()
    preds_all, targets_all = [], []

    with torch.no_grad():
        for features, targets in loader:
            features = features.to(device)
            preds = model(features)
            preds_all.append(preds.cpu().numpy())
            targets_all.append(targets.numpy())

    if not preds_all:
        return {"rmse_raw": 0.0, "pcc": 0.0, "scc": 0.0}

    preds_all = np.vstack(preds_all).squeeze()
    targets_all = np.vstack(targets_all).squeeze()

    mse = float(np.mean((preds_all - targets_all) ** 2))
    rmse_norm = float(np.sqrt(mse))
    pcc, _ = stats.pearsonr(preds_all, targets_all) if len(preds_all) > 1 else (0.0, 0)
    scc, _ = stats.spearmanr(preds_all, targets_all) if len(preds_all) > 1 else (0.0, 0)
    rmse_raw = rmse_norm * y_std

    return {"rmse_raw": rmse_raw, "pcc": float(pcc), "scc": float(scc)}


def client_train_lora(model, loader, epochs, lr, weight_decay, device):
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    for _ in range(epochs):
        for features, targets in loader:
            features = features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            preds = model(features)
            loss = criterion(preds, targets)
            loss.backward()
            optimizer.step()

    return model.get_lora_state_dict()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing Federated LoRA (Green-FedDTI) on device: {device}")

    with open(PROCESSED_DIR / "target_norm_stats.json", "r") as f:
        norm_stats = json.load(f)
        y_mean = norm_stats["mean"]
        y_std = norm_stats["std"]

    drug_embs = torch.load(PROCESSED_DIR / "cached_drug_embeddings.pt", map_location="cpu", weights_only=False)
    cell_embs = torch.load(PROCESSED_DIR / "cached_cell_embeddings.pt", map_location="cpu", weights_only=False)

    # Setup clients
    batch_size = 64
    clients = []
    for cfg in CLIENT_CONFIGS:
        ds = CachedEmbeddingDataset(SPLITS_DIR / cfg["train"], drug_embs, cell_embs, y_mean, y_std)
        clients.append({
            "id": cfg["id"],
            "name": cfg["name"],
            "loader": DataLoader(ds, batch_size=batch_size, shuffle=True),
            "num_samples": len(ds),
        })

    total_samples = sum(c["num_samples"] for c in clients)

    # Test DataLoader
    test_ds = CachedEmbeddingDataset(SPLITS_DIR / "stageB_other_lineages_test.csv", drug_embs, cell_embs, y_mean, y_std)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # Global Model Setup
    base_model = GreenFedDTIModel(node_features=9, mirna_dim=734, hidden_dim=128, gin_layers=3, dropout=0.2)
    stageA_ckpt = torch.load(CHECKPOINT_DIR / "stageA_best.pt", map_location="cpu", weights_only=False)
    base_model.load_state_dict(stageA_ckpt["model_state_dict"])

    rank = 8
    alpha = 16.0
    global_lora_model = LoRAFusionRegressor(base_model.regressor, rank=rank, alpha=alpha).to(device)

    # Communication tracking
    lora_params = sum(p.numel() for p in global_lora_model.parameters() if p.requires_grad)
    payload_per_client_mb = (lora_params * 4.0) / (1024.0 * 1024.0)

    num_rounds = 3
    local_epochs = 1
    lr = 1e-3
    total_comm_mb = payload_per_client_mb * len(clients) * num_rounds

    print(f"\nLoRA Trainable Parameters: {lora_params}")
    print(f"Uplink Payload Per Client/Round: {payload_per_client_mb:.4f} MB")
    print(f"Total Uplink Payload ({num_rounds} rounds, {len(clients)} clients): {total_comm_mb:.4f} MB")
    print(f"Starting {num_rounds} Federated Rounds...")

    for r in range(1, num_rounds + 1):
        global_lora_state = global_lora_model.get_lora_state_dict()
        client_lora_states = []
        client_weights = []

        for client in clients:
            # Replicate global model and load state
            local_model = copy.deepcopy(global_lora_model)
            local_model.load_lora_state_dict(global_lora_state)

            updated_lora = client_train_lora(local_model, client["loader"], local_epochs, lr, 1e-5, device)
            client_lora_states.append(updated_lora)
            client_weights.append(client["num_samples"] / total_samples)

        # Server Aggregation: Independent averaging of A and B
        aggregated_lora = aggregate_lora_independent(client_lora_states, client_weights)
        global_lora_model.load_lora_state_dict(aggregated_lora)

        metrics = evaluate_cached(global_lora_model, test_loader, device, y_std)
        print(f"  Round {r}/{num_rounds} | Out-of-Silo PCC: {metrics['pcc']:.4f} | SCC: {metrics['scc']:.4f} | Raw RMSE: {metrics['rmse_raw']:.4f}")

    final_metrics = evaluate_cached(global_lora_model, test_loader, device, y_std)

    result_data = {
        "paradigm": f"Green-FedDTI (LoRA r={rank})",
        "trainable_parameters": lora_params,
        "uplink_per_client_round_mb": round(payload_per_client_mb, 5),
        "total_comm_mb": round(total_comm_mb, 5),
        "test_pcc": round(final_metrics["pcc"], 4),
        "test_scc": round(final_metrics["scc"], 4),
        "test_rmse_raw": round(final_metrics["rmse_raw"], 4),
    }

    output_file = RESULTS_DIR / "federated_lora_benchmark.json"
    with open(output_file, "w") as f:
        json.dump(result_data, f, indent=4)

    torch.save(global_lora_model.get_lora_state_dict(), CHECKPOINT_DIR / "stageB_green_feddti_lora_global.pt")

    print("\n================ FEDERATED LORA BENCHMARK RESULTS ================")
    print(f"Total Comm Payload: {total_comm_mb:.4f} MB")
    print(f"Zero-Shot PCC:      {final_metrics['pcc']:.4f}")
    print(f"Zero-Shot SCC:      {final_metrics['scc']:.4f}")
    print(f"Zero-Shot Raw RMSE: {final_metrics['rmse_raw']:.4f}")
    print(f"Saved checkpoint to: checkpoints/stageB_green_feddti_lora_global.pt")
    print(f"Saved results to:    {output_file}")
    print("==================================================================\n")


if __name__ == "__main__":
    main()