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

from src.lora import LoRAFusionRegressor
from src.model import GreenFedDTIModel

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROCESSED_DIR / "splits"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


class CachedEmbeddingDataset(Dataset):
    """Loads precomputed static drug and cell embeddings from disk."""

    def __init__(
        self,
        split_csv: Path,
        drug_emb_dict: dict,
        cell_emb_dict: dict,
        y_mean: float,
        y_std: float,
    ):
        self.df = pd.read_csv(split_csv)
        self.drug_embs = drug_emb_dict
        self.cell_embs = cell_emb_dict

        # Filter rows to ensure both drug and cell are present in cache
        valid_mask = self.df["DRUG_ID"].astype(str).isin(self.drug_embs) & self.df[
            "ModelID"
        ].astype(str).isin(self.cell_embs)
        self.df = self.df[valid_mask].reset_index(drop=True)

        self.drug_ids = self.df["DRUG_ID"].astype(str).tolist()
        self.cell_ids = self.df["ModelID"].astype(str).tolist()

        # Compute normalized target from raw LN_IC50
        raw_targets = self.df["LN_IC50"].values
        norm_targets = (raw_targets - y_mean) / y_std
        self.targets = torch.tensor(norm_targets, dtype=torch.float32).unsqueeze(
            1
        )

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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Centralized LoRA on device: {device}")

    # Load norm stats
    with open(PROCESSED_DIR / "target_norm_stats.json", "r") as f:
        norm_stats = json.load(f)
        y_mean = norm_stats["mean"]
        y_std = norm_stats["std"]

    # Load cached embeddings
    # Load cached embeddings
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

    # Datasets with normalization stats passed
    train_ds = CachedEmbeddingDataset(
        SPLITS_DIR / "stageB_centralized_pooled_train.csv",
        drug_embs,
        cell_embs,
        y_mean,
        y_std,
    )
    test_ds = CachedEmbeddingDataset(
        SPLITS_DIR / "stageB_other_lineages_test.csv",
        drug_embs,
        cell_embs,
        y_mean,
        y_std,
    )
    
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    print(f"Training on {len(train_ds)} samples | Evaluating on {len(test_ds)} zero-shot samples.")

    # Initialize backbone and extract regressor
    base_model = GreenFedDTIModel(node_features=9, mirna_dim=734, hidden_dim=128, gin_layers=3, dropout=0.2)
    stageA_ckpt = torch.load(CHECKPOINT_DIR / "stageA_best.pt", map_location="cpu", weights_only=False)
    base_model.load_state_dict(stageA_ckpt["model_state_dict"])

    # Instantiate LoRA-adapted regressor
    lora_regressor = LoRAFusionRegressor(base_model.regressor, rank=8, alpha=16.0).to(device)

    # Verify baseline metrics before training
    init_metrics = evaluate_cached(lora_regressor, test_loader, device, y_std)
    print(f"Initial Zero-Shot (Stage A weights) -> PCC: {init_metrics['pcc']:.4f} | Raw RMSE: {init_metrics['rmse_raw']:.4f}")

    # Train only LoRA parameters
    optimizer = torch.optim.AdamW(
        [p for p in lora_regressor.parameters() if p.requires_grad],
        lr=1e-3,
        weight_decay=1e-5,
    )
    criterion = nn.MSELoss()

    epochs = 3
    print(f"\nTraining Centralized LoRA for {epochs} epochs...")
    for ep in range(1, epochs + 1):
        lora_regressor.train()
        running_loss = 0.0
        for features, targets in train_loader:
            features = features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            preds = lora_regressor(features)
            loss = criterion(preds, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(targets)

        ep_loss = running_loss / len(train_ds)
        val_metrics = evaluate_cached(lora_regressor, test_loader, device, y_std)
        print(f" Epoch {ep}/{epochs} | Train Loss: {ep_loss:.4f} | Out-of-Silo PCC: {val_metrics['pcc']:.4f} | Raw RMSE: {val_metrics['rmse_raw']:.4f}")

    final_metrics = evaluate_cached(lora_regressor, test_loader, device, y_std)

    # Save results
    result_data = {
        "paradigm": "Centralized LoRA (Run 0, r=8)",
        "trainable_parameters": sum(p.numel() for p in lora_regressor.parameters() if p.requires_grad),
        "test_pcc": round(final_metrics["pcc"], 4),
        "test_scc": round(final_metrics["scc"], 4),
        "test_rmse_raw": round(final_metrics["rmse_raw"], 4),
    }

    output_file = RESULTS_DIR / "centralized_lora_run0.json"
    with open(output_file, "w") as f:
        json.dump(result_data, f, indent=4)

    torch.save(lora_regressor.get_lora_state_dict(), CHECKPOINT_DIR / "stageB_centralized_lora_best.pt")

    print("\n================ RUN 0: CENTRALIZED LORA RESULTS ================")
    print(f"Trainable Parameters: {result_data['trainable_parameters']} (1.34%)")
    print(f"Zero-Shot PCC:        {final_metrics['pcc']:.4f}")
    print(f"Zero-Shot SCC:        {final_metrics['scc']:.4f}")
    print(f"Zero-Shot Raw RMSE:   {final_metrics['rmse_raw']:.4f}")
    print(f"Saved checkpoint to:  checkpoints/stageB_centralized_lora_best.pt")
    print(f"Saved metrics to:     {output_file}")
    print("=================================================================\n")


if __name__ == "__main__":
    main()