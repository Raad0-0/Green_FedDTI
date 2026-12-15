import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import DrugResponseDataset, collate_fn
from src.model import GreenFedDTIModel

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROCESSED_DIR / "splits"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def evaluate_dataset(model, loader, device, y_std):
    model.eval()
    preds_all, targets_all = [], []

    with torch.no_grad():
        for batch in loader:
            graphs = batch["drug_graph"].to(device)
            mirna = batch["cell_mirna"].to(device)
            targets = batch["target"].to(device)

            preds = model(graphs, mirna)
            preds_all.append(preds.cpu().numpy())
            targets_all.append(targets.cpu().numpy())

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
    print(f"Running Centralized Baseline on device: {device}")

    with open(PROCESSED_DIR / "target_norm_stats.json", "r") as f:
        y_std = json.load(f)["std"]

    # 1. Pool all 4 client training sets together in memory
    client_train_files = [
        "client_1_lung_train.csv",
        "client_2_lymphoid_train.csv",
        "client_3_breast_train.csv",
        "client_4_esophagus_stomach_train.csv",
    ]

    dfs = [pd.read_csv(SPLITS_DIR / f) for f in client_train_files]
    pooled_df = pd.concat(dfs, ignore_index=True)
    pooled_csv_path = SPLITS_DIR / "stageB_centralized_pooled_train.csv"
    pooled_df.to_csv(pooled_csv_path, index=False)
    print(f"Created pooled dataset: {len(pooled_df)} samples at {pooled_csv_path.name}")

    # 2. Setup DataLoaders
    batch_size = 64
    train_ds = DrugResponseDataset(pooled_csv_path)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    out_of_silo_ds = DrugResponseDataset(SPLITS_DIR / "stageB_other_lineages_test.csv")
    out_loader = DataLoader(out_of_silo_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    # 3. Load Stage A backbone
    model = GreenFedDTIModel(
        node_features=9, mirna_dim=734, hidden_dim=128, gin_layers=3, dropout=0.2
    ).to(device)
    stageA_ckpt = torch.load(CHECKPOINT_DIR / "stageA_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(stageA_ckpt["model_state_dict"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-5)
    criterion = torch.nn.MSELoss()

    # 4. Train for 3 epochs (matching the 3 federated rounds)
    epochs = 3
    print(f"\nTraining Centralized Model for {epochs} epochs...")
    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            graphs = batch["drug_graph"].to(device)
            mirna = batch["cell_mirna"].to(device)
            targets = batch["target"].to(device)

            optimizer.zero_grad()
            preds = model(graphs, mirna)
            loss = criterion(preds, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(targets)

        ep_loss = running_loss / len(train_ds)
        metrics = evaluate_dataset(model, out_loader, device, y_std)
        print(f" Epoch {ep}/{epochs} | Train Loss: {ep_loss:.4f} | Out-of-Silo PCC: {metrics['pcc']:.4f} | Raw RMSE: {metrics['rmse_raw']:.4f}")

    final_metrics = evaluate_dataset(model, out_loader, device, y_std)

    # 5. Save results and checkpoint
    torch.save({"model_state_dict": model.state_dict()}, CHECKPOINT_DIR / "stageB_centralized_pooled.pt")

    result_data = {
        "paradigm": "Centralized Pooled (Upper Bound)",
        "train_samples": len(pooled_df),
        "epochs": epochs,
        "test_pcc": round(final_metrics["pcc"], 4),
        "test_scc": round(final_metrics["scc"], 4),
        "test_rmse_raw": round(final_metrics["rmse_raw"], 4),
    }

    output_file = RESULTS_DIR / "centralized_baseline_benchmark.json"
    with open(output_file, "w") as f:
        json.dump(result_data, f, indent=4)

    print("\n================ CENTRALIZED BASELINE RESULTS ================")
    print(f"PCC:      {final_metrics['pcc']:.4f}")
    print(f"SCC:      {final_metrics['scc']:.4f}")
    print(f"Raw RMSE: {final_metrics['rmse_raw']:.4f}")
    print(f"Saved checkpoint to: checkpoints/stageB_centralized_pooled.pt")
    print(f"Saved metrics to:    {output_file}")
    print("==============================================================\n")


if __name__ == "__main__":
    main()