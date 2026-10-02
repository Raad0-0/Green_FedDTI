import copy
import json
from pathlib import Path
import sys
import numpy as np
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

CLIENT_CONFIGS = [
    {"id": 1, "name": "Lung", "train": "client_1_lung_train.csv"},
    {"id": 2, "name": "Lymphoid", "train": "client_2_lymphoid_train.csv"},
    {"id": 3, "name": "Breast", "train": "client_3_breast_train.csv"},
    {"id": 4, "name": "Esophagus/Stomach", "train": "client_4_esophagus_stomach_train.csv"},
]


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


def train_isolated_client(model, train_loader, total_epochs, lr, weight_decay, device):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = torch.nn.MSELoss()

    for ep in range(1, total_epochs + 1):
        for batch in train_loader:
            graphs = batch["drug_graph"].to(device)
            mirna = batch["cell_mirna"].to(device)
            targets = batch["target"].to(device)

            optimizer.zero_grad()
            preds = model(graphs, mirna)
            loss = criterion(preds, targets)
            loss.backward()
            optimizer.step()

    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Isolated Baselines on device: {device}")

    with open(PROCESSED_DIR / "target_norm_stats.json", "r") as f:
        y_std = json.load(f)["std"]

    out_of_silo_ds = DrugResponseDataset(SPLITS_DIR / "stageB_other_lineages_test.csv")
    out_loader = DataLoader(out_of_silo_ds, batch_size=64, shuffle=False, collate_fn=collate_fn)

    stageA_ckpt = torch.load(CHECKPOINT_DIR / "stageA_best.pt", map_location=device, weights_only=False)

    results = []

    # 3 total epochs matches 3 rounds x 1 local epoch per round
    total_epochs = 3
    batch_size = 64
    lr = 5e-4

    for cfg in CLIENT_CONFIGS:
        print(f"\nTraining Isolated Client: {cfg['name']} (Client {cfg['id']}) for {total_epochs} epochs...")
        train_ds = DrugResponseDataset(SPLITS_DIR / cfg["train"])
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

        model = GreenFedDTIModel(
            node_features=9, mirna_dim=734, hidden_dim=128, gin_layers=3, dropout=0.2
        ).to(device)
        model.load_state_dict(copy.deepcopy(stageA_ckpt["model_state_dict"]))

        trained_model = train_isolated_client(model, train_loader, total_epochs, lr, 1e-5, device)

        metrics = evaluate_dataset(trained_model, out_loader, device, y_std)
        print(f"  Out-of-silo -> PCC: {metrics['pcc']:.4f} | SCC: {metrics['scc']:.4f} | Raw RMSE: {metrics['rmse_raw']:.4f}")

        results.append({
            "client_id": cfg["id"],
            "client_name": cfg["name"],
            "samples": len(train_ds),
            "test_pcc": round(metrics["pcc"], 4),
            "test_scc": round(metrics["scc"], 4),
            "test_rmse_raw": round(metrics["rmse_raw"], 4),
        })

    avg_pcc = float(np.mean([r["test_pcc"] for r in results]))
    avg_scc = float(np.mean([r["test_scc"] for r in results]))
    avg_rmse = float(np.mean([r["test_rmse_raw"] for r in results]))

    summary = {
        "clients": results,
        "average_isolated": {
            "pcc": round(avg_pcc, 4),
            "scc": round(avg_scc, 4),
            "rmse_raw": round(avg_rmse, 4),
        }
    }

    output_file = RESULTS_DIR / "isolated_clients_benchmark.json"
    with open(output_file, "w") as f:
        json.dump(summary, f, indent=4)

    print("\n\n==================== ISOLATED BASELINES RESULTS ====================")
    print(f"{'Client / Model':<25} | {'Samples':<8} | {'PCC':<8} | {'SCC':<8} | {'Raw RMSE':<8}")
    print("-" * 65)
    for r in results:
        print(f"Isolated: {r['client_name']:<15} | {r['samples']:<8} | {r['test_pcc']:<8.4f} | {r['test_scc']:<8.4f} | {r['test_rmse_raw']:<8.4f}")
    print("-" * 65)
    print(f"{'Isolated Average':<25} | {'-':<8} | {avg_pcc:<8.4f} | {avg_scc:<8.4f} | {avg_rmse:<8.4f}")
    print("====================================================================\n")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    main()