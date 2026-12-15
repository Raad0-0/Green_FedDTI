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
from src.sparsification import (
    compute_delta,
    compute_model_size_mb,
    topk_sparsify_delta,
    topk_sparsify_with_memory,
)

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


def client_train(model, train_loader, epochs, lr, weight_decay, device):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = torch.nn.MSELoss()

    for _ in range(epochs):
        for batch in train_loader:
            graphs = batch["drug_graph"].to(device)
            mirna = batch["cell_mirna"].to(device)
            targets = batch["target"].to(device)

            optimizer.zero_grad()
            preds = model(graphs, mirna)
            loss = criterion(preds, targets)
            loss.backward()
            optimizer.step()

    return model.state_dict()


def run_regime(keep_ratio: float, use_memory: bool, num_rounds=3, local_epochs=1, batch_size=64, lr=5e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(PROCESSED_DIR / "target_norm_stats.json", "r") as f:
        y_std = json.load(f)["std"]

    clients = []
    for cfg in CLIENT_CONFIGS:
        train_ds = DrugResponseDataset(SPLITS_DIR / cfg["train"])
        clients.append({
            "id": cfg["id"],
            "name": cfg["name"],
            "train_loader": DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn),
            "num_samples": len(train_ds),
            "residual_memory": {},
        })

    total_samples = sum(c["num_samples"] for c in clients)

    global_model = GreenFedDTIModel(
        node_features=9, mirna_dim=734, hidden_dim=128, gin_layers=3, dropout=0.2
    ).to(device)
    stageA_ckpt = torch.load(CHECKPOINT_DIR / "stageA_best.pt", map_location=device, weights_only=False)
    global_model.load_state_dict(stageA_ckpt["model_state_dict"])

    dense_size_mb = compute_model_size_mb(global_model)
    uplink_per_client_mb = dense_size_mb * keep_ratio
    total_comm_mb = uplink_per_client_mb * len(clients) * num_rounds
    sparsity_pct = int((1.0 - keep_ratio) * 100)
    mode_str = "With Memory Buffer" if use_memory else "Standard Top-k"

    print(f"\n--- Running: keep_ratio={keep_ratio} ({sparsity_pct}% sparsity) | {mode_str} ---")

    for r in range(1, num_rounds + 1):
        global_state = {k: v.cpu().clone() for k, v in global_model.state_dict().items()}
        sparse_deltas = []
        client_weights = []

        for client in clients:
            client_model = copy.deepcopy(global_model)
            updated_state = client_train(client_model, client["train_loader"], local_epochs, lr, 1e-5, device)
            delta = compute_delta(global_state, updated_state)

            if use_memory:
                sparse_delta, client["residual_memory"] = topk_sparsify_with_memory(
                    delta, client["residual_memory"], keep_ratio=keep_ratio
                )
            else:
                sparse_delta = topk_sparsify_delta(delta, keep_ratio=keep_ratio)

            sparse_deltas.append(sparse_delta)
            client_weights.append(client["num_samples"] / total_samples)

        new_state = {}
        for key in global_state.keys():
            weighted_delta_sum = sum(
                sparse_deltas[i][key].float() * client_weights[i] for i in range(len(clients))
            )
            new_state[key] = (global_state[key].float() + weighted_delta_sum).to(device)

        global_model.load_state_dict(new_state)
        print(f"  Round {r}/{num_rounds} completed.")

    out_of_silo_ds = DrugResponseDataset(SPLITS_DIR / "stageB_other_lineages_test.csv")
    out_loader = DataLoader(out_of_silo_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_metrics = evaluate_dataset(global_model, out_loader, device, y_std)

    return {
        "keep_ratio": keep_ratio,
        "sparsity": f"{sparsity_pct}%",
        "use_memory": use_memory,
        "total_comm_mb": round(total_comm_mb, 2),
        "test_pcc": round(test_metrics["pcc"], 4),
        "test_scc": round(test_metrics["scc"], 4),
        "test_rmse_raw": round(test_metrics["rmse_raw"], 4),
    }


def main():
    experiments = [
        {"keep_ratio": 0.20, "use_memory": False},
        {"keep_ratio": 0.20, "use_memory": True},
        {"keep_ratio": 0.10, "use_memory": False},
        {"keep_ratio": 0.10, "use_memory": True},
    ]

    results = []
    for exp in experiments:
        res = run_regime(keep_ratio=exp["keep_ratio"], use_memory=exp["use_memory"])
        results.append(res)

    output_file = RESULTS_DIR / "memory_ablation_benchmark.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)

    print("\n\n========================= MEMORY ABLATION RESULTS =========================")
    print(f"{'Configuration':<32} | {'Comm (MB)':<10} | {'PCC':<8} | {'SCC':<8} | {'Raw RMSE':<8}")
    print("-" * 75)
    for r in results:
        label = f"Top-k {r['sparsity']} ({'Memory' if r['use_memory'] else 'No Memory'})"
        print(f"{label:<32} | {r['total_comm_mb']:<10.2f} | {r['test_pcc']:<8.4f} | {r['test_scc']:<8.4f} | {r['test_rmse_raw']:<8.4f}")
    print("===========================================================================\n")


if __name__ == "__main__":
    main()