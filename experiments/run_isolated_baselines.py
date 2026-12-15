"""Isolated (local-only) baselines, fixed drop-in for
``experiments/run_isolated_baselines.py`` (repo commit 7ab04b9).

This is the non-collaborative floor (PDF Table 2, Run 3): each client
trains its own FULL model on its private lineage data only, with no
federation. It is deliberately full-model training, not LoRA -- that
IS the floor definition. Do not "fix" it into LoRA.

Fixes vs. the repo version:
  * argparse --epochs 30 --seed 42 (was hardcoded total_epochs=3).
    30 epochs = 10 rounds x 3 local epochs, i.e. matched compute with
    the fixed 10-round federated runs. The old 3-epoch floor was NOT
    like-for-like with a 10-round federated run.
  * set_seed() for random / numpy / torch.
  * Metrics: PCC, SCC, Raw RMSE, Raw MAE, R2 (was PCC/SCC/RMSE only).
  * Saves results/isolated_clients_benchmark.json with the same schema
    as before (clients list + average_isolated) plus mae/r2 per client
    and in the average, plus epochs and seed at the top level.
  * NOTE on the old 0.7410: the repo's own isolated run produced an
    average PCC of 0.8463 (isolated_clients_benchmark.json); the 0.7410
    in the paper's Table 2 has no producing run behind it. Report
    whatever THIS script measures -- do not copy 0.7410 into the table.

Run from the repo root:
    python experiments/run_isolated_baselines.py --epochs 30 --seed 42
"""

import argparse
import copy
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import scipy.stats as stats
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# DrugResponseDataset loads data/processed relative to the CWD, so run
# from the repo root; if invoked from elsewhere, move there first.
if not Path("data/processed/target_norm_stats.json").exists():
    os.chdir(PROJECT_ROOT)

from src.dataset import DrugResponseDataset, collate_fn  # noqa: E402
from src.model import GreenFedDTIModel  # noqa: E402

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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_metrics(preds_norm, targets_norm, y_std):
    preds_norm = np.asarray(preds_norm, dtype=float).ravel()
    targets_norm = np.asarray(targets_norm, dtype=float).ravel()
    n = len(preds_norm)
    if n == 0:
        return {"pcc": 0.0, "scc": 0.0, "rmse_raw": 0.0, "mae_raw": 0.0, "r2": 0.0, "n": 0}
    err = preds_norm - targets_norm
    rmse_raw = float(np.sqrt(np.mean(err ** 2))) * y_std
    mae_raw = float(np.mean(np.abs(err))) * y_std
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((targets_norm - np.mean(targets_norm)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    if n > 1 and np.std(preds_norm) > 0 and np.std(targets_norm) > 0:
        pcc, _ = stats.pearsonr(preds_norm, targets_norm)
        scc, _ = stats.spearmanr(preds_norm, targets_norm)
        pcc, scc = float(pcc), float(scc)
        if not np.isfinite(pcc):
            pcc = 0.0
        if not np.isfinite(scc):
            scc = 0.0
    else:
        pcc, scc = 0.0, 0.0
    return {"pcc": pcc, "scc": scc, "rmse_raw": rmse_raw, "mae_raw": mae_raw,
            "r2": r2, "n": int(n)}


def evaluate_dataset(model, loader, device, y_std):
    """Evaluate once on the out-of-silo test set; return metrics + arrays."""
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
        return {**compute_metrics([], [], y_std),
                "preds_norm": np.array([]), "targets_norm": np.array([])}
    preds_norm = np.vstack(preds_all).squeeze()
    targets_norm = np.vstack(targets_all).squeeze()
    return {**compute_metrics(preds_norm, targets_norm, y_std),
            "preds_norm": preds_norm, "targets_norm": targets_norm}


def train_isolated_client(model, train_loader, total_epochs, lr, weight_decay, device):
    """Full-model isolated training (the floor definition).

    BatchNorm DOES update here, as in the repo version: the full state
    dict (including BN buffers) belongs to this one client, so there is
    no stale-stats problem -- unlike LoRA, where only A/B are sent.
    """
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
    parser = argparse.ArgumentParser(description="Isolated local-only baselines (fixed).")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Total epochs per client. Default 30 = 10 rounds x 3 local "
                             "epochs, matched compute with the fixed federated runs.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=5e-4, help="As in the repo version.")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Isolated Baselines on device: {device} "
          f"(epochs per client: {args.epochs}, seed: {args.seed})")

    with open(PROCESSED_DIR / "target_norm_stats.json", "r") as f:
        norm = json.load(f)
        y_mean, y_std = float(norm["mean"]), float(norm["std"])

    out_of_silo_ds = DrugResponseDataset(SPLITS_DIR / "stageB_other_lineages_test.csv")
    out_loader = DataLoader(out_of_silo_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate_fn)

    stageA_ckpt = torch.load(CHECKPOINT_DIR / "stageA_best.pt", map_location=device, weights_only=False)

    results = []
    for cfg in CLIENT_CONFIGS:
        print(f"\nTraining Isolated Client: {cfg['name']} (Client {cfg['id']}) "
              f"for {args.epochs} epochs...")
        train_ds = DrugResponseDataset(SPLITS_DIR / cfg["train"])
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  collate_fn=collate_fn,
                                  generator=torch.Generator().manual_seed(args.seed + cfg["id"]))

        model = GreenFedDTIModel(
            node_features=9, mirna_dim=734, hidden_dim=128, gin_layers=3, dropout=0.2
        ).to(device)
        model.load_state_dict(copy.deepcopy(stageA_ckpt["model_state_dict"]))

        trained_model = train_isolated_client(model, train_loader, args.epochs,
                                              args.lr, 1e-5, device)
        metrics = evaluate_dataset(trained_model, out_loader, device, y_std)
        print(f"  Out-of-silo -> PCC: {metrics['pcc']:.4f} | SCC: {metrics['scc']:.4f} | "
              f"Raw RMSE: {metrics['rmse_raw']:.4f} | Raw MAE: {metrics['mae_raw']:.4f} | "
              f"R2: {metrics['r2']:.4f}")

        results.append({
            "client_id": cfg["id"],
            "client_name": cfg["name"],
            "samples": len(train_ds),
            "test_pcc": round(metrics["pcc"], 4),
            "test_scc": round(metrics["scc"], 4),
            "test_rmse_raw": round(metrics["rmse_raw"], 4),
            "test_mae_raw": round(metrics["mae_raw"], 4),
            "test_r2": round(metrics["r2"], 4),
        })

    avg = {k: float(np.mean([r[f"test_{k}"] for r in results]))
           for k in ("pcc", "scc", "rmse_raw", "mae_raw", "r2")}
    summary = {
        "epochs": args.epochs,
        "total_epochs": args.epochs,
        "seed": args.seed,
        "lr": args.lr,
        "clients": results,
        "average_isolated": {
            "pcc": round(avg["pcc"], 4),
            "scc": round(avg["scc"], 4),
            "rmse_raw": round(avg["rmse_raw"], 4),
            "mae_raw": round(avg["mae_raw"], 4),
            "r2": round(avg["r2"], 4),
        },
    }

    output_file = RESULTS_DIR / "isolated_clients_benchmark.json"
    with open(output_file, "w") as f:
        json.dump(summary, f, indent=4)

    print("\n\n==================== ISOLATED BASELINES RESULTS ====================")
    print(f"{'Client / Model':<25} | {'Samples':<8} | {'PCC':<8} | {'SCC':<8} | "
          f"{'Raw RMSE':<8} | {'Raw MAE':<8} | {'R2':<8}")
    print("-" * 85)
    for r in results:
        print(f"Isolated: {r['client_name']:<15} | {r['samples']:<8} | {r['test_pcc']:<8.4f} | "
              f"{r['test_scc']:<8.4f} | {r['test_rmse_raw']:<8.4f} | {r['test_mae_raw']:<8.4f} | "
              f"{r['test_r2']:<8.4f}")
    print("-" * 85)
    print(f"{'Isolated Average':<25} | {'-':<8} | {avg['pcc']:<8.4f} | {avg['scc']:<8.4f} | "
          f"{avg['rmse_raw']:<8.4f} | {avg['mae_raw']:<8.4f} | {avg['r2']:<8.4f}")
    print("====================================================================\n")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    main()
