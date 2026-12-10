"""Dense full-model FedAvg, 10-round runner (NEW -- no repo equivalent).

This is the ONLY correct way to get the paper's FedAvg row
(Green__2.pdf Table 2, Run 2) for T=10, E=3: run the FULL
GreenFedDTIModel (GIN + miRNA MLP, all 381,572 parameters) with
standard FedAvg, online graph computation, no embedding caching.
The cached-embedding path CANNOT produce this row -- it never runs
the GIN, so its time/energy/accuracy are a different method's. Any
FedAvg number derived by scaling the old 3-round run (17.47 MB x 10/3,
9.22 s, 95.07 mWh, ...) is a calculation, not a measurement.

WARNING: this is slow. It does full forward/backward graph passes on
every client, every epoch (10 rounds x 3 epochs x 4 clients), and it
needs torch_geometric + the raw drug graphs / miRNA features
(data/processed/drug_graphs.pt, mirna_features.pt). It is NOT
Kaggle self-contained. Run it on the local machine (CPU or a GPU
with torch_geometric installed), not in the Kaggle notebook cell.
Expect it to take far longer than the LoRA runners.

Method (PDF §4.2, Run 2; repo src/federated_train.py, extended):
  * Full model from the Stage A checkpoint, all parameters trainable.
  * Sample-weighted FedAvg of the FULL state dict each round.
    BatchNorm DOES update here (full state dict is transmitted, so
    there is no stale-stats problem -- unlike LoRA).
  * lr 5e-4 (the repo FedAvg default, not the LoRA 1e-3), batch 64.
  * Validation split: fixed 10% seeded validation subset from each
    client's TRAIN data only. Per-round evaluation is on validation;
    the test set (19,603 out-of-silo samples) is evaluated ONLY at
    the end (final), plus each client's own test split for the
    per-tissue breakdown.
  * Metrics: PCC, SCC, Raw RMSE, Raw MAE, R2. Energy/CO2: CodeCarbon
    (BGD) + constant-intensity CO2 (630 g/kWh, same constant as the
    LoRA runners, so the table is comparable).
  * Uplink: 381,572 params x 4 bytes x 4 clients x 10 rounds
    = 58.23 MB (computed from the rounds actually run).

Run from the repo root:
    python experiments/run_fedavg_dense.py --rounds 10 --epochs 3 --seed 42

Saves results/fedavg_dense_benchmark.json,
results/convergence_trajectory_fedavg.json and
results/test_predictions_fedavg.npz.
"""

import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import scipy.stats as stats
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

try:
    from codecarbon import OfflineEmissionsTracker
except ImportError:  # pragma: no cover
    OfflineEmissionsTracker = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# DrugResponseDataset loads data/processed relative to the CWD, so run
# from the repo root; if invoked from elsewhere, move there first.
if not Path("data/processed/target_norm_stats.json").exists():
    os.chdir(PROJECT_ROOT)

from src.dataset import DrugResponseDataset, collate_fn  # noqa: E402
from src.model import GreenFedDTIModel  # noqa: E402

CARBON_INTENSITY_G_PER_KWH = 630.0
TOTAL_PARAMS = 381572

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROCESSED_DIR / "splits"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CLIENT_CONFIGS = [
    {"id": 1, "name": "Lung", "train": "client_1_lung_train.csv",
     "test": "client_1_lung_test.csv"},
    {"id": 2, "name": "Lymphoid", "train": "client_2_lymphoid_train.csv",
     "test": "client_2_lymphoid_test.csv"},
    {"id": 3, "name": "Breast", "train": "client_3_breast_train.csv",
     "test": "client_3_breast_test.csv"},
    {"id": 4, "name": "Esophagus/Stomach",
     "train": "client_4_esophagus_stomach_train.csv",
     "test": "client_4_esophagus_stomach_test.csv"},
]
TEST_FILE = "stageB_other_lineages_test.csv"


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


def evaluate_with_predictions(model, loader, device, y_std, y_mean):
    """Evaluate once; return metrics plus raw + normalised predictions."""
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
        m = compute_metrics([], [], y_std)
        return {**m, "preds_raw": np.array([]), "targets_raw": np.array([]),
                "preds_norm": np.array([]), "targets_norm": np.array([])}
    preds_norm = np.vstack(preds_all).squeeze()
    targets_norm = np.vstack(targets_all).squeeze()
    metrics = compute_metrics(preds_norm, targets_norm, y_std)
    return {**metrics,
            "preds_raw": preds_norm * y_std + y_mean,
            "targets_raw": targets_norm * y_std + y_mean,
            "preds_norm": preds_norm, "targets_norm": targets_norm}


def split_train_val(dataset, client_id, seed, val_fraction):
    """Fixed seeded 10% validation split from ONE client's train data."""
    n = len(dataset)
    n_val = max(1, int(round(val_fraction * n))) if n > 10 else 0
    rng = np.random.RandomState(seed + 1000 * int(client_id))
    perm = rng.permutation(n)
    val_idx = sorted(perm[:n_val].tolist())
    train_idx = sorted(perm[n_val:].tolist())
    return Subset(dataset, train_idx), Subset(dataset, val_idx)


def client_update(model, train_loader, epochs, lr, weight_decay, device):
    """Full-model local training; return the updated full state dict."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = torch.nn.MSELoss()
    for _ in range(epochs):
        for batch in train_loader:
            graphs = batch["drug_graph"].to(device)
            mirna = batch["cell_mirna"].to(device)
            targets = batch["target"].to(device)
            optimizer.zero_grad()
            loss = criterion(model(graphs, mirna), targets)
            loss.backward()
            optimizer.step()
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def average_state_dicts(state_dicts, weights):
    """Sample-weighted FedAvg of full state dicts.

    Floating tensors (weights, BN running stats) are averaged.
    Integer buffers (e.g. BatchNorm num_batches_tracked) are not
    meaningful to average; the global model's value is kept.
    """
    total = sum(weights)
    norm = [w / total for w in weights]
    averaged = {}
    for key in state_dicts[0].keys():
        if state_dicts[0][key].is_floating_point():
            averaged[key] = sum(
                state_dicts[i][key].float() * norm[i] for i in range(len(state_dicts))
            )
        else:
            averaged[key] = state_dicts[0][key]
    return averaged


def main():
    parser = argparse.ArgumentParser(description="Dense full-model FedAvg, 10 rounds (NEW).")
    parser.add_argument("--rounds", type=int, default=10, help="Federated rounds T (PDF: 10).")
    parser.add_argument("--epochs", type=int, default=3, help="Local epochs E per round (PDF: 3).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=5e-4, help="Repo FedAvg default (not LoRA lr).")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    args = parser.parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Dense FedAvg (full model) on device: {device}")
    print("NOTE: full graph passes every epoch -- this is the slow runner by design.")

    with open(PROCESSED_DIR / "target_norm_stats.json", "r") as f:
        norm = json.load(f)
        y_mean, y_std = float(norm["mean"]), float(norm["std"])

    clients, val_sets = [], []
    for cfg in CLIENT_CONFIGS:
        full_ds = DrugResponseDataset(SPLITS_DIR / cfg["train"])
        train_ds, val_ds = split_train_val(full_ds, cfg["id"], args.seed, args.val_fraction)
        clients.append({
            "id": cfg["id"], "name": cfg["name"],
            "loader": DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                 collate_fn=collate_fn,
                                 generator=torch.Generator().manual_seed(args.seed + cfg["id"])),
            "num_samples": len(train_ds),
        })
        val_sets.append(val_ds)
        print(f"Client {cfg['id']} ({cfg['name']}): train {len(train_ds)} / val {len(val_ds)} "
              f"(of {len(full_ds)} total)")
    total_samples = sum(c["num_samples"] for c in clients)
    val_loader = DataLoader(ConcatDataset(val_sets), batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate_fn)

    test_ds = DrugResponseDataset(SPLITS_DIR / TEST_FILE)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=collate_fn)
    print(f"Out-of-silo test set: {len(test_ds)} samples (evaluated ONCE, at the end)")

    global_model = GreenFedDTIModel(
        node_features=9, mirna_dim=734, hidden_dim=128, gin_layers=3, dropout=0.2,
    ).to(device)
    ckpt = torch.load(CHECKPOINT_DIR / "stageA_best.pt", map_location=device, weights_only=False)
    global_model.load_state_dict(ckpt["model_state_dict"])

    total_params = sum(p.numel() for p in global_model.parameters())
    payload_per_client_mb = (total_params * 4.0) / (1024.0 * 1024.0)
    total_comm_mb = payload_per_client_mb * len(clients) * args.rounds
    print(f"\nFull-model parameters: {total_params}")
    print(f"Uplink per client/round: {payload_per_client_mb:.4f} MB | "
          f"Total ({args.rounds} rounds, {len(clients)} clients): {total_comm_mb:.4f} MB")

    tracker = None
    if OfflineEmissionsTracker is None:
        print("WARNING: codecarbon is not installed -- energy/CO2 will be None. "
              "Install it first: pip install codecarbon")
    else:
        tracker = OfflineEmissionsTracker(country_iso_code="BGD",
                                          output_dir=str(PROJECT_ROOT), log_level="warning")
        tracker.start()

    t0 = time.time()
    trajectory = []
    print(f"Starting {args.rounds} Federated Rounds (seed {args.seed})...")
    for r in range(1, args.rounds + 1):
        global_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}
        local_states, client_weights = [], []
        for client in clients:
            local_model = copy.deepcopy(global_model).to(device)
            local_model.load_state_dict(global_state)
            updated = client_update(local_model, client["loader"], args.epochs,
                                    args.lr, 1e-5, device)
            local_states.append(updated)
            client_weights.append(client["num_samples"] / total_samples)
        global_model.load_state_dict(average_state_dicts(local_states, client_weights))
        val = evaluate_with_predictions(global_model, val_loader, device, y_std, y_mean)
        trajectory.append({"round": r, "val_pcc": val["pcc"], "val_scc": val["scc"],
                           "val_rmse_raw": val["rmse_raw"], "val_mae_raw": val["mae_raw"],
                           "val_r2": val["r2"], "val_n": val["n"]})
        print(f"  Round {r}/{args.rounds} | Val PCC: {val['pcc']:.4f} | SCC: {val['scc']:.4f} | "
              f"Raw RMSE: {val['rmse_raw']:.4f} | R2: {val['r2']:.4f}")

    wall_clock = time.time() - t0
    energy_kwh, co2_codecarbon_g = None, None
    if tracker is not None:
        tracker.stop()
        energy_kwh = float(tracker.final_emissions_data.energy_consumed)
        co2_codecarbon_g = float(tracker.final_emissions_data.emissions) * 1000.0
    energy_mwh = energy_kwh * 1e6 if energy_kwh is not None else None
    co2_constant_g = energy_kwh * CARBON_INTENSITY_G_PER_KWH if energy_kwh is not None else None

    final = evaluate_with_predictions(global_model, test_loader, device, y_std, y_mean)

    per_tissue = []
    for cfg in CLIENT_CONFIGS:
        tds = DrugResponseDataset(SPLITS_DIR / cfg["test"])
        tm = evaluate_with_predictions(
            global_model, DataLoader(tds, batch_size=args.batch_size, shuffle=False,
                                     collate_fn=collate_fn),
            device, y_std, y_mean)
        per_tissue.append({"client_id": cfg["id"], "client_name": cfg["name"],
                           "n": tm["n"], "pcc": tm["pcc"], "scc": tm["scc"],
                           "rmse_raw": tm["rmse_raw"], "mae_raw": tm["mae_raw"], "r2": tm["r2"]})

    result_data = {
        "paradigm": "FedAvg Full Model (Dense Baseline)",
        "config": {"rounds": args.rounds, "epochs_per_round": args.epochs,
                   "seed": args.seed, "lr": args.lr, "batch_size": args.batch_size,
                   "val_fraction": args.val_fraction, "n_clients": len(clients),
                   "train_samples": total_samples,
                   "val_samples": sum(len(v) for v in val_sets),
                   "test_samples": len(test_ds)},
        "total_parameters": total_params,
        "uplink_per_client_round_mb": round(payload_per_client_mb, 5),
        "total_comm_mb": round(total_comm_mb, 5),
        "wall_clock_s": round(wall_clock, 2),
        "time_per_round_s": round(wall_clock / args.rounds, 4),
        "energy_total_mwh": None if energy_mwh is None else round(energy_mwh, 4),
        "energy_per_round_mwh": None if energy_mwh is None else round(energy_mwh / args.rounds, 4),
        "co2_total_g_codecarbon": None if co2_codecarbon_g is None else round(co2_codecarbon_g, 4),
        "co2_total_g_constant_630": None if co2_constant_g is None else round(co2_constant_g, 4),
        "carbon_intensity_g_per_kwh": CARBON_INTENSITY_G_PER_KWH,
        "final_test": {"pcc": final["pcc"], "scc": final["scc"],
                       "rmse_raw": final["rmse_raw"], "mae_raw": final["mae_raw"],
                       "r2": final["r2"], "n": final["n"]},
        "per_tissue": per_tissue,
        "validation_trajectory": trajectory,
    }

    output_file = RESULTS_DIR / "fedavg_dense_benchmark.json"
    with open(output_file, "w") as f:
        json.dump(result_data, f, indent=4)
    with open(RESULTS_DIR / "convergence_trajectory_fedavg.json", "w") as f:
        json.dump({"config": result_data["config"], "validation_trajectory": trajectory,
                   "final_test": result_data["final_test"]}, f, indent=4)
    np.savez_compressed(
        RESULTS_DIR / "test_predictions_fedavg.npz",
        predictions_raw=final["preds_raw"], targets_raw=final["targets_raw"],
        predictions_norm=final["preds_norm"], targets_norm=final["targets_norm"],
        y_mean=np.array(y_mean), y_std=np.array(y_std))

    torch.save({"model_state_dict": global_model.state_dict(), "num_rounds": args.rounds},
               CHECKPOINT_DIR / "stageB_fedavg_global_10r.pt")

    print("\n================ FEDAVG DENSE BENCHMARK RESULTS ================")
    print(f"Total Comm Payload: {total_comm_mb:.4f} MB")
    print(f"Zero-Shot PCC:      {final['pcc']:.4f}")
    print(f"Zero-Shot SCC:      {final['scc']:.4f}")
    print(f"Zero-Shot Raw RMSE: {final['rmse_raw']:.4f}")
    print(f"Zero-Shot Raw MAE:  {final['mae_raw']:.4f}")
    print(f"Zero-Shot R2 Score: {final['r2']:.4f}")
    if energy_mwh is not None:
        print(f"Total Energy:       {energy_mwh:.4f} mWh ({energy_mwh / args.rounds:.4f} mWh/round)")
        print(f"Total CO2 (CodeCarbon): {co2_codecarbon_g:.4f} g CO2")
        print(f"Total CO2 (630 g/kWh):  {co2_constant_g:.4f} g CO2  <-- use this in the paper table")
    print(f"Saved results to:    {output_file}")
    print("================================================================\n")


if __name__ == "__main__":
    main()
