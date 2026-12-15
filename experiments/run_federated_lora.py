"""Green-FedDTI federated LoRA runner, local CPU/GPU (fixed drop-in for
``experiments/run_federated_lora.py``, repo commit 7ab04b9).

Golden standard: the paper PDF Green__2.pdf (NOT the GitHub manuscript).
Methodology (PDF §3-§4, Table 2): frozen cached embeddings (256-d fused),
Stage B LoRA r=8, alpha=16, independent sample-weighted A/B aggregation,
K=4 clients, T=10 rounds, E=3 local epochs, batch 64, AdamW lr 1e-3,
19,603-sample out-of-silo test set, CodeCarbon (BGD) energy + CO2.

Fixes vs. the repo version (see README_FIXES.md for the full list):
  * argparse --rounds 10 --epochs 3 --seed 42 (was hardcoded 3 / 1, no seed).
  * set_seed() for random / numpy / torch.
  * BatchNorm frozen: client_train_lora() calls model.train() and then
    freeze_batchnorm() (from the fixed src/lora.py), so BatchNorm running
    stats never update locally. Only LoRA A/B are transmitted.
  * Validation split: fixed 10% seeded validation subset from each
    client's TRAIN csv only. Per-round evaluation is on validation;
    the test set is evaluated ONLY at the end (final).
  * Metrics: PCC, SCC, Raw RMSE, Raw MAE, R2 (all raw, via y_std),
    plus per-tissue breakdown (each client's test csv) and per-lineage
    breakdown when the test csv has a Lineage column.
  * Energy/CO2: CodeCarbon (BGD) + a constant-intensity CO2 value
    (CARBON_INTENSITY_G_PER_KWH = 630.0) so CPU and T4 tables use the
    same intensity. Both values are saved.
  * Saves results/federated_lora_benchmark.json,
    results/convergence_trajectory_cpu.json and
    results/test_predictions_cpu.npz, plus the LoRA checkpoint.

Drop-in notes: keeps the repo's CachedEmbeddingDataset, CLIENT_CONFIGS
(now also carrying each client's test file), paths (PROJECT_ROOT based),
and the public names used by run_rank_ablation.py
(CLIENT_CONFIGS, CachedEmbeddingDataset, client_train_lora,
evaluate_cached). Requires the fixed src/lora.py alongside it.

Run from the repo root:
    python experiments/run_federated_lora.py --rounds 10 --epochs 3 --seed 42

Aggregation ablation: --unweighted (default OFF) switches server
aggregation from sample-count weights to equal client weights (1/K)
and writes results/aggregation_unweighted_benchmark.json (plus
unweighted trajectory/predictions/checkpoint) instead of the main
result files. With the flag off, behaviour, weights and output
files are identical to the fixed seed-42 runner.
"""

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

try:
    from codecarbon import OfflineEmissionsTracker
except ImportError:  # pragma: no cover
    OfflineEmissionsTracker = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lora import LoRAFusionRegressor, aggregate_lora_independent, freeze_batchnorm  # noqa: E402
from src.model import GreenFedDTIModel  # noqa: E402

# One explicit carbon intensity for every runner, so CPU and T4 CO2
# numbers in the paper table are computed on the same basis.
CARBON_INTENSITY_G_PER_KWH = 630.0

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


class CachedEmbeddingDataset(Dataset):
    """Cached-embedding dataset (frozen Stage A embeddings, 256-d fused)."""

    def __init__(self, split_csv: Path, drug_emb_dict: dict, cell_emb_dict: dict,
                 y_mean: float, y_std: float):
        self.df = pd.read_csv(split_csv)
        self.drug_embs = drug_emb_dict
        self.cell_embs = cell_emb_dict

        valid_mask = self.df["DRUG_ID"].astype(str).isin(self.drug_embs) & self.df["ModelID"].astype(str).isin(self.cell_embs)
        dropped = int(len(self.df) - int(valid_mask.sum()))
        if dropped:
            print(f"[{Path(split_csv).name}] Dropped {dropped} unmapped records.")
        self.df = self.df[valid_mask].reset_index(drop=True)

        self.drug_ids = self.df["DRUG_ID"].astype(str).tolist()
        self.cell_ids = self.df["ModelID"].astype(str).tolist()
        self.lineage = (
            self.df["Lineage"].astype(str).tolist() if "Lineage" in self.df.columns else None
        )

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


def compute_metrics(preds_norm, targets_norm, y_std):
    """PCC / SCC / Raw RMSE / Raw MAE / R2 (raw = normalised * y_std)."""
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
        for features, targets in loader:
            features = features.to(device)
            preds = model(features)
            preds_all.append(preds.cpu().numpy())
            targets_all.append(targets.numpy())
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


def evaluate_cached(model, loader, device, y_std):
    """Metrics-only evaluation (kept for run_rank_ablation.py).

    Same numbers as evaluate_with_predictions, without the arrays.
    y_mean is not needed for PCC/SCC/RMSE/MAE/R2 (all are computed on
    normalised values and rescaled by y_std only).
    """
    result = evaluate_with_predictions(model, loader, device, y_std, y_mean=0.0)
    return {"rmse_raw": result["rmse_raw"], "pcc": result["pcc"],
            "scc": result["scc"], "mae_raw": result["mae_raw"],
            "r2": result["r2"], "n": result["n"]}


def split_train_val(dataset, client_id, seed, val_fraction):
    """Fixed seeded 10% validation split from ONE client's train data."""
    n = len(dataset)
    n_val = max(1, int(round(val_fraction * n))) if n > 10 else 0
    rng = np.random.RandomState(seed + 1000 * int(client_id))
    perm = rng.permutation(n)
    val_idx = sorted(perm[:n_val].tolist())
    train_idx = sorted(perm[n_val:].tolist())
    return Subset(dataset, train_idx), Subset(dataset, val_idx)


def client_train_lora(model, loader, epochs, lr, weight_decay, device):
    """Train one client's LoRA adapters; return the updated LoRA state.

    FIX: model.train() re-enables BatchNorm updates, so freeze_batchnorm()
    is applied right after it -- BatchNorm then uses the frozen Stage A
    running stats and never updates them, while Dropout stays active.
    """
    model.train()
    freeze_batchnorm(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=lr, weight_decay=weight_decay)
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
    parser = argparse.ArgumentParser(description="Green-FedDTI federated LoRA runner (fixed).")
    parser.add_argument("--rounds", type=int, default=10, help="Federated rounds T (PDF: 10).")
    parser.add_argument("--epochs", type=int, default=3, help="Local epochs E per round (PDF: 3).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank r (PDF: 8).")
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-fraction", type=float, default=0.10,
                        help="Fraction of each client's TRAIN data held out as validation.")
    parser.add_argument("--unweighted", action="store_true",
                        help="Aggregation ablation: equal client weights (1/K) "
                             "instead of sample-count weights. Default off = "
                             "sample-weighted, identical to the main run.")
    args = parser.parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing Federated LoRA (Green-FedDTI) on device: {device}")
    print("Aggregation: " + ("UNWEIGHTED (equal 1/K client weights, ablation)"
                             if args.unweighted else
                             "sample-weighted (main Green-FedDTI run)"))

    with open(PROCESSED_DIR / "target_norm_stats.json", "r") as f:
        norm_stats = json.load(f)
        y_mean = float(norm_stats["mean"])
        y_std = float(norm_stats["std"])

    drug_embs = torch.load(PROCESSED_DIR / "cached_drug_embeddings.pt", map_location="cpu", weights_only=False)
    cell_embs = torch.load(PROCESSED_DIR / "cached_cell_embeddings.pt", map_location="cpu", weights_only=False)

    clients, val_sets = [], []
    for cfg in CLIENT_CONFIGS:
        full_ds = CachedEmbeddingDataset(SPLITS_DIR / cfg["train"], drug_embs, cell_embs, y_mean, y_std)
        train_ds, val_ds = split_train_val(full_ds, cfg["id"], args.seed, args.val_fraction)
        clients.append({
            "id": cfg["id"], "name": cfg["name"],
            "loader": DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                 generator=torch.Generator().manual_seed(args.seed + cfg["id"])),
            "num_samples": len(train_ds),
        })
        val_sets.append(val_ds)
        print(f"Client {cfg['id']} ({cfg['name']}): train {len(train_ds)} / val {len(val_ds)} "
              f"(of {len(full_ds)} total)")
    total_samples = sum(c["num_samples"] for c in clients)
    val_loader = DataLoader(ConcatDataset(val_sets), batch_size=args.batch_size, shuffle=False)

    test_ds = CachedEmbeddingDataset(SPLITS_DIR / TEST_FILE, drug_embs, cell_embs, y_mean, y_std)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    print(f"Out-of-silo test set: {len(test_ds)} samples (evaluated ONCE, at the end)")

    base_model = GreenFedDTIModel(node_features=9, mirna_dim=734, hidden_dim=128, gin_layers=3, dropout=0.2)
    stageA_ckpt = torch.load(CHECKPOINT_DIR / "stageA_best.pt", map_location="cpu", weights_only=False)
    base_model.load_state_dict(stageA_ckpt["model_state_dict"])

    global_lora_model = LoRAFusionRegressor(base_model.regressor, rank=args.rank, alpha=args.alpha).to(device)

    lora_params = sum(p.numel() for p in global_lora_model.parameters() if p.requires_grad)
    total_params = 381572
    payload_per_client_mb = (lora_params * 4.0) / (1024.0 * 1024.0)
    total_comm_mb = payload_per_client_mb * len(clients) * args.rounds

    print(f"\nLoRA Trainable Parameters: {lora_params} ({100.0 * lora_params / total_params:.2f}%)")
    print(f"Uplink Payload Per Client/Round: {payload_per_client_mb:.4f} MB")
    print(f"Total Uplink Payload ({args.rounds} rounds, {len(clients)} clients): {total_comm_mb:.4f} MB")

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
        global_lora_state = global_lora_model.get_lora_state_dict()
        client_lora_states, client_weights = [], []
        for client in clients:
            local_model = copy.deepcopy(global_lora_model)
            local_model.load_lora_state_dict(global_lora_state)
            updated_lora = client_train_lora(local_model, client["loader"], args.epochs,
                                             args.lr, 1e-5, device)
            client_lora_states.append(updated_lora)
            client_weights.append(1.0 / len(clients) if args.unweighted
                                  else client["num_samples"] / total_samples)
        aggregated_lora = aggregate_lora_independent(client_lora_states, client_weights)
        global_lora_model.load_lora_state_dict(aggregated_lora)
        # Per-round evaluation is on VALIDATION, never on the test set.
        val = evaluate_with_predictions(global_lora_model, val_loader, device, y_std, y_mean)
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

    # ---- FINAL test evaluation: exactly once, after training ends ----
    final = evaluate_with_predictions(global_lora_model, test_loader, device, y_std, y_mean)

    per_tissue = []
    for cfg in CLIENT_CONFIGS:
        tds = CachedEmbeddingDataset(SPLITS_DIR / cfg["test"], drug_embs, cell_embs, y_mean, y_std)
        tm = evaluate_with_predictions(
            global_lora_model, DataLoader(tds, batch_size=args.batch_size, shuffle=False),
            device, y_std, y_mean)
        per_tissue.append({"client_id": cfg["id"], "client_name": cfg["name"],
                           "n": tm["n"], "pcc": tm["pcc"], "scc": tm["scc"],
                           "rmse_raw": tm["rmse_raw"], "mae_raw": tm["mae_raw"], "r2": tm["r2"]})
    per_lineage = []
    if test_ds.lineage is not None:
        preds, targets = final["preds_norm"], final["targets_norm"]
        for lineage in sorted(set(test_ds.lineage)):
            idx = [i for i, lab in enumerate(test_ds.lineage) if lab == lineage]
            if len(idx) >= 10:
                m = compute_metrics(preds[idx], targets[idx], y_std)
                per_lineage.append({"lineage": lineage, **m})
    else:
        print("WARNING: test csv has no Lineage column -- per-lineage breakdown skipped.")

    result_data = {
        "paradigm": f"Green-FedDTI (LoRA r={args.rank})"
                    + (" [unweighted aggregation ablation]" if args.unweighted else ""),
        "config": {"rounds": args.rounds, "epochs_per_round": args.epochs,
                   "seed": args.seed, "rank": args.rank, "alpha": args.alpha,
                   "lr": args.lr, "batch_size": args.batch_size,
                   "val_fraction": args.val_fraction, "n_clients": len(clients),
                   "train_samples": total_samples,
                   "val_samples": sum(len(v) for v in val_sets),
                   "test_samples": len(test_ds),
                   **({"aggregation": "unweighted_equal_1_over_K"}
                      if args.unweighted else {})},
        "trainable_parameters": lora_params,
        "trainable_parameters_pct": round(100.0 * lora_params / 381572, 2),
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
        "per_lineage_test": per_lineage,
        "validation_trajectory": trajectory,
    }

    suffix = "_unweighted" if args.unweighted else ""
    output_file = RESULTS_DIR / ("aggregation_unweighted_benchmark.json"
                                 if args.unweighted else "federated_lora_benchmark.json")
    with open(output_file, "w") as f:
        json.dump(result_data, f, indent=4)
    with open(RESULTS_DIR / f"convergence_trajectory_cpu{suffix}.json", "w") as f:
        json.dump({"config": result_data["config"], "validation_trajectory": trajectory,
                   "final_test": result_data["final_test"]}, f, indent=4)
    np.savez_compressed(
        RESULTS_DIR / f"test_predictions_cpu{suffix}.npz",
        predictions_raw=final["preds_raw"], targets_raw=final["targets_raw"],
        predictions_norm=final["preds_norm"], targets_norm=final["targets_norm"],
        y_mean=np.array(y_mean), y_std=np.array(y_std))

    checkpoint_file = CHECKPOINT_DIR / f"stageB_green_feddti_lora_global{suffix}.pt"
    torch.save(global_lora_model.get_lora_state_dict(), checkpoint_file)

    print("\n================ FEDERATED LORA BENCHMARK RESULTS ================")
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
    print("Per-tissue (client test splits):")
    for row in per_tissue:
        print(f"  {row['client_name']:<20} n={row['n']:<6} PCC: {row['pcc']:.4f} | "
              f"RMSE: {row['rmse_raw']:.4f} | MAE: {row['mae_raw']:.4f} | R2: {row['r2']:.4f}")
    print(f"Saved checkpoint to: checkpoints/{checkpoint_file.name}")
    print(f"Saved results to:    {output_file}")
    print("==================================================================\n")


if __name__ == "__main__":
    main()
