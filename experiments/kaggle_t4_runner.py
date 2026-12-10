"""Green-FedDTI: self-contained Kaggle (Tesla T4 / CPU) federated LoRA runner.

Golden standard: the paper PDF Green__2.pdf (NOT the GitHub manuscript).
Methodology it must match (PDF §3-§4, Tables 2-3):
  Stage A backbone frozen, cached 128-d drug + 128-d cell embeddings
  (256-d fused input), Stage B federated LoRA r=8, alpha=16, into the
  fusion head (5,128 trainable params, 1.34%), independent sample-weighted
  averaging of A and B, K=4 tissue clients, T=10 rounds, E=3 local
  epochs, batch 64, AdamW lr 1e-3, evaluate on the 19,603-sample
  out-of-silo test set, CodeCarbon (BGD) energy + CO2.

Self-contained: no ``src/`` imports, no torch_geometric, no rdkit --
only stdlib + numpy/pandas/scipy/torch/codecarbon, all preinstalled
(or one pip install) on Kaggle. Based on the 10-round Kaggle code in
the Antigravity conversation, with the fixes listed in README_FIXES.md.

Fixes vs. that code:
  * argparse (--rounds 10 --epochs 3 --seed 42 --rank 8 --data-dir .)
  * set_seed() for random / numpy / torch.
  * BatchNorm frozen: after every local_model.train(), freeze_batchnorm()
    re-applies bn.eval(), so BatchNorm running stats never update
    locally (only LoRA A/B are transmitted, so local BN drift would be
    silently discarded). Dropout stays active. See src/lora.py.
  * Validation split: a fixed 10% seeded validation subset carved from
    each client's TRAIN csv only -- never from stageB_other_lineages_test.csv.
    Per-round evaluation is on validation; the test set is evaluated
    ONLY at the end (final). Both trajectories are saved.
  * Metrics: PCC, SCC, Raw RMSE, Raw MAE, R2 (all raw, via y_std),
    plus per-tissue breakdown (each client's test csv) and, when the
    test csv has a Lineage column, a per-lineage breakdown.
  * CO2: CodeCarbon value AND a constant-intensity value with one
    explicit constant CARBON_INTENSITY_G_PER_KWH = 630.0, so CPU and
    T4 tables use the same intensity. (The PDF's own Table 3 implies
    0.63 kg/kWh for CPU/FedAvg but 0.691 kg/kWh for T4; the constant
    value is the comparable one. Both are saved and printed.)
  * Wording: "Energy Cut", never a minus sign in front of a reduction
    percentage (the old figure label read as negative energy).
    No energy-cut percentage is printed here at all (no FedAvg
    baseline is measured in this script); compute it in the README
    step from the re-run FedAvg numbers.
  * Asset discovery: --data-dir if it holds the assets, else automatic
    discovery under /kaggle/input (**/*.zip, else loose files) -- the
    /kaggle/input vs /kaggle/working path fix from the Antigravity doc.

Run on Kaggle (one file, kaggle_assets.zip uploaded as a dataset):
    !pip install -q codecarbon
    !python kaggle_t4_runner.py --rounds 10 --epochs 3 --seed 42
Run locally (repo root, assets in data/processed or .):
    python experiments/kaggle_t4_runner.py --data-dir data/processed --rounds 10 --epochs 3 --seed 42

Outputs (in ./results, or /kaggle/working/results on Kaggle):
  results/kaggle_t4_benchmark.json, results/convergence_trajectory_t4.json,
  results/test_predictions_t4.npz
"""

import argparse
import copy
import json
import math
import os
import random
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

try:
    from codecarbon import OfflineEmissionsTracker
except ImportError:  # pragma: no cover - handled at runtime with a clear message
    OfflineEmissionsTracker = None

# One explicit carbon intensity for every runner, so CPU and T4 CO2
# numbers in the paper table are computed on the same basis.
# 630 g CO2 / kWh. CodeCarbon's own value is ALSO saved/reported.
CARBON_INTENSITY_G_PER_KWH = 630.0

CLIENTS = [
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
    """Seed random / numpy / torch (and CUDA) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic cuDNN where safe (small speed cost on GPU).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def freeze_batchnorm(model: nn.Module) -> None:
    """Put every BatchNorm module in eval mode (frozen Stage A stats).

    See src/lora.py: BatchNorm running stats are buffers, never
    transmitted, so they must not drift locally. Call immediately
    after model.train(); Dropout is untouched and stays active.
    ``track_running_stats`` is NOT set to False (that would break
    load_state_dict against the Stage A checkpoint).
    """
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            module.eval()


# ---------------------------------------------------------------- LoRA


class LoRALinear(nn.Module):
    """Linear layer augmented with Low-Rank Adaptation (LoRA)."""

    def __init__(self, base_linear: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.scaling = alpha / rank if rank > 0 else 1.0
        self.weight = nn.Parameter(base_linear.weight.data.clone(), requires_grad=False)
        if base_linear.bias is not None:
            self.bias = nn.Parameter(base_linear.bias.data.clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)
        if rank > 0:
            self.lora_A = nn.Parameter(torch.zeros(rank, self.in_features))
            self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.weight, self.bias)
        if self.rank > 0:
            lora_out = (x @ self.lora_A.t()) @ self.lora_B.t() * self.scaling
            return base_out + lora_out
        return base_out


class LoRAFusionRegressor(nn.Module):
    """Fusion regression head with LoRA adapters injected into Linear layers."""

    def __init__(self, base_regressor: nn.Sequential, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.layers = nn.ModuleList()
        self.rank = rank
        for module in base_regressor:
            if isinstance(module, nn.Linear):
                self.layers.append(LoRALinear(module, rank=rank, alpha=alpha))
            else:
                # deepcopy: own a copy, do not share the base modules.
                mod_copy = copy.deepcopy(module)
                for p in mod_copy.parameters():
                    p.requires_grad = False
                mod_copy.eval()
                self.layers.append(mod_copy)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def set_bn_eval(self) -> None:
        freeze_batchnorm(self)

    def get_lora_state_dict(self):
        return {
            k: v.data.clone()
            for k, v in self.named_parameters()
            if v.requires_grad and ("lora_A" in k or "lora_B" in k)
        }

    def load_lora_state_dict(self, lora_dict):
        state = self.state_dict()
        for k, v in lora_dict.items():
            if k in state:
                state[k].copy_(v)


def aggregate_lora_independent(client_states, client_weights):
    """Independent, sample-weighted averaging of A and B (unchanged math)."""
    total_w = sum(client_weights)
    norm_w = [w / total_w for w in client_weights]
    aggregated = {}
    for key in client_states[0].keys():
        aggregated[key] = sum(
            client_states[i][key] * norm_w[i] for i in range(len(client_states))
        )
    return aggregated


# ---------------------------------------------------------------- data


class CachedEmbeddingDataset(Dataset):
    """Cached-embedding dataset (frozen Stage A embeddings, 256-d fused)."""

    def __init__(self, split_csv, drug_embs, cell_embs, y_mean, y_std):
        self.df = pd.read_csv(split_csv)
        valid_mask = (
            self.df["DRUG_ID"].astype(str).isin(drug_embs)
            & self.df["ModelID"].astype(str).isin(cell_embs)
        )
        dropped = int(len(self.df) - int(valid_mask.sum()))
        if dropped:
            print(f"[{Path(split_csv).name}] Dropped {dropped} unmapped records.")
        self.df = self.df[valid_mask].reset_index(drop=True)
        self.drug_ids = self.df["DRUG_ID"].astype(str).tolist()
        self.cell_ids = self.df["ModelID"].astype(str).tolist()
        # Lineage column, when present (used for the per-lineage breakdown
        # of the test set). Absent -> per-lineage is skipped gracefully.
        self.lineage = (
            self.df["Lineage"].astype(str).tolist() if "Lineage" in self.df.columns else None
        )
        norm_targets = (self.df["LN_IC50"].values - y_mean) / y_std
        self.targets = torch.tensor(norm_targets, dtype=torch.float32).unsqueeze(1)
        self.drug_embs = drug_embs
        self.cell_embs = cell_embs

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        return torch.cat(
            [self.drug_embs[self.drug_ids[idx]], self.cell_embs[self.cell_ids[idx]]],
            dim=-1,
        ), self.targets[idx]


def compute_metrics(preds_norm, targets_norm, y_std):
    """PCC / SCC / Raw RMSE / Raw MAE / R2. Raw = normalised * y_std.

    R2 is scale-invariant, so computing it on normalised values gives
    the same number as on raw values. Guards against degenerate inputs
    (n < 2, constant targets, NaN correlations) instead of crashing.
    """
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
    """Evaluate once; return metrics plus raw + normalised predictions.

    Callers decide WHEN to call this: per-round on validation, and
    exactly once at the end on the test set.
    """
    model.eval()
    preds_all, targets_all = [], []
    with torch.no_grad():
        for features, targets in loader:
            preds = model(features.to(device))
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


def split_train_val(dataset, client_id, seed, val_fraction):
    """Fixed seeded 10% validation split from ONE client's train data.

    Returns (train_subset, val_subset). The split is per-client
    (stratified by client file), reproducible from the seed, and never
    touches the test set.
    """
    n = len(dataset)
    n_val = max(1, int(round(val_fraction * n))) if n > 10 else 0
    rng = np.random.RandomState(seed + 1000 * int(client_id))
    perm = rng.permutation(n)
    val_idx = sorted(perm[:n_val].tolist())
    train_idx = sorted(perm[n_val:].tolist())
    return Subset(dataset, train_idx), Subset(dataset, val_idx)


def resolve_data_dir(args):
    """Find the assets directory (the /kaggle/input path fix).

    Priority: (1) --data-dir if it holds target_norm_stats.json;
    (2) /kaggle/input: first **/*.zip extracted to the working dir,
    else loose .pt/.csv/.json files copied there; (3) --data-dir as given
    (will fail loudly with a clear message if assets are missing).
    Returns (data_dir, working_dir).
    """
    working_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
    requested = Path(args.data_dir)
    if (requested / "target_norm_stats.json").exists():
        return requested, working_dir
    # Repo-root layout: assets live in data/processed/, so a bare
    # "--data-dir ." from the repo root should find them there.
    for candidate in (requested / "data" / "processed",
                      working_dir / "data" / "processed"):
        if (candidate / "target_norm_stats.json").exists():
            return candidate, working_dir
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        zips = sorted(kaggle_input.glob("**/*.zip"))
        if zips:
            print(f"Found archive in /kaggle/input: {zips[0]}. Unzipping to {working_dir}...")
            with zipfile.ZipFile(zips[0], "r") as zf:
                zf.extractall(working_dir)
            print("Assets successfully unzipped.")
            return working_dir, working_dir
        loose = [f for f in kaggle_input.glob("**/*")
                 if f.is_file() and f.suffix in {".pt", ".csv", ".json", ".py"}]
        if loose:
            for f in loose:
                shutil.copy(f, working_dir / f.name)
            print(f"Copied {len(loose)} asset files from /kaggle/input to {working_dir}.")
            return working_dir, working_dir
    return requested, working_dir


def main():
    parser = argparse.ArgumentParser(description="Green-FedDTI Kaggle T4 federated LoRA runner (fixed).")
    parser.add_argument("--rounds", type=int, default=10, help="Federated rounds T (PDF: 10).")
    parser.add_argument("--epochs", type=int, default=3, help="Local epochs E per round (PDF: 3).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank r (PDF: 8).")
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-fraction", type=float, default=0.10,
                        help="Fraction of each client's TRAIN data held out as validation.")
    parser.add_argument("--data-dir", type=str, default=".",
                        help="Assets dir; '.' means auto-discover under /kaggle/input on Kaggle.")
    args = parser.parse_args()
    set_seed(args.seed)

    data_dir, working_dir = resolve_data_dir(args)
    results_dir = working_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"Data dir: {data_dir}\nWorking dir: {working_dir}\nResults dir: {results_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Executing on device: {device} ({gpu_name})")
    if torch.cuda.is_available():
        print(f"Dedicated VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024 ** 3):.2f} GB")

    with open(data_dir / "target_norm_stats.json") as f:
        norm = json.load(f)
    y_mean, y_std = float(norm["mean"]), float(norm["std"])

    drug_embs = torch.load(data_dir / "cached_drug_embeddings.pt", map_location="cpu", weights_only=False)
    cell_embs = torch.load(data_dir / "cached_cell_embeddings.pt", map_location="cpu", weights_only=False)

    clients, val_sets = [], []
    for cfg in CLIENTS:
        full_ds = CachedEmbeddingDataset(data_dir / cfg["train"], drug_embs, cell_embs, y_mean, y_std)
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

    test_ds = CachedEmbeddingDataset(data_dir / TEST_FILE, drug_embs, cell_embs, y_mean, y_std)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    print(f"Out-of-silo test set: {len(test_ds)} samples (evaluated ONCE, at the end)")

    base_regressor = nn.Sequential(
        nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1),
    )
    ckpt = torch.load(data_dir / "stageA_best.pt", map_location="cpu", weights_only=False)
    regressor_weights = {k.replace("regressor.", ""): v
                         for k, v in ckpt["model_state_dict"].items() if "regressor." in k}
    base_regressor.load_state_dict(regressor_weights)
    global_model = LoRAFusionRegressor(base_regressor, rank=args.rank, alpha=args.alpha).to(device)
    lora_params = sum(p.numel() for p in global_model.parameters() if p.requires_grad)
    total_params = 381572
    payload_per_client_mb = (lora_params * 4.0) / (1024.0 * 1024.0)
    total_comm_mb = payload_per_client_mb * len(clients) * args.rounds
    print(f"\nLoRA trainable parameters: {lora_params} ({100.0 * lora_params / total_params:.2f}%)")
    print(f"Uplink per client/round: {payload_per_client_mb:.4f} MB | "
          f"Total ({args.rounds} rounds, {len(clients)} clients): {total_comm_mb:.4f} MB")

    tracker = None
    if OfflineEmissionsTracker is None:
        print("WARNING: codecarbon is not installed -- energy/CO2 will be None. "
              "Install it first: pip install codecarbon")
    else:
        tracker = OfflineEmissionsTracker(country_iso_code="BGD",
                                          output_dir=str(working_dir), log_level="warning")
        tracker.start()

    criterion = nn.MSELoss()
    t0 = time.time()
    trajectory = []
    print(f"\nStarting {args.rounds}-round federated LoRA benchmark on {gpu_name} "
          f"(local epochs: {args.epochs}, seed: {args.seed})...")
    for r in range(1, args.rounds + 1):
        g_state = global_model.get_lora_state_dict()
        client_states, client_weights = [], []
        for client in clients:
            local_model = copy.deepcopy(global_model)
            local_model.load_lora_state_dict(g_state)
            # FIX: train() re-enables BatchNorm updates; freeze them again
            # so running stats stay at their frozen Stage A values.
            local_model.train()
            freeze_batchnorm(local_model)
            opt = torch.optim.AdamW([p for p in local_model.parameters() if p.requires_grad],
                                    lr=args.lr)
            for _ in range(args.epochs):
                for features, targets in client["loader"]:
                    features, targets = features.to(device), targets.to(device)
                    opt.zero_grad()
                    loss = criterion(local_model(features), targets)
                    loss.backward()
                    opt.step()
            client_states.append(local_model.get_lora_state_dict())
            client_weights.append(client["num_samples"] / total_samples)
        global_model.load_lora_state_dict(
            aggregate_lora_independent(client_states, client_weights))
        # Per-round evaluation is on VALIDATION, never on the test set.
        val = evaluate_with_predictions(global_model, val_loader, device, y_std, y_mean)
        row = {"round": r, "val_pcc": val["pcc"], "val_scc": val["scc"],
               "val_rmse_raw": val["rmse_raw"], "val_mae_raw": val["mae_raw"],
               "val_r2": val["r2"], "val_n": val["n"]}
        trajectory.append(row)
        print(f"Round {r:02d}/{args.rounds:02d} | Val PCC: {val['pcc']:.4f} | "
              f"SCC: {val['scc']:.4f} | RMSE: {val['rmse_raw']:.4f} | R2: {val['r2']:.4f}")

    wall_clock = time.time() - t0
    energy_kwh, co2_codecarbon_g = None, None
    if tracker is not None:
        tracker.stop()
        energy_kwh = float(tracker.final_emissions_data.energy_consumed)
        co2_codecarbon_g = float(tracker.final_emissions_data.emissions) * 1000.0
    energy_mwh = energy_kwh * 1e6 if energy_kwh is not None else None
    # Constant-intensity CO2 (the comparable number for the paper table):
    # energy (kWh) x 630 g/kWh. CodeCarbon's own value is reported alongside.
    co2_constant_g = energy_kwh * CARBON_INTENSITY_G_PER_KWH if energy_kwh is not None else None

    # ---- FINAL test evaluation: exactly once, after training ends ----
    final = evaluate_with_predictions(global_model, test_loader, device, y_std, y_mean)

    # Per-tissue breakdown: global model on each client's own test split
    # (PDF Table 4: "performance on each client cohort").
    per_tissue = []
    for cfg in CLIENTS:
        tds = CachedEmbeddingDataset(data_dir / cfg["test"], drug_embs, cell_embs, y_mean, y_std)
        tm = evaluate_with_predictions(
            global_model, DataLoader(tds, batch_size=args.batch_size, shuffle=False),
            device, y_std, y_mean)
        per_tissue.append({"client_id": cfg["id"], "client_name": cfg["name"],
                           "n": tm["n"], "pcc": tm["pcc"], "scc": tm["scc"],
                           "rmse_raw": tm["rmse_raw"], "mae_raw": tm["mae_raw"], "r2": tm["r2"]})
    # Per-lineage breakdown of the out-of-silo test set, when available.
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

    benchmark = {
        "paradigm": f"Green-FedDTI (LoRA r={args.rank})",
        "hardware": gpu_name, "device": str(device),
        "config": {"rounds": args.rounds, "epochs_per_round": args.epochs,
                   "seed": args.seed, "rank": args.rank, "alpha": args.alpha,
                   "lr": args.lr, "batch_size": args.batch_size,
                   "val_fraction": args.val_fraction, "n_clients": len(clients),
                   "train_samples": total_samples, "val_samples": sum(len(v) for v in val_sets),
                   "test_samples": len(test_ds)},
        "trainable_parameters": lora_params,
        "trainable_parameters_pct": round(100.0 * lora_params / total_params, 2),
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
    with open(results_dir / "kaggle_t4_benchmark.json", "w") as f:
        json.dump(benchmark, f, indent=4)
    with open(results_dir / "convergence_trajectory_t4.json", "w") as f:
        json.dump({"config": benchmark["config"], "validation_trajectory": trajectory,
                   "final_test": benchmark["final_test"]}, f, indent=4)
    np.savez_compressed(
        results_dir / "test_predictions_t4.npz",
        predictions_raw=final["preds_raw"], targets_raw=final["targets_raw"],
        predictions_norm=final["preds_norm"], targets_norm=final["targets_norm"],
        y_mean=np.array(y_mean), y_std=np.array(y_std))

    print("\n================ KAGGLE T4 HARDWARE BENCHMARK ================")
    print(f"Device:                 {gpu_name}")
    print(f"Rounds / Local Epochs:  {args.rounds} rounds / {args.epochs} epochs (seed {args.seed})")
    print(f"Wall-Clock Duration:    {wall_clock:.2f} s ({wall_clock / args.rounds:.2f} s/round)")
    if energy_mwh is not None:
        print(f"Total Compute Energy:   {energy_mwh:.4f} mWh ({energy_mwh / args.rounds:.4f} mWh/round)")
        print(f"Total CO2 (CodeCarbon): {co2_codecarbon_g:.4f} g CO2")
        print(f"Total CO2 (630 g/kWh):  {co2_constant_g:.4f} g CO2  <-- use this in the paper table")
    print(f"Total Uplink:           {total_comm_mb:.4f} MB")
    print(f"Zero-Shot Test PCC (r): {final['pcc']:.4f}")
    print(f"Zero-Shot Test SCC (p): {final['scc']:.4f}")
    print(f"Zero-Shot Raw RMSE:     {final['rmse_raw']:.4f}")
    print(f"Zero-Shot Raw MAE:      {final['mae_raw']:.4f}")
    print(f"Zero-Shot R2 Score:     {final['r2']:.4f}")
    print("Per-tissue (client test splits):")
    for row in per_tissue:
        print(f"  {row['client_name']:<20} n={row['n']:<6} PCC: {row['pcc']:.4f} | "
              f"RMSE: {row['rmse_raw']:.4f} | MAE: {row['mae_raw']:.4f} | R2: {row['r2']:.4f}")
    print(f"Saved: {results_dir / 'kaggle_t4_benchmark.json'}")
    print(f"Saved: {results_dir / 'convergence_trajectory_t4.json'}")
    print(f"Saved: {results_dir / 'test_predictions_t4.npz'}")
    print("==============================================================\n")


if __name__ == "__main__":
    main()
