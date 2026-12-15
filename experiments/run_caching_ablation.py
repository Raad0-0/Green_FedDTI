"""Green-FedDTI embedding-caching ablation (fixed drop-in for
``experiments/run_caching_ablation.py``).

Question: what does offline embedding caching save on the client?
Scope (same as the old run, now stated explicitly): ONE client
(default Client 1, Lung), ONE local epoch (default), LoRA r=8 fusion
head, batch 64, AdamW lr 1e-3. This is NOT a full federated round:
the main Green round is 4 clients x 3 epochs, so these numbers must
not be compared directly with the hardware table's per-round values
without stating the scope.

  * Cache ON : train the LoRA head on precomputed 256-d fused
    embeddings (cached_drug_embeddings.pt / cached_cell_embeddings.pt).
    The GIN / miRNA encoders never run.
  * Cache OFF: same records, same order, same initial LoRA state,
    same optimiser -- but drug/cell embeddings are recomputed online
    through the frozen Stage A encoders for every batch, then the
    same LoRA head is trained on the fused result.

Fixes vs. the old repo version:
  * Seed: --seed 42 (was: no seed). Both modes get the identical
    LoRA initialisation, identical shuffle order and identical
    dropout sequence, so the only difference is online encoding.
  * Identical records: both modes train on exactly the same filtered
    record list (intersection of cached embeddings, drug graphs and
    miRNA features). The old code filtered the two modes through two
    different dataset classes, so sample counts could differ.
  * Encoders frozen AND in eval mode in Cache OFF, encoding under
    no_grad. The old code called model.train(), so GIN BatchNorm
    running stats updated and encoder dropout was active -- Cache OFF
    was not even computing the same embeddings that were cached
    (cache_embeddings.py runs in eval mode), and gradients flowed
    back through the frozen encoders.
  * BatchNorm frozen in the LoRA head (freeze_batchnorm), as in the
    fixed main runners. The old code let head BatchNorm drift.
  * AdamW weight_decay=1e-5, matching the main runners (old code
    silently used the PyTorch default 0.01).
  * Paths are PROJECT_ROOT based. The old Cache OFF path went through
    src/dataset.py, whose PROCESSED_DIR is the relative path
    "data/processed", so it only worked from the repo root.
  * Energy: CodeCarbon OfflineEmissionsTracker (BGD), same as the
    main runners, with a clear warning if codecarbon is missing
    (old code crashed via src/energy_tracker). CO2 is reported both
    as CodeCarbon's value and at the constant 630 g/kWh used in the
    paper tables.
  * One untimed warmup batch per mode (discarded, model rebuilt
    fresh) so first-batch kernel/loader overhead does not penalise
    Cache ON for running first. --repeats N averages N timed repeats.
  * results/caching_ablation_benchmark.json now records the full
    config/scope (client, samples, epochs, seed, device) alongside
    the old keys (cache_on/cache_off duration_sec/energy_mwh,
    speedup_ratio, energy_reduction_pct).

Run from the repo root (activate .venv first so codecarbon exists):
    python experiments/run_caching_ablation.py --seed 42 --client 1 --epochs 1
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

try:
    from codecarbon import OfflineEmissionsTracker
except ImportError:  # pragma: no cover
    OfflineEmissionsTracker = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lora import LoRAFusionRegressor, freeze_batchnorm  # noqa: E402
from src.model import GreenFedDTIModel  # noqa: E402

CARBON_INTENSITY_G_PER_KWH = 630.0

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROCESSED_DIR / "splits"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CLIENT_CONFIGS = {
    1: {"name": "Lung", "train": "client_1_lung_train.csv"},
    2: {"name": "Lymphoid", "train": "client_2_lymphoid_train.csv"},
    3: {"name": "Breast", "train": "client_3_breast_train.csv"},
    4: {"name": "Esophagus/Stomach",
        "train": "client_4_esophagus_stomach_train.csv"},
}

REQUIRED_FILES = [
    PROCESSED_DIR / "target_norm_stats.json",
    PROCESSED_DIR / "cached_drug_embeddings.pt",
    PROCESSED_DIR / "cached_cell_embeddings.pt",
    PROCESSED_DIR / "drug_graphs.pt",
    PROCESSED_DIR / "mirna_features.pt",
    CHECKPOINT_DIR / "stageA_best.pt",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def graph_for(drug_graphs, drug_id_str):
    """Drug graph dict keys may be int or str depending on provenance."""
    if drug_id_str in drug_graphs:
        return drug_graphs[drug_id_str]
    return drug_graphs[int(drug_id_str)]


class AblationDataset(Dataset):
    """One record list, served two ways (cached vs online encoding).

    Records are filtered once, to the intersection of cached
    embeddings, drug graphs and miRNA features, so Cache ON and
    Cache OFF train on exactly the same samples in the same order.
    """

    def __init__(self, split_csv, drug_embs, cell_embs, drug_graphs,
                 mirna_features, y_mean, y_std, cache_on):
        df = pd.read_csv(split_csv)
        keep = []
        for _, row in df.iterrows():
            drug_id, cell_id = str(row["DRUG_ID"]), str(row["ModelID"])
            if (drug_id in drug_embs and cell_id in cell_embs
                    and cell_id in mirna_features
                    and (drug_id in drug_graphs
                         or int(drug_id) in drug_graphs)):
                keep.append((drug_id, cell_id, float(row["LN_IC50"])))
        dropped = len(df) - len(keep)
        if dropped:
            print(f"[{Path(split_csv).name}] Dropped {dropped} unmapped records "
                  f"(same filter for Cache ON and OFF).")
        self.records = keep
        self.drug_embs, self.cell_embs = drug_embs, cell_embs
        self.drug_graphs, self.mirna_features = drug_graphs, mirna_features
        self.y_mean, self.y_std = y_mean, y_std
        self.cache_on = cache_on

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        drug_id, cell_id, raw_target = self.records[idx]
        target = torch.tensor([(raw_target - self.y_mean) / self.y_std],
                              dtype=torch.float32)
        if self.cache_on:
            fused = torch.cat([self.drug_embs[drug_id],
                               self.cell_embs[cell_id]], dim=-1)
            return fused, target
        graph = graph_for(self.drug_graphs, drug_id).clone()
        mirna = self.mirna_features[cell_id].clone()
        return graph, mirna, target


def collate_off(batch):
    from torch_geometric.data import Batch
    graphs = Batch.from_data_list([item[0] for item in batch])
    mirnas = torch.stack([item[1] for item in batch], dim=0)
    targets = torch.stack([item[2] for item in batch], dim=0)
    return graphs, mirnas, targets


def build_models(device, rank, alpha, seed):
    """Fresh Stage A model + LoRA head; identical init for a given seed."""
    set_seed(seed)
    base_model = GreenFedDTIModel(node_features=9, mirna_dim=734,
                                  hidden_dim=128, gin_layers=3, dropout=0.2)
    ckpt = torch.load(CHECKPOINT_DIR / "stageA_best.pt",
                      map_location="cpu", weights_only=False)
    base_model.load_state_dict(ckpt["model_state_dict"])
    base_model.to(device)
    # Encoders: frozen and in eval mode. They must reproduce the
    # embeddings that preprocessing/cache_embeddings.py cached
    # (which also ran in eval mode), with no BatchNorm drift and
    # no encoder dropout.
    for param in base_model.drug_encoder.parameters():
        param.requires_grad = False
    for param in base_model.cell_encoder.parameters():
        param.requires_grad = False
    base_model.drug_encoder.eval()
    base_model.cell_encoder.eval()
    lora_head = LoRAFusionRegressor(base_model.regressor, rank=rank,
                                    alpha=alpha).to(device)
    return base_model, lora_head


def train_one_run(cache_on, dataset, device, args):
    """One timed training run; returns duration/energy/loss dict."""
    base_model, lora_head = build_models(device, args.rank, args.alpha,
                                         args.seed)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed + args.client),
        collate_fn=None if cache_on else collate_off)
    optimizer = torch.optim.AdamW(
        [p for p in lora_head.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=1e-5)
    criterion = nn.MSELoss()

    def step(batch):
        if cache_on:
            features, targets = batch
            features, targets = features.to(device), targets.to(device)
        else:
            graphs, mirnas, targets = batch
            graphs, mirnas = graphs.to(device), mirnas.to(device)
            targets = targets.to(device)
            with torch.no_grad():
                h_drug = base_model.drug_encoder(
                    graphs.x, graphs.edge_index, graphs.batch)
                h_cell = base_model.cell_encoder(mirnas)
            features = torch.cat([h_drug, h_cell], dim=-1).detach()
        optimizer.zero_grad()
        loss = criterion(lora_head(features), targets)
        loss.backward()
        optimizer.step()
        return float(loss.item()), len(targets)

    # Untimed warmup on a throwaway pass, then rebuild fresh so the
    # timed run starts from the identical initial state in both modes.
    if args.warmup_batches > 0:
        lora_head.train()
        freeze_batchnorm(lora_head)
        for i, batch in enumerate(loader):
            if i >= args.warmup_batches:
                break
            step(batch)
        base_model, lora_head = build_models(device, args.rank,
                                             args.alpha, args.seed)
        optimizer = torch.optim.AdamW(
            [p for p in lora_head.parameters() if p.requires_grad],
            lr=args.lr, weight_decay=1e-5)
        loader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(args.seed + args.client),
            collate_fn=None if cache_on else collate_off)

    tracker = None
    if OfflineEmissionsTracker is not None:
        tracker = OfflineEmissionsTracker(country_iso_code="BGD",
                                          output_dir=str(PROJECT_ROOT),
                                          log_level="warning")
        tracker.start()

    lora_head.train()
    freeze_batchnorm(lora_head)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    loss_sum, seen = 0.0, 0
    for _ in range(args.epochs):
        for batch in loader:
            loss, n = step(batch)
            loss_sum += loss * n
            seen += n
    if device.type == "cuda":
        torch.cuda.synchronize()
    duration = time.perf_counter() - t0

    energy_mwh = co2_codecarbon_g = None
    if tracker is not None:
        tracker.stop()
        energy_kwh = float(tracker.final_emissions_data.energy_consumed)
        energy_mwh = energy_kwh * 1e6
        co2_codecarbon_g = float(tracker.final_emissions_data.emissions) * 1000.0
    co2_constant_g = (energy_mwh / 1e6 * CARBON_INTENSITY_G_PER_KWH
                      if energy_mwh is not None else None)
    return {"duration_sec": duration, "energy_mwh": energy_mwh,
            "co2_g_codecarbon": co2_codecarbon_g,
            "co2_g_constant_630": co2_constant_g,
            "mean_train_loss": loss_sum / seen if seen else None,
            "samples_seen": seen}


def main():
    parser = argparse.ArgumentParser(
        description="Green-FedDTI embedding-caching ablation (fixed).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--client", type=int, default=1, choices=[1, 2, 3, 4],
                        help="Client silo to profile (old scope: 1 = Lung).")
    parser.add_argument("--epochs", type=int, default=1,
                        help="Local epochs per mode (old scope: 1).")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=1,
                        help="Timed repeats per mode, averaged (default 1).")
    parser.add_argument("--warmup-batches", type=int, default=1,
                        help="Untimed warmup batches per mode (default 1).")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"],
                        default="cpu",
                        help="Default cpu: the paper's edge-CPU scope.")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    cfg = CLIENT_CONFIGS[args.client]
    print(f"Embedding Caching Ablation on device: {device}")
    print(f"Scope: Client {args.client} ({cfg['name']}, {cfg['train']}), "
          f"{args.epochs} epoch(s), seed {args.seed}, LoRA r={args.rank}, "
          f"batch {args.batch_size}, repeats {args.repeats}. "
          f"One client/one epoch is NOT a full federated round.")

    missing = [str(p) for p in REQUIRED_FILES + [SPLITS_DIR / cfg["train"]]
               if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n  " + "\n  ".join(missing))
    if OfflineEmissionsTracker is None:
        print("WARNING: codecarbon is not installed -- energy/CO2 will be None. "
              "Activate .venv first, or: pip install codecarbon")

    with open(PROCESSED_DIR / "target_norm_stats.json", "r") as f:
        norm_stats = json.load(f)
        y_mean, y_std = float(norm_stats["mean"]), float(norm_stats["std"])
    drug_embs = torch.load(PROCESSED_DIR / "cached_drug_embeddings.pt",
                           map_location="cpu", weights_only=False)
    cell_embs = torch.load(PROCESSED_DIR / "cached_cell_embeddings.pt",
                           map_location="cpu", weights_only=False)
    drug_graphs = torch.load(PROCESSED_DIR / "drug_graphs.pt",
                             map_location="cpu", weights_only=False)
    mirna_features = torch.load(PROCESSED_DIR / "mirna_features.pt",
                                map_location="cpu", weights_only=False)

    datasets = {}
    for cache_on in (True, False):
        datasets[cache_on] = AblationDataset(
            SPLITS_DIR / cfg["train"], drug_embs, cell_embs, drug_graphs,
            mirna_features, y_mean, y_std, cache_on)
    assert len(datasets[True]) == len(datasets[False])
    print(f"Records (identical both modes): {len(datasets[True])}")

    results = {}
    for cache_on, label in ((True, "cache_on"), (False, "cache_off")):
        runs = [train_one_run(cache_on, datasets[cache_on], device, args)
                for _ in range(args.repeats)]
        def mean(key):
            vals = [r[key] for r in runs if r[key] is not None]
            return float(np.mean(vals)) if vals else None
        results[label] = {
            "duration_sec": round(mean("duration_sec"), 4),
            "energy_mwh": (None if mean("energy_mwh") is None
                           else round(mean("energy_mwh"), 4)),
            "co2_g_codecarbon": (None if mean("co2_g_codecarbon") is None
                                 else round(mean("co2_g_codecarbon"), 6)),
            "co2_g_constant_630": (None if mean("co2_g_constant_630") is None
                                   else round(mean("co2_g_constant_630"), 6)),
            "mean_train_loss": round(mean("mean_train_loss"), 6),
            "runs": runs,
        }
        r = results[label]
        print(f"{label.upper():9s} -> Duration: {r['duration_sec']:.2f}s | "
              f"Energy: {r['energy_mwh']} mWh | "
              f"Mean train loss: {r['mean_train_loss']:.4f}")

    on, off = results["cache_on"], results["cache_off"]
    speedup = off["duration_sec"] / on["duration_sec"] if on["duration_sec"] > 0 else None
    energy_reduction = (
        (off["energy_mwh"] - on["energy_mwh"]) / off["energy_mwh"] * 100.0
        if on["energy_mwh"] is not None and off["energy_mwh"] else None)

    result = {
        "config": {"client_id": args.client, "client_name": cfg["name"],
                   "train_file": cfg["train"],
                   "n_samples": len(datasets[True]),
                   "epochs": args.epochs, "seed": args.seed,
                   "rank": args.rank, "alpha": args.alpha, "lr": args.lr,
                   "batch_size": args.batch_size, "repeats": args.repeats,
                   "warmup_batches": args.warmup_batches,
                   "device": str(device),
                   "scope_note": "One client, stated epochs; not a full "
                                 "federated round (4 clients x 3 epochs)."},
        "carbon_intensity_g_per_kwh": CARBON_INTENSITY_G_PER_KWH,
        "cache_on": on,
        "cache_off": off,
        "speedup_ratio": None if speedup is None else round(speedup, 2),
        "energy_reduction_pct": (None if energy_reduction is None
                                 else round(energy_reduction, 2)),
    }
    out_file = RESULTS_DIR / "caching_ablation_benchmark.json"
    with open(out_file, "w") as f:
        json.dump(result, f, indent=4)

    print("\n================ CACHING ABLATION SUMMARY ================")
    print(f"Scope: Client {args.client} ({cfg['name']}), {len(datasets[True])} "
          f"samples, {args.epochs} epoch(s), seed {args.seed}, device {device}")
    print(f"Cache ON:  {on['duration_sec']:.2f}s | {on['energy_mwh']} mWh")
    print(f"Cache OFF: {off['duration_sec']:.2f}s | {off['energy_mwh']} mWh")
    print(f"Speedup Ratio:        {speedup:.2f}x" if speedup else "Speedup: n/a")
    print(f"Compute Energy Saved: {energy_reduction:.2f}%"
          if energy_reduction is not None else
          "Compute Energy Saved: n/a (codecarbon missing)")
    print(f"Saved to:             {out_file}")
    print("==========================================================\n")


if __name__ == "__main__":
    main()
