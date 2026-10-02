import json
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

PROCESSED_DIR = Path("data/processed")


class DrugResponseDataset(Dataset):

  def __init__(self, split_csv_path, normalize_target=True):
    self.split_csv_path = Path(split_csv_path)
    if not self.split_csv_path.exists():
      raise FileNotFoundError(f"Split file not found: {self.split_csv_path}")

    self.df = pd.read_csv(self.split_csv_path)

    # 1. Load cached drug graphs
    drug_graphs_path = PROCESSED_DIR / "drug_graphs.pt"
    if not drug_graphs_path.exists():
      raise FileNotFoundError(f"Drug graphs not found: {drug_graphs_path}")
    self.drug_graphs = torch.load(drug_graphs_path, weights_only=False)

    # 2. Load cached miRNA features
    mirna_path = PROCESSED_DIR / "mirna_features.pt"
    if not mirna_path.exists():
      raise FileNotFoundError(f"miRNA features not found: {mirna_path}")
    self.mirna_features = torch.load(mirna_path, weights_only=False)

    # 3. Load normalization constants
    norm_stats_path = PROCESSED_DIR / "target_norm_stats.json"
    if not norm_stats_path.exists():
      raise FileNotFoundError(f"Norm stats not found: {norm_stats_path}")
    with open(norm_stats_path, "r") as f:
      stats = json.load(f)

    self.y_mean = stats["mean"]
    self.y_std = stats["std"]
    self.normalize_target = normalize_target

    # 4. Filter to valid triplet intersections
    valid_mask = self.df["DRUG_ID"].isin(self.drug_graphs) & self.df[
        "ModelID"
    ].isin(self.mirna_features)
    dropped = len(self.df) - valid_mask.sum()
    if dropped > 0:
      print(
          f"[{self.split_csv_path.name}] Dropped {dropped} unmapped records."
      )
    self.records = self.df[valid_mask].reset_index(drop=True)

  def __len__(self):
    return len(self.records)

  def __getitem__(self, idx):
    row = self.records.iloc[idx]
    drug_id = int(row["DRUG_ID"])
    model_id = str(row["ModelID"]).strip()
    raw_target = float(row["LN_IC50"])

    # Drug graph (clone to avoid in-place mutation across epochs)
    graph = self.drug_graphs[drug_id].clone()

    # miRNA expression vector [734]
    mirna = self.mirna_features[model_id].clone()

    # Normalized target
    if self.normalize_target:
      target = (raw_target - self.y_mean) / self.y_std
    else:
      target = raw_target

    return {
        "graph": graph,
        "mirna": mirna,
        "target": torch.tensor(target, dtype=torch.float),
        "raw_target": torch.tensor(raw_target, dtype=torch.float),
        "drug_id": drug_id,
        "model_id": model_id,
    }


def collate_fn(batch):
  """Custom collator handling PyG Data batching alongside standard tensors."""
  graphs = [item["graph"] for item in batch]
  mirnas = torch.stack([item["mirna"] for item in batch], dim=0)
  targets = torch.stack([item["target"] for item in batch], dim=0).unsqueeze(1)
  raw_targets = torch.stack(
      [item["raw_target"] for item in batch], dim=0
  ).unsqueeze(1)
  drug_ids = [item["drug_id"] for item in batch]
  model_ids = [item["model_id"] for item in batch]

  batched_graphs = Batch.from_data_list(graphs)

  return {
      "drug_graph": batched_graphs,
      "cell_mirna": mirnas,
      "target": targets,
      "raw_target": raw_targets,
      "drug_ids": drug_ids,
      "model_ids": model_ids,
  }