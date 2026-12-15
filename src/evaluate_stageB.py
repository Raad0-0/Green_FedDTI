import json
from pathlib import Path
import numpy as np
import scipy.stats as stats
import torch
from torch.utils.data import DataLoader

from src.dataset import DrugResponseDataset, collate_fn
from src.model import GreenFedDTIModel

PROCESSED_DIR = Path("data/processed")
SPLITS_DIR = PROCESSED_DIR / "splits"
CHECKPOINT_DIR = Path("checkpoints")


def evaluate_out_of_silo():
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  print(f"Evaluation Device: {device}")

  # 1. Load target scaling parameters
  norm_path = PROCESSED_DIR / "target_norm_stats.json"
  if not norm_path.exists():
    print(f"[ERROR] Missing {norm_path}")
    return
  with open(norm_path, "r") as f:
    norm_stats = json.load(f)
  y_std = norm_stats["std"]

  # 2. Load held-out test data
  other_test_path = SPLITS_DIR / "stageB_other_lineages_test.csv"
  if not other_test_path.exists():
    print(f"[ERROR] Missing {other_test_path}")
    return

  dataset = DrugResponseDataset(other_test_path, normalize_target=True)
  loader = DataLoader(
      dataset, batch_size=256, shuffle=False, collate_fn=collate_fn
  )
  print(f"Loaded out-of-silo test set: {len(dataset)} samples.")

  # 3. Load global federated model
  ckpt_path = CHECKPOINT_DIR / "stageB_fedavg_global.pt"
  if not ckpt_path.exists():
    print(f"[ERROR] Missing checkpoint {ckpt_path}")
    return

  model = GreenFedDTIModel(
      node_features=9,
      mirna_dim=734,
      hidden_dim=128,
      gin_layers=3,
      dropout=0.2,
  ).to(device)

  ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
  model.load_state_dict(ckpt["model_state_dict"])
  model.eval()

  # 4. Predict
  preds_all, targets_all = [], []
  with torch.no_grad():
    for batch in loader:
      graphs = batch["drug_graph"].to(device)
      mirna = batch["cell_mirna"].to(device)
      targets = batch["target"].to(device)

      preds = model(graphs, mirna)
      preds_all.append(preds.cpu().numpy())
      targets_all.append(targets.cpu().numpy())

  preds_all = np.vstack(preds_all).squeeze()
  targets_all = np.vstack(targets_all).squeeze()

  mse_norm = float(np.mean((preds_all - targets_all) ** 2))
  rmse_norm = float(np.sqrt(mse_norm))
  rmse_raw = rmse_norm * y_std
  pcc, _ = stats.pearsonr(preds_all, targets_all)
  scc, _ = stats.spearmanr(preds_all, targets_all)

  print("\n--- Out-of-Silo Evaluation Results (FedAvg Global Model) ---")
  print(f"Total Samples Tested: {len(preds_all)}")
  print(f"Normalized MSE:       {mse_norm:.4f}")
  print(f"Raw RMSE (ln IC50):   {rmse_raw:.4f}")
  print(f"Pearson (PCC):        {pcc:.4f}")
  print(f"Spearman (SCC):       {scc:.4f}")


if __name__ == "__main__":
  evaluate_out_of_silo()