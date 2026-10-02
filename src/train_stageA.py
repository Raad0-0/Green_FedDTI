import json
from pathlib import Path
import numpy as np
import scipy.stats as stats
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import DrugResponseDataset, collate_fn
from src.model import GreenFedDTIModel

PROCESSED_DIR = Path("data/processed")
SPLITS_DIR = PROCESSED_DIR / "splits"
CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate(model, loader, device, y_std):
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

  preds_all = np.vstack(preds_all).squeeze()
  targets_all = np.vstack(targets_all).squeeze()

  mse = float(np.mean((preds_all - targets_all) ** 2))
  rmse_norm = float(np.sqrt(mse))
  pcc, _ = stats.pearsonr(preds_all, targets_all)
  scc, _ = stats.spearmanr(preds_all, targets_all)
  rmse_raw = rmse_norm * y_std

  return {
      "mse": mse,
      "rmse_norm": rmse_norm,
      "rmse_raw": rmse_raw,
      "pcc": float(pcc),
      "scc": float(scc),
  }


def train_stageA(
    max_epochs=5,
    batch_size=256,
    lr=1e-3,
    weight_decay=1e-5,
    patience=2,
    device=None,
):
  if device is None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  print(f"Device: {device}")

  with open(PROCESSED_DIR / "target_norm_stats.json", "r") as f:
    norm_stats = json.load(f)
  y_std = norm_stats["std"]

  train_dataset = DrugResponseDataset(
      SPLITS_DIR / "stageA_train.csv", normalize_target=True
  )
  val_dataset = DrugResponseDataset(
      SPLITS_DIR / "stageA_val.csv", normalize_target=True
  )

  train_loader = DataLoader(
      train_dataset,
      batch_size=batch_size,
      shuffle=True,
      collate_fn=collate_fn,
      num_workers=0,
  )
  val_loader = DataLoader(
      val_dataset,
      batch_size=batch_size,
      shuffle=False,
      collate_fn=collate_fn,
      num_workers=0,
  )

  print(
      f"Batches per epoch -> Train: {len(train_loader)}, Val:"
      f" {len(val_loader)}"
  )

  model = GreenFedDTIModel(
      node_features=9,
      mirna_dim=734,
      hidden_dim=128,
      gin_layers=3,
      dropout=0.2,
  ).to(device)

  criterion = nn.MSELoss()
  optimizer = torch.optim.AdamW(
      model.parameters(), lr=lr, weight_decay=weight_decay
  )
  scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
      optimizer, mode="min", factor=0.5, patience=1
  )

  best_val_loss = float("inf")
  best_checkpoint_path = CHECKPOINT_DIR / "stageA_best.pt"
  no_improve_epochs = 0

  print("\n--- Starting Stage A Backbone Pretraining ---")
  for epoch in range(1, max_epochs + 1):
    model.train()
    running_loss = 0.0

    for step, batch in enumerate(train_loader, start=1):
      graphs = batch["drug_graph"].to(device)
      mirna = batch["cell_mirna"].to(device)
      targets = batch["target"].to(device)

      optimizer.zero_grad()
      preds = model(graphs, mirna)
      loss = criterion(preds, targets)
      loss.backward()
      optimizer.step()

      running_loss += loss.item() * targets.size(0)

      if step % 100 == 0 or step == len(train_loader):
        current_step_loss = running_loss / (step * batch_size)
        print(
            f"  Epoch {epoch:02d} | Step {step:03d}/{len(train_loader)} | Batch"
            f" Train Loss: {current_step_loss:.4f}"
        )

    train_loss = running_loss / len(train_dataset)
    val_metrics = evaluate(model, val_loader, device, y_std)
    scheduler.step(val_metrics["mse"])

    print(
        f">> Epoch {epoch:02d} Summary | "
        f"Train MSE: {train_loss:.4f} | "
        f"Val MSE: {val_metrics['mse']:.4f} | "
        f"Val Raw RMSE: {val_metrics['rmse_raw']:.4f} | "
        f"Val PCC: {val_metrics['pcc']:.4f} | "
        f"Val SCC: {val_metrics['scc']:.4f}"
    )

    if val_metrics["mse"] < best_val_loss:
      best_val_loss = val_metrics["mse"]
      no_improve_epochs = 0
      torch.save(
          {
              "epoch": epoch,
              "model_state_dict": model.state_dict(),
              "optimizer_state_dict": optimizer.state_dict(),
              "val_metrics": val_metrics,
          },
          best_checkpoint_path,
      )
      print(f"   [Checkpoint saved: {best_checkpoint_path.name}]")
    else:
      no_improve_epochs += 1
      if no_improve_epochs >= patience:
        print(
            f"\nEarly stopping triggered after {epoch} epochs (no improvement"
            f" for {patience} epochs)."
        )
        break

  print(f"\nPretraining Complete. Best model saved to: {best_checkpoint_path}")


if __name__ == "__main__":
  train_stageA()