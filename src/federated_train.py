import copy
from pathlib import Path
import numpy as np
import scipy.stats as stats
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import json
from src.dataset import DrugResponseDataset, collate_fn
from src.model import GreenFedDTIModel

PROCESSED_DIR = Path("data/processed")
SPLITS_DIR = PROCESSED_DIR / "splits"
CHECKPOINT_DIR = Path("checkpoints")

CLIENT_CONFIGS = [
    {
        "id": 1,
        "name": "Lung",
        "train": "client_1_lung_train.csv",
        "test": "client_1_lung_test.csv",
    },
    {
        "id": 2,
        "name": "Lymphoid",
        "train": "client_2_lymphoid_train.csv",
        "test": "client_2_lymphoid_test.csv",
    },
    {
        "id": 3,
        "name": "Breast",
        "train": "client_3_breast_train.csv",
        "test": "client_3_breast_test.csv",
    },
    {
        "id": 4,
        "name": "Esophagus/Stomach",
        "train": "client_4_esophagus_stomach_train.csv",
        "test": "client_4_esophagus_stomach_test.csv",
    },
]


def evaluate_client(model, loader, device, y_std):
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

  if preds_all.ndim == 0:
    preds_all = np.array([preds_all])
    targets_all = np.array([targets_all])

  mse = float(np.mean((preds_all - targets_all) ** 2))
  rmse_norm = float(np.sqrt(mse))
  pcc, _ = (
      stats.pearsonr(preds_all, targets_all) if len(preds_all) > 1 else (0.0, 0)
  )
  scc, _ = (
      stats.spearmanr(preds_all, targets_all) if len(preds_all) > 1 else (0.0, 0)
  )
  rmse_raw = rmse_norm * y_std

  return {"rmse_raw": rmse_raw, "pcc": float(pcc), "scc": float(scc)}


def client_update(
    client_model, train_loader, epochs, lr, weight_decay, device
):
  client_model.train()
  optimizer = torch.optim.AdamW(
      client_model.parameters(), lr=lr, weight_decay=weight_decay
  )
  criterion = nn.MSELoss()

  for _ in range(epochs):
    for batch in train_loader:
      graphs = batch["drug_graph"].to(device)
      mirna = batch["cell_mirna"].to(device)
      targets = batch["target"].to(device)

      optimizer.zero_grad()
      preds = client_model(graphs, mirna)
      loss = criterion(preds, targets)
      loss.backward()
      optimizer.step()

  return client_model.state_dict()


def run_fedavg(
    num_rounds=3, local_epochs=1, batch_size=64, lr=5e-4, weight_decay=1e-5
):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  print(f"Federated Execution Device: {device}")

  # Load target normalization statistics
  with open(PROCESSED_DIR / "target_norm_stats.json", "r") as f:
    norm_stats = json.load(f)
  y_std = norm_stats["std"]

  # Setup clients (loaders)
  clients = []
  for cfg in CLIENT_CONFIGS:
    train_ds = DrugResponseDataset(SPLITS_DIR / cfg["train"])
    test_ds = DrugResponseDataset(SPLITS_DIR / cfg["test"])
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )
    clients.append({
        "id": cfg["id"],
        "name": cfg["name"],
        "train_loader": train_loader,
        "test_loader": test_loader,
        "num_samples": len(train_ds),
    })

  total_samples = sum(c["num_samples"] for c in clients)

  # Initialize global model from Stage A checkpoint
  global_model = GreenFedDTIModel(
      node_features=9,
      mirna_dim=734,
      hidden_dim=128,
      gin_layers=3,
      dropout=0.2,
  ).to(device)
  ckpt_path = CHECKPOINT_DIR / "stageA_best.pt"
  if ckpt_path.exists():
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    global_model.load_state_dict(ckpt["model_state_dict"])
    print(
        f"Successfully loaded Stage A pretrained backbone from {ckpt_path.name}"
    )
  else:
    print(
        "[WARNING] Stage A checkpoint not found. Training from random"
        " initialization."
    )

  print(f"\n--- Starting Federated Learning (FedAvg) over {num_rounds} Rounds ---")

  for round_idx in range(1, num_rounds + 1):
    print(f"\n[Round {round_idx}/{num_rounds}]")
    local_weights = []
    client_weights_ratio = []

    global_state = global_model.state_dict()

    for client in clients:
      # Copy global weights to client model
      client_model = copy.deepcopy(global_model).to(device)
      client_model.load_state_dict(global_state)

      # Train locally
      updated_weights = client_update(
          client_model,
          client["train_loader"],
          local_epochs,
          lr,
          weight_decay,
          device,
      )
      local_weights.append(updated_weights)
      client_weights_ratio.append(client["num_samples"] / total_samples)

      # Evaluate local test set
      metrics = evaluate_client(
          client_model, client["test_loader"], device, y_std
      )
      print(
          f"  Client {client['id']} ({client['name']}) | Test Raw RMSE:"
          f" {metrics['rmse_raw']:.4f} | PCC: {metrics['pcc']:.4f}"
      )

    # Server Aggregation (FedAvg)
    new_global_state = copy.deepcopy(local_weights[0])
    for key in new_global_state.keys():
      new_global_state[key] = sum(
          local_weights[i][key].float() * client_weights_ratio[i]
          for i in range(len(clients))
      )
    global_model.load_state_dict(new_global_state)

  # Save final federated global model checkpoint
  final_ckpt_path = CHECKPOINT_DIR / "stageB_fedavg_global.pt"
  torch.save(
      {
          "model_state_dict": global_model.state_dict(),
          "num_rounds": num_rounds,
      },
      final_ckpt_path,
  )
  print(f"\nSaved final federated global model to: {final_ckpt_path}")
  print("\nFederated Fine-Tuning Complete.")


if __name__ == "__main__":
  run_fedavg()