import pathlib
import sys
import pytest
import torch

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

from torch.utils.data import DataLoader
from src.dataset import DrugResponseDataset, collate_fn
from src.model import GreenFedDTIModel

PROCESSED_DIR = pathlib.Path("data/processed")
SPLITS_DIR = PROCESSED_DIR / "splits"


def test_model_forward_pass_with_dataloader():
  split_path = SPLITS_DIR / "stageA_val.csv"
  dataset = DrugResponseDataset(split_path, normalize_target=True)
  loader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)

  batch = next(iter(loader))

  model = GreenFedDTIModel(
      node_features=9, mirna_dim=734, hidden_dim=64, gin_layers=2, dropout=0.1
  )
  model.eval()

  with torch.no_grad():
    preds = model(batch["drug_graph"], batch["cell_mirna"])

  assert preds.shape == torch.Size([8, 1])
  assert not torch.isnan(preds).any()


def test_model_backward_gradient_flow():
  split_path = SPLITS_DIR / "stageA_val.csv"
  dataset = DrugResponseDataset(split_path, normalize_target=True)
  loader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)

  batch = next(iter(loader))

  model = GreenFedDTIModel(
      node_features=9, mirna_dim=734, hidden_dim=64, gin_layers=2, dropout=0.1
  )
  model.train()

  preds = model(batch["drug_graph"], batch["cell_mirna"])
  loss = torch.nn.functional.mse_loss(preds, batch["target"])

  loss.backward()

  for name, param in model.named_parameters():
    if param.requires_grad:
      assert param.grad is not None, f"Gradient missing for: {name}"
      assert not torch.isnan(param.grad).any(), f"NaN gradient in: {name}"