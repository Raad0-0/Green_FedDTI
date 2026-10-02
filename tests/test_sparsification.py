from pathlib import Path
import sys
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sparsification import topk_sparsify_with_memory

from src.model import GreenFedDTIModel
from src.sparsification import (
    compute_delta,
    compute_model_size_mb,
    topk_sparsify_delta,
)


def test_topk_sparsify_with_memory():
    # Tensor with 4 elements; keep_ratio=0.5 means 2 elements transmitted per round
    delta_round1 = {"w": torch.tensor([1.0, 0.2, 0.1, 0.05])}
    res_mem = {}

    sparse1, res1 = topk_sparsify_with_memory(
        delta_round1, res_mem, keep_ratio=0.5
    )

    # Round 1 transmits top 2: 1.0 and 0.2. Remaining 0.1 and 0.05 go to residual buffer
    assert sparse1["w"].tolist() == pytest.approx([1.0, 0.2, 0.0, 0.0])
    assert res1["w"].tolist() == pytest.approx([0.0, 0.0, 0.1, 0.05])

    # Round 2: New update arrives; accumulated = delta_round2 + res1
    delta_round2 = {"w": torch.tensor([0.0, 0.0, 0.4, 0.0])}
    # Accumulated: [0.0, 0.0, 0.5, 0.05] -> Top 2 are 0.5 (index 2) and 0.05 (index 3)
    sparse2, res2 = topk_sparsify_with_memory(delta_round2, res1, keep_ratio=0.5)

    assert sparse2["w"].tolist() == pytest.approx([0.0, 0.0, 0.5, 0.05])
    assert res2["w"].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0])

def test_model_size_calculation():
  model = GreenFedDTIModel(
      node_features=9, mirna_dim=734, hidden_dim=128, gin_layers=3
  )
  size_mb = compute_model_size_mb(model)
  assert (
      1.0 < size_mb < 20.0
  ), f"Model size unexpected: {size_mb} MB"  # Standard GIN+MLP is ~2-5 MB


def test_topk_sparsification():
  delta = {"layer1": torch.tensor([0.01, 0.50, -0.90, 0.05, 0.20, -0.02])}
  # Keep top 50% (3 elements out of 6: -0.90, 0.50, 0.20)
  sparse = topk_sparsify_delta(delta, keep_ratio=0.5)

  result = sparse["layer1"].tolist()
  assert result[0] == pytest.approx(0.0)
  assert result[1] == pytest.approx(0.50)
  assert result[2] == pytest.approx(-0.90)
  assert result[3] == pytest.approx(0.0)
  assert result[4] == pytest.approx(0.20)
  assert result[5] == pytest.approx(0.0)