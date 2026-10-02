import pytest
import torch
import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from torch.utils.data import DataLoader
from src.dataset import DrugResponseDataset, collate_fn

PROCESSED_DIR = pathlib.Path("data/processed")
SPLITS_DIR = PROCESSED_DIR / "splits"

@pytest.fixture(scope="module")
def sample_dataset():
    split_path = SPLITS_DIR / "stageA_val.csv"
    assert split_path.exists(), f"Split file not found: {split_path}"
    return DrugResponseDataset(split_path, normalize_target=True)

def test_dataset_item_structure(sample_dataset):
    item = sample_dataset[0]
    
    assert "graph" in item
    assert "mirna" in item
    assert "target" in item
    assert "raw_target" in item
    
    # Graph checks
    assert item["graph"].x.dim() == 2
    assert item["graph"].x.shape[1] == 9
    assert item["graph"].edge_index.dim() == 2
    assert item["graph"].edge_index.shape[0] == 2
    
    # miRNA vector checks: 734 features
    assert item["mirna"].shape == torch.Size([734])
    assert item["mirna"].dtype == torch.float32

    # Target scalar checks
    assert item["target"].numel() == 1
    assert item["raw_target"].numel() == 1

def test_dataloader_batching(sample_dataset):
    batch_size = 16
    loader = DataLoader(sample_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    
    batch = next(iter(loader))
    
    # Drug graph batching check
    assert batch["drug_graph"].num_graphs == batch_size
    assert batch["drug_graph"].batch.dim() == 1
    assert batch["drug_graph"].x.shape[1] == 9
    
    # Cell miRNA tensor checks
    assert batch["cell_mirna"].shape == torch.Size([batch_size, 734])
    
    # Target tensor checks
    assert batch["target"].shape == torch.Size([batch_size, 1])
    assert batch["raw_target"].shape == torch.Size([batch_size, 1])