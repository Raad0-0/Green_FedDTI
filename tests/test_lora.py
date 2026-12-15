from pathlib import Path
import sys
import pytest
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lora import LoRALinear, LoRAFusionRegressor, aggregate_lora_independent
from src.model import GreenFedDTIModel


def test_lora_injection_and_parameter_ratio():
    model = GreenFedDTIModel(node_features=9, mirna_dim=734, hidden_dim=128, gin_layers=3)
    total_model_params = sum(p.numel() for p in model.parameters())

    lora_head = LoRAFusionRegressor(model.regressor, rank=8, alpha=16.0)
    trainable_params = sum(p.numel() for p in lora_head.parameters() if p.requires_grad)

    param_ratio = (trainable_params / total_model_params) * 100.0
    print(f"\nTotal Model Params: {total_model_params}")
    print(f"LoRA Trainable Params: {trainable_params} ({param_ratio:.2f}%)")

    # In our 28-day schedule, trainable params must be < 2%
    assert param_ratio < 2.0


def test_lora_identity_at_initialization():
    base_linear = nn.Linear(256, 128)
    lora_linear = LoRALinear(base_linear, rank=8, alpha=16.0)

    x = torch.randn(4, 256)
    # Since lora_B is initialized to zeros, initial LoRA output must match base output exactly
    base_out = base_linear(x)
    lora_out = lora_linear(x)

    diff = torch.max(torch.abs(base_out - lora_out)).item()
    assert diff == pytest.approx(0.0, abs=1e-6)


def test_independent_lora_aggregation():
    base_reg = nn.Sequential(nn.Linear(10, 5))
    h1 = LoRAFusionRegressor(base_reg, rank=2)
    h2 = LoRAFusionRegressor(base_reg, rank=2)

    # Set dummy weights
    for p in h1.parameters():
        if p.requires_grad:
            p.data.fill_(1.0)
    for p in h2.parameters():
        if p.requires_grad:
            p.data.fill_(3.0)

    state1 = h1.get_lora_state_dict()
    state2 = h2.get_lora_state_dict()

    agg_state = aggregate_lora_independent([state1, state2], client_weights=[0.5, 0.5])
    for tensor in agg_state.values():
        assert tensor.mean().item() == pytest.approx(2.0, abs=1e-6)