import math
from typing import Dict, List
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Linear layer augmented with Low-Rank Adaptation (LoRA)."""

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
    ):
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank if rank > 0 else 1.0

        # Freeze base weights
        self.weight = nn.Parameter(
            base_linear.weight.data.clone(), requires_grad=False
        )
        if base_linear.bias is not None:
            self.bias = nn.Parameter(
                base_linear.bias.data.clone(), requires_grad=False
            )
        else:
            self.register_parameter("bias", None)

        if rank > 0:
            # A initialized with Kaiming uniform (or Gaussian), B initialized to 0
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
            # x: [batch, in_features] -> x @ A^T: [batch, rank] -> (x @ A^T) @ B^T: [batch, out_features]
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
                # Replace standard nn.Linear with LoRALinear
                self.layers.append(LoRALinear(module, rank=rank, alpha=alpha))
            else:
                # Retain BatchNorm1d, ReLU, Dropout as frozen modules
                mod_copy = module
                for param in mod_copy.parameters():
                    param.requires_grad = False
                mod_copy.eval()
                self.layers.append(mod_copy)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def get_lora_state_dict(self) -> Dict[str, torch.Tensor]:
        """Extracts only trainable LoRA (A and B) tensors for transmission."""
        return {
            name: param.data.clone()
            for name, param in self.named_parameters()
            if param.requires_grad and ("lora_A" in name or "lora_B" in name)
        }

    def load_lora_state_dict(self, lora_dict: Dict[str, torch.Tensor]):
        """Loads aggregated LoRA parameters into the model."""
        state = self.state_dict()
        for k, v in lora_dict.items():
            if k in state:
                state[k].copy_(v)


def aggregate_lora_independent(
    client_lora_states: List[Dict[str, torch.Tensor]],
    client_weights: List[float],
) -> Dict[str, torch.Tensor]:
    """Applies independent weighted averaging to A and B matrices."""
    aggregated = {}
    total_weight = sum(client_weights)
    norm_weights = [w / total_weight for w in client_weights]

    keys = client_lora_states[0].keys()
    for key in keys:
        aggregated[key] = sum(
            client_lora_states[i][key] * norm_weights[i]
            for i in range(len(client_lora_states))
        )
    return aggregated