"""LoRA fusion head for Green-FedDTI (fixed drop-in for ``src/lora.py``).

Fixes vs. the repo version at commit 7ab04b9
--------------------------------------------
1. ``LoRAFusionRegressor`` deep-copies non-Linear modules
   (``copy.deepcopy``) instead of reusing them by reference. The old
   code shared one BatchNorm1d / Dropout module object between the
   base regressor and every LoRA wrapper built from it, so state
   mutated in one place leaked into the other.
2. New ``freeze_batchnorm()`` helper and ``LoRAFusionRegressor.set_bn_eval()``.
   The regressor contains BatchNorm1d(128). BatchNorm running stats are
   buffers, not parameters, so they are NEVER transmitted (only LoRA A/B
   are). If a client trains with BatchNorm in train mode, its running
   stats drift locally and are then silently discarded at aggregation,
   while the global model keeps evaluating with the stale Stage A stats.
   The fix: after every ``model.train()`` call, re-apply ``bn.eval()``
   to every BatchNorm module. BatchNorm then uses the frozen Stage A
   running stats and never updates them, while Dropout (not a BatchNorm
   module) stays in train mode and remains active. ``track_running_stats``
   is deliberately NOT set to False: that would change the module's
   buffers and break ``load_state_dict`` against the Stage A checkpoint.
   Callers must call ``freeze_batchnorm(model)`` after ``model.train()``
   -- see ``client_train_lora`` in ``experiments/run_federated_lora.py``.

Unchanged (deliberately):
- LoRA math: A Kaiming-uniform, B zero, scaling alpha/rank.
- ``aggregate_lora_independent``: independent, sample-weighted
  averaging of A and B. It was correct; do not "fix" it into a
  product average (mean(BA) != mean(B) @ mean(A)).
- Model architecture and Stage A checkpoint format.
"""

import copy
import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


def freeze_batchnorm(model: nn.Module) -> None:
    """Put every BatchNorm module of ``model`` in eval mode.

    Freezes the running statistics (mean/var) at their Stage A values:
    in eval mode a BatchNorm layer uses its stored running stats and
    does not update them, and its weight/bias are already frozen
    (``requires_grad=False``) in ``LoRAFusionRegressor``. Dropout and
    ReLU are untouched, so Dropout stays active during local training
    when the caller has just called ``model.train()``.

    Call this immediately after every ``model.train()`` call and
    before the local training loop. It is a no-op for models without
    BatchNorm layers.
    """
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            module.eval()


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
            # A initialized with Kaiming uniform, B initialized to 0,
            # so the adapted layer is the identity at initialisation.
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
            # x: [batch, in_features] -> x @ A^T: [batch, rank]
            # -> (x @ A^T) @ B^T: [batch, out_features]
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
                # Retain BatchNorm1d, ReLU, Dropout as frozen modules.
                # FIX: deepcopy, so this wrapper owns its copy and does
                # not share (and mutate) the base regressor's modules.
                mod_copy = copy.deepcopy(module)

                for param in mod_copy.parameters():
                    param.requires_grad = False

                mod_copy.eval()
                self.layers.append(mod_copy)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def set_bn_eval(self) -> None:
        """Freeze BatchNorm running stats (see ``freeze_batchnorm``).

        Call after ``self.train()`` / ``model.train()`` and before
        training, so BatchNorm uses the frozen Stage A statistics
        while Dropout stays active.
        """
        freeze_batchnorm(self)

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
    """Applies independent weighted averaging to A and B matrices.

    Unchanged from the repo version: A and B are averaged separately,
    weighted by client sample counts. The server makes no attempt to
    recover the averaged product (mean(BA) != mean(B) @ mean(A));
    that is the method as described in the paper (Green__2.pdf §3.4).
    """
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
