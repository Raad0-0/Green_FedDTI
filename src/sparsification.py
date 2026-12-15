import copy
from typing import Dict, Tuple
import torch


def compute_model_size_mb(model_or_state) -> float:
    """Computes total parameter payload size in Megabytes (FP32)."""
    if isinstance(model_or_state, dict):
        total_params = sum(
            p.numel()
            for p in model_or_state.values()
            if isinstance(p, torch.Tensor)
        )
    else:
        total_params = sum(p.numel() for p in model_or_state.parameters())
    return (total_params * 4.0) / (1024.0 * 1024.0)


def topk_sparsify_delta(delta_state: dict, keep_ratio: float = 0.3) -> dict:
    """Compresses weight update delta by keeping only top-k absolute values."""
    if keep_ratio >= 1.0:
        return delta_state

    sparse_delta = {}
    for key, tensor in delta_state.items():
        if not tensor.is_floating_point():
            sparse_delta[key] = tensor.clone()
            continue

        orig_shape = tensor.shape
        flat = tensor.view(-1)
        k = max(1, int(flat.numel() * keep_ratio))

        topk_vals, _ = torch.topk(torch.abs(flat), k=k, sorted=False)
        threshold = topk_vals[-1]

        mask = torch.abs(tensor) >= threshold
        sparse_delta[key] = tensor * mask.float()

    return sparse_delta


def topk_sparsify_with_memory(
    delta_state: Dict[str, torch.Tensor],
    residual_memory: Dict[str, torch.Tensor],
    keep_ratio: float = 0.3,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Applies Top-k sparsification with local error compensation buffer.

    Accumulates unsent residual components from previous rounds.
    """
    if keep_ratio >= 1.0:
        return delta_state, residual_memory

    sparse_delta = {}
    new_residual = {}

    for key, tensor in delta_state.items():
        if not tensor.is_floating_point():
            sparse_delta[key] = tensor.clone()
            new_residual[key] = torch.zeros_like(tensor)
            continue

        # Accumulate previous residual
        prev_res = residual_memory.get(key, torch.zeros_like(tensor))
        accumulated = tensor + prev_res

        orig_shape = accumulated.shape
        flat = accumulated.view(-1)
        k = max(1, int(flat.numel() * keep_ratio))

        topk_vals, _ = torch.topk(torch.abs(flat), k=k, sorted=False)
        threshold = topk_vals[-1]

        mask = torch.abs(accumulated) >= threshold
        sparsified_tensor = accumulated * mask.float()

        sparse_delta[key] = sparsified_tensor
        new_residual[key] = accumulated - sparsified_tensor

    return sparse_delta, new_residual


def compute_delta(initial_state: dict, final_state: dict) -> dict:
    """Calculates Delta W = W_final - W_initial."""
    delta = {}
    for key in initial_state.keys():
        delta[key] = (
            final_state[key].detach().cpu() - initial_state[key].detach().cpu()
        )
    return delta