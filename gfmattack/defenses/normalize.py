"""Per-representation standardization (C3).

We found (E2) that ZeroG standardizes its node embeddings before the cosine readout, which
cancels a universal additive shift and defends cross-domain transfer for free, while OFA does
not and is exposed. C3 makes this a general recipe: standardize the alignment representation
across the batch/domain before the readout, removing the constant shift a universal
perturbation rides on.
"""
from __future__ import annotations

import torch


def standardize(repr: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Zero-mean, unit-std per feature across nodes (removes a constant additive shift)."""
    mu = repr.mean(0, keepdim=True)
    sd = repr.std(0, keepdim=True).clamp_min(eps)
    return (repr - mu) / sd


def l2_normalize(repr: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Per-node L2 normalization (does NOT remove a shared additive shift)."""
    return repr / repr.norm(dim=-1, keepdim=True).clamp_min(eps)
