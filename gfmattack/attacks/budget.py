"""Perturbation budget and stealth constraints (plan, threat model + A2).

Edge budget is expressed both absolutely (number of flips) and relatively
(fraction of |E|, the field convention). Stealth checks report degree- and
homophily-preservation for unnoticeability (Nettack convention).
"""
from __future__ import annotations

import torch


def edge_budget(num_edges: int, ptb_rate: float) -> int:
    """Number of allowed edge flips = ptb_rate * |E|."""
    return max(1, int(round(ptb_rate * num_edges)))


def project_topk_edges(delta: torch.Tensor, budget: int,
                       tri_mask: torch.Tensor) -> torch.Tensor:
    """Project a continuous symmetric perturbation to a binary top-`budget` edge-flip mask.

    delta: [N, N] continuous flip magnitudes (>=0 means "flip this pair").
    tri_mask: upper-triangular bool mask of editable undirected pairs.
    Returns a symmetric 0/1 flip matrix with at most `budget` undirected flips.
    """
    scores = torch.where(tri_mask, delta.abs(), torch.zeros_like(delta))
    flat = scores.flatten()
    k = min(budget, int(tri_mask.sum().item()))
    if k <= 0:
        return torch.zeros_like(delta)
    idx = torch.topk(flat, k).indices
    flip = torch.zeros_like(flat)
    flip[idx] = 1.0
    flip = flip.view_as(delta)
    return flip + flip.transpose(-1, -2)


def apply_flips(a: torch.Tensor, flip: torch.Tensor) -> torch.Tensor:
    """Apply a 0/1 flip matrix to a 0/1 adjacency: a_ij XOR flip_ij."""
    return a + flip - 2 * a * flip


def degree_preservation(a_clean: torch.Tensor, a_attacked: torch.Tensor) -> float:
    """L1 change in degree distribution, normalized by total degree (lower = stealthier)."""
    d0 = a_clean.sum(-1)
    d1 = a_attacked.sum(-1)
    return float((d0 - d1).abs().sum() / d0.sum().clamp_min(1))
