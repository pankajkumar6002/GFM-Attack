"""Graph tensor utilities shared across attacks.

All functions operate on dense, symmetric adjacency matrices in torch so the
whole path stays differentiable. Real GFM loaders (see gfmattack/models) will
adapt sparse formats to these before calling an attack.
"""
from __future__ import annotations

import torch


def symmetrize(a: torch.Tensor) -> torch.Tensor:
    """Force symmetry and zero diagonal on a dense adjacency."""
    a = 0.5 * (a + a.transpose(-1, -2))
    return a - torch.diag_embed(torch.diagonal(a, dim1=-2, dim2=-1))


def normalized_adjacency(a: torch.Tensor, add_self_loops: bool = False,
                         eps: float = 1e-12) -> torch.Tensor:
    """Symmetric-normalized adjacency Abar = D^{-1/2} A D^{-1/2}."""
    if add_self_loops:
        n = a.shape[-1]
        a = a + torch.eye(n, dtype=a.dtype, device=a.device)
    deg = a.sum(-1)
    dinv = torch.rsqrt(deg.clamp_min(eps))
    return dinv.unsqueeze(-1) * a * dinv.unsqueeze(-2)


def smoothed_adjacency(a: torch.Tensor, order: int = 3,
                       add_self_loops: bool = False) -> torch.Tensor:
    """High-order smoothing Atilde = sum_{l=1..L} Abar^l (OpenGraph Eq. 3)."""
    abar = normalized_adjacency(a, add_self_loops=add_self_loops)
    acc = abar
    term = abar
    for _ in range(order - 1):
        term = term @ abar
        acc = acc + term
    return acc


def edge_budget_mask(n: int, device=None, dtype=torch.bool) -> torch.Tensor:
    """Upper-triangular (i<j) mask: the set of undirected edges an attacker may flip."""
    return torch.triu(torch.ones(n, n, device=device, dtype=dtype), diagonal=1)


def degree_distribution(a: torch.Tensor) -> torch.Tensor:
    return a.sum(-1)
