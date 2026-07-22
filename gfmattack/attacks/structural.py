"""Structural (edge-modification) attacks (plan, robustness baselines + delivery vector).

`pgd_edge_attack` is the reusable engine: PGD in a continuous relaxation of the
undirected edge-flip space, maximizing any differentiable loss over the adjacency,
then projected to a hard L0 budget. It is the model-agnostic core shared by the
spectral attack and by the classical topology-attack baseline (Xu et al. 2019,
PGD topology attack). `random_edge_attack` is the random-flip control.

These reach only the graph structure — the point of the paper is that this class of
attack, applied to a GFM, hits message passing / the tokenizer input but cannot
express a cross-domain-transferable or alignment-targeted perturbation on its own.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from ..graphutils import edge_budget_mask
from .budget import apply_flips, edge_budget, project_topk_edges

LossFn = Callable[[torch.Tensor], torch.Tensor]  # adjacency [N,N] -> scalar (maximized)


@dataclass
class EdgeAttackResult:
    a_attacked: torch.Tensor
    flip: torch.Tensor
    n_flips: int
    budget: int
    loss_curve: list


def _num_edges(a: torch.Tensor, tri: torch.Tensor) -> int:
    s = float(a[tri].sum().item())
    return int(s) if s > 0 else int(tri.sum().item())


def pgd_edge_attack(a: torch.Tensor, loss_fn: LossFn, ptb_rate: float = 0.05,
                    steps: int = 200, lr: float = 0.2) -> EdgeAttackResult:
    """Maximize loss_fn(A) over binary edge flips within an L0 = ptb_rate*|E| budget."""
    a = a.detach()
    n = a.shape[-1]
    tri = edge_budget_mask(n, device=a.device, dtype=torch.bool)
    budget = edge_budget(_num_edges(a, tri), ptb_rate)

    theta = torch.full((n, n), -3.0, device=a.device, dtype=a.dtype, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=lr)
    curve = []
    for _ in range(steps):
        opt.zero_grad()
        soft = torch.sigmoid(theta) * tri
        soft = soft + soft.transpose(-1, -2)
        loss = -loss_fn(apply_flips(a, soft))
        loss.backward()
        opt.step()
        curve.append(float(-loss.detach()))

    with torch.no_grad():
        flip = project_topk_edges(torch.sigmoid(theta) * tri, budget, tri)
        a_att = apply_flips(a, flip)
    return EdgeAttackResult(a_att, flip, int(flip.sum().item() // 2), budget, curve)


def random_edge_attack(a: torch.Tensor, ptb_rate: float = 0.05,
                       seed: int = 0) -> EdgeAttackResult:
    a = a.detach()
    n = a.shape[-1]
    tri = edge_budget_mask(n, device=a.device, dtype=torch.bool)
    budget = edge_budget(_num_edges(a, tri), ptb_rate)
    g = torch.Generator(device=a.device).manual_seed(seed)
    flip = project_topk_edges(torch.rand(n, n, generator=g, device=a.device) * tri,
                              budget, tri)
    return EdgeAttackResult(apply_flips(a, flip), flip, int(flip.sum().item() // 2),
                            budget, [])
