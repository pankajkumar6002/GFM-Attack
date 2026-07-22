"""Codebook token-flip attack for GFT-style discrete alignment (plan, Method).

GFT's carrier is a discrete vector-quantized codebook: an embedding z is assigned the
nearest codebook token j = argmin_j ||z - c_j||. Cross-domain knowledge is stored as these
tokens, so flipping a token is a discrete, discontinuous output change with a clean
do-operator ablation (pin the index). We push z across the Voronoi boundary to a target
token by minimizing the boundary margin ||z+delta - c_j'|| - ||z+delta - c_j||.

This operates in embedding space (representation-space evasion). Input-space realization
(perturb text/structure -> z through the encoder, straight-through the quantizer) uses the
GFT wrapper's encoder; the objective is identical.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


def assign(z: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    """Nearest-codebook token index for each row of z. z:[N,d], C:[K,d] -> [N]."""
    d2 = torch.cdist(z, C)          # [N, K]
    return d2.argmin(-1)


def nearest_two(z: torch.Tensor, C: torch.Tensor):
    """Indices of the nearest and second-nearest codebook token per row."""
    d2 = torch.cdist(z, C)
    idx = d2.topk(2, dim=-1, largest=False).indices
    return idx[:, 0], idx[:, 1]


@dataclass
class FlipResult:
    z_adv: torch.Tensor
    assign_clean: torch.Tensor
    assign_adv: torch.Tensor
    flip_rate: float
    budget: float


class CodebookFlipAttack:
    """Push embeddings across codebook Voronoi boundaries under an L2 budget."""

    def __init__(self, budget: float = 0.5, steps: int = 200, lr: float = 0.05):
        self.budget = budget
        self.steps = steps
        self.lr = lr

    def attack(self, z: torch.Tensor, C: torch.Tensor,
               targets: torch.Tensor | None = None) -> FlipResult:
        z = z.detach()
        j_clean = assign(z, C)
        if targets is None:                      # untargeted: aim at the 2nd-nearest token
            _, targets = nearest_two(z, C)

        delta = torch.zeros_like(z, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=self.lr)
        for _ in range(self.steps):
            opt.zero_grad()
            zp = z + delta
            d_cur = (zp - C[j_clean]).pow(2).sum(-1)
            d_tgt = (zp - C[targets]).pow(2).sum(-1)
            # minimize (dist to target - dist to current): cross the boundary
            loss = (d_tgt - d_cur).clamp(min=-1.0).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():                 # project to the L2 ball per row
                norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                factor = (norm > self.budget).float()
                delta.mul_(1 - factor + factor * self.budget / norm)

        with torch.no_grad():
            z_adv = z + delta
            j_adv = assign(z_adv, C)
            flip = float((j_adv != j_clean).float().mean())
        return FlipResult(z_adv, j_clean, j_adv, flip, self.budget)
