"""The hero attack: spectral SVD-tokenizer evasion (plan, Method / Phase 1).

Objective: minimal edge (and optionally feature) edits that rotate the leading
singular subspace of the smoothed adjacency so the alignment map S misaligns and
downstream zero-shot predictions break. Two gradient modes:

  * mode="subspace": maximize subspace_misalignment between the clean top-k right
    singular subspace and the perturbed one. Pure alignment-layer objective,
    independent of any downstream head.
  * mode="task": maximize a caller-supplied downstream task loss, backpropagated
    through the tokenizer. Set fixed_basis=True for the stop-gradient surrogate
    (differentiate only the explicit Atilde term) to avoid SVD-backward blow-up
    at near-degenerate spectra.

The optimizer is PGD in a continuous relaxation of the edge-flip space, projected
to a hard L0 budget at the end (budget.project_topk_edges).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch

from ..graphutils import edge_budget_mask
from ..tokenizers import spectral_basis, spectral_tokens
from ..causal.subspace import subspace_misalignment
from .budget import apply_flips, edge_budget, project_topk_edges


@dataclass
class AttackResult:
    a_attacked: torch.Tensor
    flip: torch.Tensor
    n_flips: int
    misalignment: float
    loss_curve: list


TaskLoss = Callable[[torch.Tensor], torch.Tensor]  # tokens [N, 2d] -> scalar loss


class SpectralAlignAttack:
    def __init__(self, dim: int = 32, order: int = 3, rank: int = 8,
                 steps: int = 200, lr: float = 0.1, mode: str = "subspace",
                 fixed_basis: bool = False):
        self.dim = dim
        self.order = order
        self.rank = rank
        self.steps = steps
        self.lr = lr
        assert mode in ("subspace", "task")
        self.mode = mode
        self.fixed_basis = fixed_basis

    def _objective(self, a_pert: torch.Tensor, u_clean: torch.Tensor,
                   task_loss: Optional[TaskLoss]) -> torch.Tensor:
        if self.mode == "subspace":
            b = spectral_basis(a_pert, self.dim)
            return subspace_misalignment(u_clean, b.U[:, :self.rank])
        basis = spectral_basis(a_pert.detach(), self.dim) if self.fixed_basis else None
        tokens = spectral_tokens(a_pert, self.dim, self.order, basis=basis)
        assert task_loss is not None, "mode='task' requires a task_loss callable"
        return task_loss(tokens)

    def attack(self, a: torch.Tensor, ptb_rate: float = 0.05,
               task_loss: Optional[TaskLoss] = None) -> AttackResult:
        a = a.detach()
        n = a.shape[-1]
        tri = edge_budget_mask(n, device=a.device, dtype=torch.bool)
        num_edges = int(a[tri].sum().item()) if a[tri].sum() > 0 else int(tri.sum().item())
        budget = edge_budget(num_edges, ptb_rate)

        u_clean = spectral_basis(a, self.dim).U[:, :self.rank].detach()

        # Continuous flip logits over editable (i<j) pairs; init near "no flip".
        theta = torch.full((n, n), -3.0, device=a.device, dtype=a.dtype,
                           requires_grad=True)
        opt = torch.optim.Adam([theta], lr=self.lr)
        curve = []
        for _ in range(self.steps):
            opt.zero_grad()
            flip_soft = torch.sigmoid(theta) * tri
            flip_soft = flip_soft + flip_soft.transpose(-1, -2)
            a_pert = apply_flips(a, flip_soft)          # soft, differentiable
            loss = -self._objective(a_pert, u_clean, task_loss)  # maximize objective
            loss.backward()
            opt.step()
            curve.append(float(-loss.detach()))

        with torch.no_grad():
            flip = project_topk_edges(torch.sigmoid(theta) * tri, budget, tri)
            a_att = apply_flips(a, flip)
            b_att = spectral_basis(a_att, self.dim)
            mis = float(subspace_misalignment(u_clean, b_att.U[:, :self.rank]))
        return AttackResult(a_att, flip, int(flip.sum().item() // 2), mis, curve)
