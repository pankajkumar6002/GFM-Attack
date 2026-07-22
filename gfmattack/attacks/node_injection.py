"""Node-injection attack (plan, node attacks / delivery vector).

Append `m` malicious nodes to the graph and optimize which existing nodes each one
links to (structure-only here, matching OpenGraph's structure tokenizer; feature
injection is added when wiring AnyGraph/GraphAny, whose SVD folds in features). This
is both a classical robustness baseline (cf. TDGIA / G-NIA / NIPA) and, for a GFM, a
way to perturb the alignment map without touching any existing edge.

Budget: number of injected nodes `m` (as a fraction of |V|) and `deg_budget` edges
per injected node. The injected nodes carry no labels and are excluded from the task.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

LossFn = Callable[[torch.Tensor], torch.Tensor]  # augmented adjacency -> scalar (maximized)


@dataclass
class InjectionResult:
    a_augmented: torch.Tensor    # [(N+m), (N+m)]
    inject_edges: torch.Tensor   # [m, N] binary
    num_inject: int
    deg_budget: int
    loss_curve: list


def augment(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Block adjacency for base `a` [N,N] and injected-to-existing edges `b` [m,N].

    Injected nodes are mutually non-adjacent (zero bottom-right block).
    """
    n = a.shape[-1]
    m = b.shape[0]
    top = torch.cat([a, b.transpose(-1, -2)], dim=-1)          # [N, N+m]
    bot = torch.cat([b, torch.zeros(m, m, dtype=a.dtype, device=a.device)], dim=-1)
    return torch.cat([top, bot], dim=-2)                        # [N+m, N+m]


def _project_rows_topk(b: torch.Tensor, k: int) -> torch.Tensor:
    """Binarize each injected node's edge row to its top-k existing-node links."""
    out = torch.zeros_like(b)
    k = min(k, b.shape[-1])
    idx = torch.topk(b, k, dim=-1).indices
    out.scatter_(-1, idx, 1.0)
    return out


class NodeInjectionAttack:
    def __init__(self, num_inject: int, deg_budget: int, steps: int = 200,
                 lr: float = 0.2):
        self.m = num_inject
        self.deg_budget = deg_budget
        self.steps = steps
        self.lr = lr

    def attack(self, a: torch.Tensor, loss_fn: LossFn) -> InjectionResult:
        a = a.detach()
        n = a.shape[-1]
        logits = torch.full((self.m, n), -2.0, device=a.device, dtype=a.dtype,
                            requires_grad=True)
        opt = torch.optim.Adam([logits], lr=self.lr)
        curve = []
        for _ in range(self.steps):
            opt.zero_grad()
            b_soft = torch.sigmoid(logits)
            loss = -loss_fn(augment(a, b_soft))
            loss.backward()
            opt.step()
            curve.append(float(-loss.detach()))

        with torch.no_grad():
            b_hard = _project_rows_topk(torch.sigmoid(logits), self.deg_budget)
            a_aug = augment(a, b_hard)
        return InjectionResult(a_aug, b_hard, self.m, self.deg_budget, curve)
