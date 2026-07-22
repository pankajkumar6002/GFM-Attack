"""Margin-hardened codebook (C1) for GFT-style discrete alignment.

The codebook token-flip attack works because embeddings sit near Voronoi boundaries. C1
trains the representation to push each embedding away from the nearest boundary and enforces
inter-token separation, so the attacker needs a larger perturbation to flip a token. These are
the objectives; the actual finetune of the real GFT encoder+codebook is run in the gfm-gft env
(scripts/robustify_gft.py), the synthetic demo validates the mechanism.

Cosine and Euclidean variants are provided; real GFT uses a cosine, 4-head codebook.
"""
from __future__ import annotations

import torch


def _dist(z: torch.Tensor, C: torch.Tensor, cosine: bool) -> torch.Tensor:
    """Pairwise distances (smaller = closer). z:[N,d], C:[K,d] -> [N,K]."""
    if cosine:
        zc = torch.nn.functional.normalize(z, dim=-1)
        Cc = torch.nn.functional.normalize(C, dim=-1)
        return 1.0 - zc @ Cc.t()          # cosine distance
    return torch.cdist(z, C)


def assignment_margin(z: torch.Tensor, C: torch.Tensor, cosine: bool = True) -> torch.Tensor:
    """Per-embedding boundary margin: (2nd-nearest - nearest) token distance. Larger = safer."""
    d = _dist(z, C, cosine)
    two = d.topk(2, dim=-1, largest=False).values
    return two[:, 1] - two[:, 0]


def margin_loss(z: torch.Tensor, C: torch.Tensor, cosine: bool = True,
                target: float = 0.5) -> torch.Tensor:
    """Hinge that pushes each embedding at least `target` past the nearest boundary."""
    m = assignment_margin(z, C, cosine)
    return torch.clamp(target - m, min=0).mean()


def separation_loss(C: torch.Tensor, gamma: float = 1.0, cosine: bool = True) -> torch.Tensor:
    """Penalize codebook token pairs closer than gamma (enforce spread)."""
    d = _dist(C, C, cosine)
    K = C.shape[0]
    d = d + torch.eye(K, device=C.device, dtype=C.dtype) * 1e9  # ignore self
    nearest = d.min(-1).values
    return torch.clamp(gamma - nearest, min=0).mean()


def robust_codebook_loss(z: torch.Tensor, C: torch.Tensor, cosine: bool = True,
                         target: float = 0.5, gamma: float = 1.0,
                         w_sep: float = 0.1) -> torch.Tensor:
    """C1 objective: enlarge assignment margins + enforce inter-token separation."""
    return margin_loss(z, C, cosine, target) + w_sep * separation_loss(C, gamma, cosine)


def flip_budget(z: torch.Tensor, C: torch.Tensor, cosine: bool = True,
                steps: int = 200, lr: float = 0.05, max_budget: float = 5.0) -> torch.Tensor:
    """Empirical min L2 perturbation to flip each embedding's token (robustness metric).

    Binary-search-free: gradient-push each z toward its 2nd-nearest token until the argmin
    flips, record the norm. Larger = more robust. Returns [N] budgets (max_budget if unflipped).
    """
    from ..attacks.codebook_flip import assign, nearest_two
    j0 = assign(z, C)
    _, tgt = nearest_two(z, C)
    out = torch.full((z.shape[0],), max_budget, device=z.device, dtype=z.dtype)
    delta = torch.zeros_like(z).requires_grad_(True)
    opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        zp = z.detach() + delta
        d = _dist(zp, C, cosine)
        loss = (d.gather(1, tgt[:, None]) - d.gather(1, j0[:, None])).clamp(min=-1).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            jp = assign(z.detach() + delta, C)
            nb = delta.norm(dim=-1)
            newly = (jp != j0) & (nb < out)
            out[newly] = nb[newly]
    return out
