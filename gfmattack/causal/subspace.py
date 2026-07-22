"""Alignment-subspace identification and ablation for the align-then-ablate test.

These are the tools behind the paper's methodological signature (plan, "The
causal test"). Step 1 identifies the alignment subspace P (Procrustes / CKA /
principal angles); Step 2 ablates it (projection / LEACE-style closed form).
The align_then_ablate driver (separate module) composes these into the 2x2 test.
"""
from __future__ import annotations

import torch


def _center(x: torch.Tensor) -> torch.Tensor:
    return x - x.mean(0, keepdim=True)


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Linear CKA similarity between two [N, d] representation sets (Kornblith 2019)."""
    x, y = _center(x), _center(y)
    xy = (x.transpose(-1, -2) @ y).norm() ** 2
    xx = (x.transpose(-1, -2) @ x).norm()
    yy = (y.transpose(-1, -2) @ y).norm()
    return xy / (xx * yy).clamp_min(1e-12)


def orthogonal_procrustes(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Orthogonal map R minimizing ||X R - Y||_F  (R'R = I). Rows are paired samples."""
    m = x.transpose(-1, -2) @ y
    U, _, Vh = torch.linalg.svd(m, full_matrices=False)
    return U @ Vh


def principal_angles(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Principal angles (radians) between subspaces spanned by columns of q1, q2.

    q1, q2 need not be orthonormal; they are orthonormalized first.
    """
    q1, _ = torch.linalg.qr(q1)
    q2, _ = torch.linalg.qr(q2)
    s = torch.linalg.svdvals(q1.transpose(-1, -2) @ q2).clamp(-1, 1)
    return torch.arccos(s)


def subspace_misalignment(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """sum sin^2(theta_i): 0 when subspaces coincide, k when orthogonal.

    This is the differentiable objective the spectral attack maximizes.
    """
    q1n, _ = torch.linalg.qr(q1)
    q2n, _ = torch.linalg.qr(q2)
    cos2 = torch.linalg.svdvals(q1n.transpose(-1, -2) @ q2n).clamp(-1, 1) ** 2
    return (1.0 - cos2).sum()


def project_out(x: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Ablate subspace: x <- (I - P P^T) x, with P an orthonormal [d, k] basis."""
    p, _ = torch.linalg.qr(basis)
    return x - (x @ p) @ p.transpose(-1, -2)


def random_subspace(d: int, k: int, device=None, dtype=torch.float32,
                    generator: torch.Generator | None = None) -> torch.Tensor:
    """Matched-rank random subspace for the placebo ablation (plan, A4)."""
    g = torch.randn(d, k, device=device, dtype=dtype, generator=generator)
    q, _ = torch.linalg.qr(g)
    return q
