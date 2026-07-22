"""Closed-form and iterative linear concept erasure for the align-then-ablate test.

Plain orthogonal projection (``subspace.project_out``) removes the alignment
directions whole. That is confounded (plan, A4): those same directions also carry
clean task signal, so ablating them can depress clean accuracy and muddy the
mediated fraction. Two erasers give a *minimal* removal instead:

  LEACE (Belrose et al. 2023, arXiv:2306.03819): the least-squares-optimal affine
    edit that makes a linear concept unrecoverable. r(x) = x - (x - mu) A^T with
    A = Sigma^{1/2} P_w Sigma^{-1/2}, P_w the projector onto the whitened
    cross-covariance column space. Removes the linearly-predictable part of the
    concept while changing x as little as possible (in expected squared norm).

  INLP (Ravfogel et al. 2020, arXiv:2004.07667): iterated nullspace projection.
    Fit a linear separator for the concept, project it out, repeat; the eraser is
    orthogonal projection onto the intersection of the nullspaces.

Both are fit on CLEAN representations only and then applied to clean and attacked
alike, so the eraser never sees the attack.
"""
from __future__ import annotations

import torch


def _sym_pow(sigma: torch.Tensor, p: float, eps: float = 1e-6) -> torch.Tensor:
    """Symmetric matrix power via eigendecomposition (sigma assumed PSD)."""
    sigma = 0.5 * (sigma + sigma.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(sigma)
    evals = evals.clamp_min(eps)
    return (evecs * evals.pow(p)) @ evecs.transpose(-1, -2)


class LinearEraser:
    """Affine eraser r(x) = x - (x - mu) A^T. Stores double buffers, casts on call."""

    def __init__(self, mu: torch.Tensor, A: torch.Tensor):
        self.mu = mu
        self.A = A

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        dt, dev = x.dtype, x.device
        xd = x.to(torch.float64)
        mu = self.mu.to(dev)
        A = self.A.to(dev)
        return (xd - (xd - mu) @ A.transpose(-1, -2)).to(dt)


def fit_leace(X: torch.Tensor, Z: torch.Tensor, eps: float = 1e-6) -> LinearEraser:
    """Fit a LEACE eraser that removes the linearly-predictable concept Z from X.

    X:[n,d] representations, Z:[n,k] concept (e.g. coordinates in the alignment
    subspace, Z = (X - mean) @ P_align). Returns an eraser applicable to any [*,d].
    """
    X = X.to(torch.float64)
    Z = Z.to(torch.float64)
    n = X.shape[0]
    mu = X.mean(0, keepdim=True)
    Xc = X - mu
    Zc = Z - Z.mean(0, keepdim=True)
    sigma = (Xc.transpose(-1, -2) @ Xc) / n              # d x d
    w_half = _sym_pow(sigma, 0.5, eps)                    # Sigma^{1/2}
    w_inv = _sym_pow(sigma, -0.5, eps)                    # Sigma^{-1/2}
    sxz = (Xc.transpose(-1, -2) @ Zc) / n                 # d x k
    wsxz = w_inv @ sxz                                    # whitened cross-cov
    U, S, _ = torch.linalg.svd(wsxz, full_matrices=False)
    if S.numel() == 0 or float(S.max()) == 0.0:
        A = torch.zeros_like(sigma)
    else:
        rank = int((S > eps * S.max()).sum().clamp_min(1))
        Uk = U[:, :rank]
        Pw = Uk @ Uk.transpose(-1, -2)                    # projector, whitened space
        A = w_half @ Pw @ w_inv                           # oblique eraser matrix
    return LinearEraser(mu, A)


def fit_leace_subspace(X: torch.Tensor, P_align: torch.Tensor, eps: float = 1e-6) -> LinearEraser:
    """LEACE erasing the alignment subspace directly: concept Z = (X - mean) @ P_align.

    Same target directions as ``project_out(x, P_align)`` but the minimal (whitened,
    oblique) removal instead of a whole orthogonal projection -- the apples-to-apples
    contrast for A4.
    """
    Xc = X - X.mean(0, keepdim=True)
    Z = Xc.to(torch.float64) @ P_align.to(torch.float64)
    return fit_leace(X, Z, eps)


class ProjectionEraser:
    """Orthogonal projection onto the nullspace of accumulated directions (INLP)."""

    def __init__(self, N: torch.Tensor):
        self.N = N  # [d,d] projector onto the retained (kept) subspace

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        dt, dev = x.dtype, x.device
        return (x.to(torch.float64) @ self.N.to(dev).transpose(-1, -2)).to(dt)


def fit_inlp(X: torch.Tensor, labels: torch.Tensor, num_iters: int = 8,
             eps: float = 1e-9) -> ProjectionEraser:
    """INLP eraser for a (multi-class) concept via iterated mean-difference nullspace.

    Each round fits the class-mean-separating directions on the current residual,
    orthonormalizes them, and projects them out; returns the composed nullspace
    projector. Fit on X only (typically clean reps), applied to clean and attacked.
    """
    X = X.to(torch.float64)
    d = X.shape[1]
    N = torch.eye(d, dtype=torch.float64, device=X.device)   # kept-subspace projector
    classes = torch.unique(labels)
    Xw = X.clone()
    for _ in range(num_iters):
        gmean = Xw.mean(0, keepdim=True)
        dirs = []
        for c in classes:
            m = Xw[labels == c].mean(0, keepdim=True) - gmean
            dirs.append(m.squeeze(0))
        W = torch.stack(dirs, dim=1)                          # [d, C]
        norm = W.norm(dim=0)
        W = W[:, norm > eps]
        if W.shape[1] == 0:
            break
        Q, _ = torch.linalg.qr(W)                             # orthonormal directions
        proj_out = torch.eye(d, dtype=torch.float64, device=X.device) - Q @ Q.transpose(-1, -2)
        N = proj_out @ N
        Xw = Xw @ proj_out.transpose(-1, -2)
    return ProjectionEraser(N)
