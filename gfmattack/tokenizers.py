"""Reference spectral tokenizer, faithful to OpenGraph's real implementation.

Verified against third_party/OpenGraph/node_classification/{data_handler,model}.py
(see third_party/PHASE0_NOTES.md). The alignment map Phi is:

    Abar = D^-1/2 A D^-1/2                         (normalized adjacency)
    U, S, V = SVD(Abar)                            (of Abar, NOT the smoothed adj)
    feat = LayerNorm( U sqrt(S) (+ or ||) V sqrt(S) )   affine-free LayerNorm
    E = ( sum_{l=1..L} Abar^l ) @ feat            (power-sum smoothing applied AFTER)

Two earlier deviations are now fixed: (1) the SVD is of Abar and the smoothing is
applied to the LayerNorm'd SVD features, and (2) proj_mode="sum" (U+V) is the
node-classification default; "concat" ([U||V]) is the bipartite/link variant.
It is training-free and differentiable in A, so the spectral attack develops and
unit-tests against it before binding to the real OpenGraph/AnyGraph checkpoints.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .graphutils import normalized_adjacency, smoothed_adjacency


@dataclass
class SpectralBasis:
    """The alignment subspace S: leading singular vectors of the normalized adjacency."""
    U: torch.Tensor      # [N, d]
    S: torch.Tensor      # [d]
    V: torch.Tensor      # [N, d]
    abar: torch.Tensor   # [N, N] normalized adjacency (the SVD input)


def spectral_basis(a: torch.Tensor, dim: int) -> SpectralBasis:
    abar = normalized_adjacency(a)
    U, S, Vh = torch.linalg.svd(abar, full_matrices=False)
    d = min(dim, S.shape[-1])
    return SpectralBasis(U[:, :d], S[:d], Vh[:d, :].transpose(-1, -2), abar)


def spectral_tokens(a: torch.Tensor, dim: int, order: int = 3,
                    basis: SpectralBasis | None = None,
                    proj_mode: str = "sum") -> torch.Tensor:
    """Node tokens E = (sum_l Abar^l) @ LayerNorm(U sqrt(S) [+ or ||] V sqrt(S)).

    Passing a fixed `basis` (stop-gradient) gives the fixed-basis surrogate: the
    gradient then flows only through the explicit smoothing operator, avoiding
    SVD-backward blow-up at near-degenerate spectra.
    """
    b = basis if basis is not None else spectral_basis(a, dim)
    sqrt_s = torch.sqrt(b.S.clamp_min(0))
    us, vs = b.U * sqrt_s, b.V * sqrt_s
    feat = us + vs if proj_mode == "sum" else torch.cat([us, vs], dim=-1)
    feat = F.layer_norm(feat, (feat.shape[-1],))
    smooth = smoothed_adjacency(a, order=order)   # differentiable in A
    return smooth @ feat


def token_dim(dim: int, proj_mode: str = "sum") -> int:
    return dim if proj_mode == "sum" else 2 * dim
