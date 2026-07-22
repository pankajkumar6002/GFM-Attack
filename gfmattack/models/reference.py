"""A reference spectral GFM implementing GFMWrapper, for exercising the full harness.

This stands in for OpenGraph/AnyGraph until their checkpoints are wired (Phase 0). It
uses the faithful spectral tokenizer plus a ridge-regression readout fit on a graph's
labels, so the whole evasion + cross-domain + causal pipeline runs end-to-end today and
becomes the template each real model is dropped into.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .base import GFMWrapper
from ..tokenizers import spectral_basis, spectral_tokens
from ..graphutils import normalized_adjacency


@dataclass
class RefGraph:
    a: torch.Tensor           # [N, N] adjacency
    y: torch.Tensor | None = None    # [N] labels (optional)


class ReferenceSpectralGFM(GFMWrapper):
    name = "reference-spectral"
    knobs = ("edges",)

    def __init__(self, dim: int = 32, order: int = 3, num_classes: int = 2,
                 ridge: float = 1e-2):
        self.dim = dim
        self.order = order
        self.num_classes = num_classes
        self.ridge = ridge
        self.W: torch.Tensor | None = None  # frozen readout, set by fit()

    def fit(self, g: RefGraph) -> "ReferenceSpectralGFM":
        """Fit the frozen readout on a (source) graph's clean tokens and labels."""
        assert g.y is not None, "fit needs labels"
        z = self.phi(g)
        yoh = torch.nn.functional.one_hot(g.y, self.num_classes).to(z.dtype)
        d = z.shape[1]
        self.W = torch.linalg.solve(
            z.t() @ z + self.ridge * torch.eye(d, dtype=z.dtype), z.t() @ yoh)
        return self

    def phi(self, g: RefGraph) -> torch.Tensor:
        return spectral_tokens(g.a, self.dim, self.order)

    def predict(self, g: RefGraph) -> torch.Tensor:
        assert self.W is not None, "call fit() first"
        return self.phi(g) @ self.W

    # alignment_subspace inherits the base default: top-`rank` right singular vectors
    # of the token matrix, i.e. directions in the [token_dim] representation space that
    # the causal driver can ablate. (The node-space spectral basis U of Abar is the
    # tokenizer internal; expose it separately if a spectral intervention is wanted.)
    def spectral_carrier(self, g: RefGraph, rank: int) -> torch.Tensor:
        return spectral_basis(g.a, self.dim).U[:, :rank]

    # convenience for attacks that want a differentiable task loss over the adjacency
    def task_loss(self, a: torch.Tensor, y: torch.Tensor, fixed_basis: bool = True):
        basis = spectral_basis(a.detach(), self.dim) if fixed_basis else None
        tokens = spectral_tokens(a, self.dim, self.order, basis=basis)
        return torch.nn.functional.cross_entropy(tokens @ self.W, y)
