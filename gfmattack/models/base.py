"""Uniform wrapper interface every target GFM is adapted to.

The attack and causal code only ever see this interface, so binding a new model
means implementing `phi` (the alignment map) and `predict` (decoder) once. This
is the seam that decouples the model-agnostic attack kernel from each repo's
idiosyncratic loading. See the plan, "Repository layout" and Phase 0.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch


class GFMWrapper(ABC):
    """Adapter exposing a GFM's alignment map and decoder to the attack harness."""

    name: str = "abstract"
    #: which attacker knobs this model exposes: subset of {"edges","features","text"}
    knobs: tuple = ()

    @abstractmethod
    def phi(self, graph: Any) -> torch.Tensor:
        """Alignment map: return the shared-space representation S for `graph`.

        For spectral GFMs this is the leading singular subspace / node tokens; for
        text GFMs the unified embedding; for GFT the codebook token assignments.
        Must be differentiable in whatever knobs `knobs` advertises.
        """

    @abstractmethod
    def predict(self, graph: Any) -> torch.Tensor:
        """Zero-shot task logits for `graph` (node/link/graph level as applicable)."""

    def alignment_subspace(self, graph: Any, rank: int) -> torch.Tensor:
        """Return an orthonormal [d, rank] basis of the alignment subspace P.

        Default: top-`rank` right singular vectors of phi(graph). Override when the
        carrier is discrete (GFT codebook) or otherwise not an SVD subspace.
        """
        s = self.phi(graph)
        _, _, Vh = torch.linalg.svd(s - s.mean(0, keepdim=True), full_matrices=False)
        return Vh[:rank].transpose(-1, -2)
