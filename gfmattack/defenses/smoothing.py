"""Randomized smoothing on the alignment representation, with a certificate (C2).

Cohen, Rosenfeld, Kolter (2019): if a base classifier over phi + Gaussian noise returns the
top class with probability p, the smoothed classifier is provably robust to any L2
perturbation of the representation smaller than sigma * Phi^{-1}(p). We apply this on the
GFM's ALIGNMENT representation (the carrier the attack moves), giving the first certified
robustness statement for a GFM. The smoothing also damps the discrete-flip amplification
(an averaged token/expert decision does not flip on a single boundary crossing).

The base predictor is a callable representation -> logits [N, C]; the noise is added to the
representation, so the certified radius is in representation (carrier) space. Mapping it to an
input-space radius needs phi to be Lipschitz; state that assumption when reporting.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

try:
    from scipy.stats import norm, beta
    _HAVE_SCIPY = True
except Exception:  # pragma: no cover
    _HAVE_SCIPY = False

Predict = Callable[[torch.Tensor], torch.Tensor]  # repr [N,d] -> logits [N,C]
ABSTAIN = -1


def _clopper_pearson_lower(k: int, n: int, alpha: float) -> float:
    """Lower 1-alpha confidence bound on a binomial proportion (Clopper-Pearson)."""
    if k == 0:
        return 0.0
    return float(beta.ppf(alpha, k, n - k + 1))


@torch.no_grad()
def sample_counts(predict: Predict, repr: torch.Tensor, sigma: float, n: int,
                  num_classes: int, batch: int = 64) -> torch.Tensor:
    """Monte-Carlo class vote counts under N(0, sigma^2 I) on the representation.

    Returns counts [N_nodes, num_classes].
    """
    N = repr.shape[0]
    counts = torch.zeros(N, num_classes, dtype=torch.long, device=repr.device)
    done = 0
    while done < n:
        b = min(batch, n - done)
        noise = torch.randn(b, *repr.shape, device=repr.device, dtype=repr.dtype) * sigma
        for j in range(b):
            pred = predict(repr + noise[j]).argmax(-1)  # [N_nodes]
            counts[torch.arange(N, device=repr.device), pred] += 1
        done += b
    return counts


@dataclass
class Certificate:
    prediction: torch.Tensor   # [N] class or ABSTAIN
    radius: torch.Tensor       # [N] certified L2 radius in representation space (0 if abstain)


@torch.no_grad()
def certify(predict: Predict, repr: torch.Tensor, sigma: float, num_classes: int,
            n0: int = 100, n: int = 1000, alpha: float = 0.001,
            batch: int = 64) -> Certificate:
    """Cohen et al. certify: per-node top class + certified L2 radius (representation space)."""
    if not _HAVE_SCIPY:
        raise RuntimeError("certify needs scipy (norm, beta)")
    N = repr.shape[0]
    sel = sample_counts(predict, repr, sigma, n0, num_classes, batch).argmax(-1)  # top guess
    cnt = sample_counts(predict, repr, sigma, n, num_classes, batch)
    khat = cnt[torch.arange(N), sel]
    pred = torch.full((N,), ABSTAIN, dtype=torch.long)
    rad = torch.zeros(N)
    for i in range(N):
        p_low = _clopper_pearson_lower(int(khat[i]), n, alpha)
        if p_low > 0.5:
            pred[i] = int(sel[i])
            rad[i] = sigma * float(norm.ppf(p_low))
    return Certificate(pred, rad)


@torch.no_grad()
def smoothed_predict(predict: Predict, repr: torch.Tensor, sigma: float, num_classes: int,
                     n: int = 100, batch: int = 64) -> torch.Tensor:
    """Majority-vote smoothed prediction [N] (empirical, no certificate)."""
    return sample_counts(predict, repr, sigma, n, num_classes, batch).argmax(-1)
