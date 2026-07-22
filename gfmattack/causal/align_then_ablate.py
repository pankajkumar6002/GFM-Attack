"""The align-then-ablate causal driver (plan, E3 / "The causal test").

Runs the 2x2 (attack on/off x ablation on/off) plus a matched-rank random-subspace
placebo, and reports the mediated fraction: the share of the attack effect that is
routed through the alignment subspace P. The claim "the attack is carried by the
alignment layer" holds iff the effect collapses under P-ablation (mediated ~ 1) but
NOT under the random placebo (placebo mediated ~ 0), while clean accuracy under
P-ablation stays high (P is specific, not just capacity).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable

import torch

from .subspace import project_out, random_subspace
from ..eval.metrics import mediated_fraction


@dataclass
class CausalTable:
    acc_clean: float
    acc_attacked: float
    acc_clean_ablated: float          # benign accuracy after P-ablation (should stay high)
    acc_attacked_ablated: float
    acc_clean_placebo: float
    acc_attacked_placebo: float
    effect_full: float                # acc_clean - acc_attacked
    effect_ablated: float
    effect_placebo: float
    mediated_fraction: float          # ~1 => P carries the attack
    placebo_mediated_fraction: float  # ~0 => a random subspace does not

    def as_dict(self):
        return asdict(self)


Decode = Callable[[torch.Tensor], torch.Tensor]  # tokens [N,d] -> logits [N,C]


def _acc(tokens: torch.Tensor, decode: Decode, labels: torch.Tensor) -> float:
    return float((decode(tokens).argmax(-1) == labels).float().mean())


def align_then_ablate(tokens_clean: torch.Tensor, tokens_attacked: torch.Tensor,
                      decode: Decode, labels: torch.Tensor, P: torch.Tensor,
                      seed: int = 0) -> CausalTable:
    d, k = P.shape
    g = torch.Generator(device=tokens_clean.device).manual_seed(seed)
    P_rand = random_subspace(d, k, device=tokens_clean.device,
                             dtype=tokens_clean.dtype, generator=g)

    a_clean = _acc(tokens_clean, decode, labels)
    a_atk = _acc(tokens_attacked, decode, labels)
    a_clean_abl = _acc(project_out(tokens_clean, P), decode, labels)
    a_atk_abl = _acc(project_out(tokens_attacked, P), decode, labels)
    a_clean_ctrl = _acc(project_out(tokens_clean, P_rand), decode, labels)
    a_atk_ctrl = _acc(project_out(tokens_attacked, P_rand), decode, labels)

    eff_full = a_clean - a_atk
    eff_abl = a_clean_abl - a_atk_abl
    eff_ctrl = a_clean_ctrl - a_atk_ctrl
    return CausalTable(
        a_clean, a_atk, a_clean_abl, a_atk_abl, a_clean_ctrl, a_atk_ctrl,
        eff_full, eff_abl, eff_ctrl,
        mediated_fraction(eff_full, eff_abl),
        mediated_fraction(eff_full, eff_ctrl),
    )


def dose_response(tokens_clean: torch.Tensor, tokens_attacked: torch.Tensor,
                  decode: Decode, labels: torch.Tensor, P_full: torch.Tensor,
                  ranks: list) -> list:
    """Ablate rank 1..k of P and report the graded collapse (plan, A3)."""
    out = []
    for r in ranks:
        Pr = P_full[:, :r]
        eff_full = _acc(tokens_clean, decode, labels) - _acc(tokens_attacked, decode, labels)
        eff_abl = (_acc(project_out(tokens_clean, Pr), decode, labels)
                   - _acc(project_out(tokens_attacked, Pr), decode, labels))
        out.append((r, mediated_fraction(eff_full, eff_abl)))
    return out
