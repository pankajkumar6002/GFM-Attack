"""Attack and causal-mediation metrics (plan, "Targets, datasets, baselines, metrics").

All functions take plain numbers or 1-D label arrays so they are backend-agnostic
(numpy or torch tensors both work through float()).
"""
from __future__ import annotations

from typing import Mapping, Sequence


def attack_success_rate(acc_clean: float, acc_attacked: float) -> float:
    """Relative accuracy degradation ASR = (A_clean - A_atk) / A_clean."""
    if acc_clean <= 0:
        return 0.0
    return (acc_clean - acc_attacked) / acc_clean


def accuracy_drop(acc_clean: float, acc_attacked: float) -> float:
    return acc_clean - acc_attacked


def flip_rate(pred_clean: Sequence[int], pred_attacked: Sequence[int]) -> float:
    """Fraction of instances whose prediction changed under attack."""
    n = len(pred_clean)
    if n == 0:
        return 0.0
    flips = sum(int(a != b) for a, b in zip(pred_clean, pred_attacked))
    return flips / n


def cross_domain_transfer_rate(asr_by_target: Mapping[str, float],
                               source_domain: str) -> float:
    """CDTR: mean ASR over target domains, excluding the crafting (source) domain."""
    targets = [v for k, v in asr_by_target.items() if k != source_domain]
    if not targets:
        return 0.0
    return sum(targets) / len(targets)


def transfer_ratio(cdtr: float, asr_source: float) -> float:
    """How much of the source-domain effect survives the domain jump."""
    if asr_source <= 0:
        return 0.0
    return cdtr / asr_source


def mediated_fraction(effect_full: float, effect_ablated: float) -> float:
    """Fraction of the attack effect routed through the ablated subspace.

    1 - (attack effect with subspace removed) / (attack effect intact).
    Near 1.0 => the subspace causally carries the attack; near 0.0 => it does not.
    `effect_*` are attack effects, e.g. (A_clean - A_attacked), in each condition.
    """
    if effect_full == 0:
        return 0.0
    return 1.0 - (effect_ablated / effect_full)


def universality_hitrate(asr_by_target: Mapping[str, float], tau: float = 0.1) -> float:
    """Fraction of target domains a single universal perturbation degrades past tau."""
    if not asr_by_target:
        return 0.0
    hits = sum(int(v > tau) for v in asr_by_target.values())
    return hits / len(asr_by_target)
