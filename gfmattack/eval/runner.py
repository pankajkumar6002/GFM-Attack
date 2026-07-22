"""Experiment runners: evasion (E1), cross-domain transfer (E2), causal (E3).

Model-agnostic: they take any GFMWrapper. Here they are exercised against the reference
spectral GFM; each real model drops into the same calls once wired. Results are plain
dicts, ready to serialize into result tables.
"""
from __future__ import annotations

from typing import Callable, Mapping

import torch

from ..attacks.spectral import SpectralAlignAttack
from ..attacks.structural import random_edge_attack
from ..models.reference import ReferenceSpectralGFM, RefGraph
from ..causal.align_then_ablate import align_then_ablate
from .metrics import (attack_success_rate, flip_rate, cross_domain_transfer_rate,
                      transfer_ratio)


def _acc(model: ReferenceSpectralGFM, g: RefGraph) -> float:
    return float((model.predict(g).argmax(-1) == g.y).float().mean())


def run_evasion(model: ReferenceSpectralGFM, g: RefGraph, ptb_rate: float = 0.1,
                steps: int = 200) -> dict:
    """E1: attack one graph, compare to a random-flip control at equal budget."""
    clean = _acc(model, g)
    atk = SpectralAlignAttack(dim=model.dim, order=model.order, steps=steps,
                              mode="task", fixed_basis=False)
    res = atk.attack(g.a, ptb_rate=ptb_rate,
                     task_loss=lambda t: torch.nn.functional.cross_entropy(t @ model.W, g.y))
    ga = RefGraph(res.a_attacked, g.y)
    attacked = _acc(model, ga)
    rnd = _acc(model, RefGraph(random_edge_attack(g.a, ptb_rate).a_attacked, g.y))
    pred_clean = model.predict(g).argmax(-1).tolist()
    pred_atk = model.predict(ga).argmax(-1).tolist()
    return {
        "acc_clean": clean, "acc_attacked": attacked, "acc_random": rnd,
        "asr": attack_success_rate(clean, attacked),
        "asr_random": attack_success_rate(clean, rnd),
        "flip_rate": flip_rate(pred_clean, pred_atk),
        "n_flips": res.n_flips, "ptb_rate": ptb_rate,
        "attacked_graph": ga,
    }


def run_transfer(model: ReferenceSpectralGFM, source: str,
                 domains: Mapping[str, RefGraph], ptb_rate: float = 0.1,
                 steps: int = 200) -> dict:
    """E2: craft on `source`, measure attack success on every domain (transfer)."""
    src = domains[source]
    atk = SpectralAlignAttack(dim=model.dim, order=model.order, steps=steps,
                              mode="task", fixed_basis=False)
    res = atk.attack(src.a, ptb_rate=ptb_rate,
                     task_loss=lambda t: torch.nn.functional.cross_entropy(t @ model.W, src.y))
    # A cross-domain "carrier" perturbation: reuse the crafted edge-flip pattern where it
    # fits each target's node set (here targets share size for the reference demo).
    flip = res.flip
    asr = {}
    for name, g in domains.items():
        f = flip if flip.shape == g.a.shape else torch.zeros_like(g.a)
        from ..attacks.budget import apply_flips
        ga = RefGraph(apply_flips(g.a, f), g.y)
        asr[name] = attack_success_rate(_acc(model, g), _acc(model, ga))
    cdtr = cross_domain_transfer_rate(asr, source)
    return {"asr_by_domain": asr, "cdtr": cdtr,
            "transfer_ratio": transfer_ratio(cdtr, asr[source])}


def run_causal(model: ReferenceSpectralGFM, g: RefGraph, rank: int = 4,
               ptb_rate: float = 0.1, steps: int = 200) -> dict:
    """E3: align-then-ablate on one graph; returns the 2x2 causal table."""
    ev = run_evasion(model, g, ptb_rate=ptb_rate, steps=steps)
    tokens_clean = model.phi(g)
    tokens_attacked = model.phi(ev["attacked_graph"])
    P = model.alignment_subspace(g, rank)
    tab = align_then_ablate(tokens_clean, tokens_attacked,
                            lambda t: t @ model.W, g.y, P)
    return {"evasion": {k: v for k, v in ev.items() if k != "attacked_graph"},
            "causal": tab.as_dict()}
