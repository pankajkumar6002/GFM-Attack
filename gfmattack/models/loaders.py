"""Loader registry for the six target GFMs (plan, Phase 0 go/no-go gate).

Each loader wraps a public repo behind the GFMWrapper interface. They raise
NotImplementedError until Phase 0 wires the actual checkpoints; the metadata
(repo, family, knobs, carrier) is filled in so the harness and configs can be
built and tested against the reference tokenizer first.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str          # "spectral" | "text" | "codebook"
    repo: str
    arxiv: str
    knobs: tuple         # attacker-controllable inputs
    carrier: str         # what the cross-domain perturbation must survive in
    heavy: bool = False  # True if pretraining/checkpoint is expensive


REGISTRY = {
    "opengraph": ModelSpec(
        "opengraph", "spectral", "https://github.com/HKUDS/OpenGraph", "2403.01121",
        knobs=("edges",), carrier="leading SVD subspace of smoothed adjacency"),
    "anygraph": ModelSpec(
        "anygraph", "spectral", "https://github.com/HKUDS/AnyGraph", "2408.10700",
        knobs=("edges", "features"),
        carrier="joint SVD subspace + top-1 MoE expert routing"),
    "graphany": ModelSpec(
        "graphany", "spectral", "https://github.com/DeepGraphLearning/GraphAny",
        "2405.20445", knobs=("edges", "features"),
        carrier="closed-form pinv solve space + entropy-normalized fusion"),
    "ofa": ModelSpec(
        "ofa", "text", "https://github.com/LechengKong/OneForAll", "2310.00149",
        knobs=("text", "edges"),
        carrier="frozen LLM text-embedding of nodes/edges/class nodes"),
    "gft": ModelSpec(
        "gft", "codebook", "https://github.com/Zehong-Wang/GFT", "2411.06070",
        knobs=("text", "edges"),
        carrier="discrete VQ computation-tree codebook token assignment"),
    "zerog": ModelSpec(
        "zerog", "text", "https://github.com/NineAbyss/ZeroG", "2402.11235",
        knobs=("text",), carrier="SBERT node-vs-class-description similarity space"),
    "unigraph": ModelSpec(
        "unigraph", "text", "https://github.com/yf-he/UniGraph", "2402.13630",
        knobs=("text",), carrier="LM [CLS] embedding propagated by GNN", heavy=True),
}


def load(name: str, **kwargs):
    """Instantiate a GFMWrapper for `name`. Implemented per-model during Phase 0."""
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; known: {sorted(REGISTRY)}")
    if name == "graphany":
        from .graphany_wrapper import GraphAnyGFM
        return GraphAnyGFM(**kwargs)
    if name == "gft":
        from .gft_wrapper import GFTGFM
        return GFTGFM(**kwargs)
    raise NotImplementedError(
        f"Phase 0: wire {name} from {REGISTRY[name].repo} behind GFMWrapper. "
        "The reference tokenizer (gfmattack.tokenizers) stands in until then.")
