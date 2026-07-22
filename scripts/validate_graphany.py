"""Validate the GraphAny adapter is faithful to the upstream pipeline.

Loads the arxiv-pretrained checkpoint through gfmattack.models.GraphAnyGFM,
runs predict() zero-shot on Cora, and asserts test accuracy == 79.4 (+/-0.2),
matching third_party/GRAPHANY_REPRO.md (Arxiv ckpt -> Cora 79.4).

Run inside the `gfm-graphany` conda env, CPU only:
    python scripts/validate_graphany.py
"""
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gfmattack.models.graphany_wrapper import GraphAnyGFM

CKPT = os.path.join(
    REPO, "third_party", "GraphAny", "checkpoints", "graph_any_arxiv.pt"
)
EXPECTED = 79.4
TOL = 0.2


def main() -> int:
    gfm = GraphAnyGFM(checkpoint=CKPT, device="cpu")

    test_idx = gfm.test_nodes("Cora")
    logits = gfm.predict("Cora", nodes=test_idx)
    labels = gfm.labels("Cora", nodes=test_idx)
    acc = (logits.argmax(-1) == labels).float().mean().item() * 100.0

    # Sanity on the phi carrier and alignment subspace.
    phi = gfm.phi("Cora", nodes=test_idx)
    att = gfm.attention("Cora", nodes=test_idx)
    basis = gfm.alignment_subspace("Cora", rank=4, nodes=test_idx)

    print(f"Cora test nodes:      {len(test_idx)}")
    print(f"phi (dist) shape:     {tuple(phi.shape)}   (expected [*, 20])")
    print(f"attention shape:      {tuple(att.shape)}   (expected [*, 3])")
    print(f"alignment_subspace:   {tuple(basis.shape)}  (expected [20, 4])")
    print(f"Cora test acc:        {acc:.2f}   (expected {EXPECTED})")

    ok = abs(acc - EXPECTED) <= TOL
    assert ok, f"acc {acc:.2f} != {EXPECTED} (+/-{TOL})"
    print("PASS: adapter faithful.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
