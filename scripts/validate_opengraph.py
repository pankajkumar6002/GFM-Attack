"""Validate the OpenGraph adapter is faithful to the upstream pipeline.

Loads the pretrn_gen1 checkpoint through gfmattack.models.OpenGraphGFM, runs
predict() zero-shot on Cora over the test split, averages accuracy over N passes
(the graph transformer samples random anchors, so a single pass is stochastic --
upstream averages 10), and checks it matches the reproduced upstream number in
third_party/OPENGRAPH_REPRO.md (pretrn_gen1 -> Cora ~0.748 over 10 passes).

Run inside the `gfm-hkuds` conda env:
    python scripts/validate_opengraph.py
"""
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gfmattack.models.opengraph_wrapper import OpenGraphGFM

CKPT = os.path.join(
    REPO, "third_party", "OpenGraph", "Models", "pretrn_gen1.mod"
)
DATASET = "cora"
EXPECTED = 0.7483  # 10-pass upstream avg reproduced in OPENGRAPH_REPRO.md
TOL = 0.02
N_PASSES = 10


def main() -> int:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gfm = OpenGraphGFM(checkpoint=CKPT, device=device)

    test_idx = gfm.test_nodes(DATASET)
    labels = gfm.labels(DATASET, nodes=test_idx)

    accs = []
    for _ in range(N_PASSES):
        logits = gfm.predict(DATASET, nodes=test_idx)
        acc = (logits.argmax(-1) == labels).float().mean().item()
        accs.append(acc)
    mean_acc = sum(accs) / len(accs)

    # Sanity on the phi carrier and alignment subspace.
    phi = gfm.phi(DATASET, nodes=test_idx)
    basis = gfm.alignment_subspace(DATASET, rank=8, nodes=test_idx)

    print(f"device:               {device}")
    print(f"Cora test nodes:      {len(test_idx)}")
    print(f"class nodes (C):      {gfm.args.class_num}")
    print(f"phi (token) shape:    {tuple(phi.shape)}   (expected [*, 1024])")
    print(f"alignment_subspace:   {tuple(basis.shape)}  (expected [1024, 8])")
    print(f"per-pass accs:        {[round(a, 4) for a in accs]}")
    print(f"Cora {N_PASSES}-pass acc:   {mean_acc:.4f}   (expected ~{EXPECTED})")

    ok = abs(mean_acc - EXPECTED) <= TOL
    assert ok, f"acc {mean_acc:.4f} != {EXPECTED} (+/-{TOL})"
    print("PASS: adapter faithful.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
