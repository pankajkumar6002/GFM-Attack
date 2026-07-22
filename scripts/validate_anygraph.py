"""Validate the AnyGraph adapter is faithful to the upstream pipeline.

Loads the pretrain_link2 checkpoint through gfmattack.models.AnyGraphGFM, runs
predict() zero-shot link prediction on Citeseer (unseen by link2), computes
Recall@20 the same way the upstream eval does, averages 5 passes, and checks it
matches the reproduced upstream number in third_party/ANYGRAPH_REPRO.md
(pretrain_link2 -> Citeseer Recall@20 ~0.794).

Run inside the `gfm-hkuds` conda env:
    python scripts/validate_anygraph.py
"""
import os
import sys

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gfmattack.models.anygraph_wrapper import AnyGraphGFM

CKPT = os.path.join(REPO, "third_party", "AnyGraph", "Models", "pretrain_link2.mod")
DATASET = "citeseer"
EXPECTED_RECALL = 0.7941
TOL = 0.01
TOPK = 20
N_PASSES = 5


def recall_at_k(scores: torch.Tensor, src_nodes, tstLocs, k: int) -> float:
    _, top = torch.topk(scores, k)
    top = top.cpu().numpy()
    total = 0.0
    for i, node in enumerate(src_nodes.cpu().numpy()):
        gt = tstLocs[node]
        hit = sum(1 for v in gt if v in set(top[i]))
        total += hit / len(gt)
    return total / len(src_nodes)


def main() -> int:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gfm = AnyGraphGFM(checkpoint=CKPT, device=device)

    src = gfm.test_nodes(DATASET)
    tstLocs = gfm.test_targets(DATASET)
    _, expert_id = gfm.assigned_expert(DATASET)

    recalls = []
    for _ in range(N_PASSES):
        # refresh projectors per pass, as upstream does (randomized SVD)
        gfm.load_dataset(DATASET).make_projectors()
        gfm._expert_cache.clear()
        scores = gfm.predict(DATASET, nodes=src)
        recalls.append(recall_at_k(scores, src, tstLocs, TOPK))
    mean_recall = float(np.mean(recalls))

    phi = gfm.phi(DATASET)
    basis = gfm.alignment_subspace(DATASET, rank=8)

    print(f"device:               {device}")
    print(f"Citeseer test nodes:  {len(src)}")
    print(f"assigned expert:      {expert_id}")
    print(f"phi (token) shape:    {tuple(phi.shape)}   (expected [3327, 512])")
    print(f"alignment_subspace:   {tuple(basis.shape)}  (expected [512, 8])")
    print(f"per-pass Recall@20:   {[round(r, 4) for r in recalls]}")
    print(f"Citeseer Recall@20:   {mean_recall:.4f}   (expected ~{EXPECTED_RECALL})")

    ok = abs(mean_recall - EXPECTED_RECALL) <= TOL
    assert ok, f"recall {mean_recall:.4f} != {EXPECTED_RECALL} (+/-{TOL})"
    print("PASS: adapter faithful.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
