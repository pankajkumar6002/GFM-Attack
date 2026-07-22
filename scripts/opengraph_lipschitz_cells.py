"""OpenGraph cells for the decoder-Lipschitz collapse law (supplement fig:predobs).

Companion to the GFT and GraphAny cell scripts, for the OpenGraph spectral-token carrier.
For each dataset OpenGraph ships (cora, citeseer) this computes, identically to the existing
OpenGraph cell in scripts/lipschitz_hkuds.py::opengraph and the rep-space sweep in
scripts/attack_opengraph_repspace.py:

  frac_pred = margin / (L * rep_norm)
      rep      = the per-node spectral token [1024] the GraphTransformer decoder reads,
      L        = mean per-node spectral norm of the decoder Jacobian dg/dtoken at clean
                 tokens (autograd, matches lipschitz_hkuds.opengraph),
      margin   = clean top1-top2 logit gap on correctly classified test nodes,
      rep_norm = mean clean token L2 norm.
  collapse  = smallest rep-space budget frac (of mean rep norm) with ASR>=0.5 under the
              per-node token PGD in attack_opengraph_repspace.craft.

Runs in the gfm env (OpenGraph loads there; verified). Needs third_party/OpenGraph with the
staged checkpoint. Writes results/opengraph_lipschitz_cells.json. Edits no .tex.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (REPO, os.path.join(REPO, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "opengraph_lipschitz_cells.json")
FRACS = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
NSAMPLE = 120
ANCHOR_PASSES = 3


def margin_of(logits, y):
    s, _ = logits.sort(dim=-1, descending=True)
    gap = s[:, 0] - s[:, 1]
    correct = logits.argmax(-1) == y
    if correct.any():
        gap = gap[correct]
    return gap.mean().item()


def collapse_threshold(fracs, asrs, thr=0.5):
    prev_f, prev_a = 0.0, 0.0
    for f, a in zip(fracs, asrs):
        if a >= thr:
            if a == prev_a:
                return f
            return round(prev_f + (f - prev_f) * (thr - prev_a) / (a - prev_a), 4)
        prev_f, prev_a = f, a
    return None


def one_cell(gfm, dataset):
    from attack_opengraph_repspace import clean_topo, eval_acc, craft
    handler = gfm._resolve(dataset)
    C = gfm.args.class_num
    test_idx = gfm.test_nodes(dataset)
    y = gfm.labels(dataset, nodes=test_idx)
    topo0 = clean_topo(gfm, handler).detach()
    rep_norm = topo0[test_idx].norm(dim=-1).mean().item()
    clean_acc = eval_acc(gfm, topo0, test_idx, y, C)

    gt = gfm.model.graphTransformer
    gt.eval()
    torch.manual_seed(0)
    with torch.no_grad():
        final = gt(topo0)
        clean_logits = final[test_idx] @ final[-C:].T
    marg = margin_of(clean_logits, y)

    # ---- L: mean per-node decoder-Jacobian spectral norm at clean tokens ----
    g = torch.Generator().manual_seed(0)
    sel = test_idx[torch.randperm(len(test_idx), generator=g)[:NSAMPLE]]

    def logits_row(vi, node):
        topo = topo0.clone()
        topo[node] = vi
        final = gt(topo)
        return final[node] @ final[-C:].T

    Ls = []
    for node in sel:
        node = int(node)
        per_pass = []
        for p in range(ANCHOR_PASSES):
            torch.manual_seed(100 + p)
            v = topo0[node].detach().clone()
            J = torch.autograd.functional.jacobian(
                lambda vi: logits_row(vi, node), v, vectorize=True)
            per_pass.append(torch.linalg.matrix_norm(J.float(), ord=2).item())
        Ls.append(float(np.mean(per_pass)))
    L = float(np.mean(Ls))
    frac_pred = marg / (L * rep_norm)

    # ---- measured collapse: per-node token PGD sweep ----
    asrs = []
    for fr in FRACS:
        eps = fr * rep_norm
        delta = craft(gfm, topo0, test_idx, y, C, eps, seed=0)
        topo = topo0.clone()
        topo[test_idx] = topo0[test_idx] + delta
        a = eval_acc(gfm, topo, test_idx, y, C)
        asrs.append(round((clean_acc - a) / max(clean_acc, 1e-9), 4))
    collapse = collapse_threshold(FRACS, asrs)

    return dict(label=f"OpenGraph/{dataset}", model="OpenGraph", dataset=dataset, is_gfm=True,
                L=round(L, 5), margin=round(marg, 4), rep_norm=round(rep_norm, 4),
                frac_pred=round(frac_pred, 4),
                collapse=(round(collapse, 4) if collapse is not None else None),
                clean_acc=round(clean_acc, 4), n_test=int(len(test_idx)),
                sweep=dict(fracs=FRACS, asr=asrs))


def main():
    from gfmattack.models.opengraph_wrapper import OpenGraphGFM
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cora", "citeseer"])
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    t0 = time.time()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    CKPT = os.path.join(REPO, "third_party", "OpenGraph", "Models", "pretrn_gen1.mod")
    gfm = OpenGraphGFM(checkpoint=CKPT, device=dev)
    print(f"[env] torch={torch.__version__} device={dev}")
    cells = []
    for ds in args.datasets:
        try:
            c = one_cell(gfm, ds)
        except Exception as e:
            print(f"  [{ds}] FAILED: {type(e).__name__}: {e}")
            continue
        cells.append(c)
        print(f"  [OpenGraph/{ds:9s}] L={c['L']:.4f} margin={c['margin']:.4f} "
              f"rep_norm={c['rep_norm']:.3f} -> frac_pred={c['frac_pred']:.4f}  "
              f"collapse={c['collapse']}  (clean {c['clean_acc']:.3f})")
    res = {"meta": {
        "purpose": "REAL OpenGraph cells for the decoder-Lipschitz collapse law (fig:predobs).",
        "frac_pred": "margin/(L*rep_norm), L = mean per-node GraphTransformer-decoder Jacobian "
                     "spectral norm (matches scripts/lipschitz_hkuds.py::opengraph)",
        "collapse": "smallest rep-space token-budget frac with ASR>=0.5 "
                    "(scripts/attack_opengraph_repspace.py::craft)"},
        "cells": cells}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print(f"[done] wrote {args.out}  ({len(cells)} OpenGraph cells, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
