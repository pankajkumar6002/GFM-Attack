"""OFA cells for the decoder-Lipschitz collapse law (supplement fig:predobs).

Companion cell script for the OFA text carrier. OFA's zero-shot decoder is a cosine head in
the frozen SBERT text space: g(node) = L2norm(node) @ class_emb.t(), the same shape as ZeroG's
text-space cell in scripts/lipschitz_offline.py::zerog. For each OFA dataset this computes:

  frac_pred = margin / (L * rep_norm)
      rep      = the frozen node text embedding [768] the cosine head reads,
      L        = mean per-node spectral norm of dg/dnode at clean embeddings (autograd),
      margin   = clean top1-top2 logit gap on correctly classified test nodes,
      rep_norm = mean clean node-embedding L2 norm.
  collapse  = smallest rep-space budget frac (of mean rep norm) with ASR>=0.5 under a directed
              rep-space PGD on the cosine head (same measurement as the other carriers).

Fidelity caveat (same as ZeroG / the paper's OFA note): OFA's trained prompt-graph RGCN was
never run, so this uses the text-space cosine stand-in decoder. Phi (SBERT) is correct.

Runs in the gfm env (OFA loads there via the copied SBERT; verified). Writes
results/ofa_lipschitz_cells.json. Edits no .tex.
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "ofa_lipschitz_cells.json")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
FRACS = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
STEPS = 200
NSAMPLE = 200


def margin_of(logits, y):
    s, _ = logits.sort(dim=-1, descending=True)
    gap = s[:, 0] - s[:, 1]
    correct = logits.argmax(-1) == y
    if correct.any():
        gap = gap[correct]
    return gap.mean().item()


def sample_idx(n, k):
    g = torch.Generator().manual_seed(0)
    return torch.arange(n) if n <= k else torch.randperm(n, generator=g)[:k]


def spec_jac(f, x):
    J = torch.autograd.functional.jacobian(f, x, vectorize=True)
    return torch.linalg.matrix_norm(J, ord=2).item()


def proj_l2(delta, eps):
    n = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return delta * (eps / n).clamp(max=1.0)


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
    ds = gfm.load_dataset(dataset)
    node = gfm.phi(ds).to(DEV).detach()             # [N,768] already L2-normalized by OFA
    cls = gfm.class_node_text_embeddings(ds).to(DEV).detach()   # [C,768]
    y = gfm.labels(ds).to(DEV)
    tm = gfm.test_nodes(ds)
    tm = tm.to(DEV) if torch.is_tensor(tm) else torch.tensor(tm, device=DEV)
    if tm.dtype == torch.bool:
        idx_test = tm.nonzero().view(-1)
    else:
        idx_test = tm.long()
    node_te, y_te = node[idx_test], y[idx_test]

    def readout(r):
        return F.normalize(r, dim=-1) @ cls.t()

    with torch.no_grad():
        logits = readout(node_te)
    clean_acc = (logits.argmax(-1) == y_te).float().mean().item()
    rep_norm = node_te.norm(dim=-1).mean().item()
    marg = margin_of(logits, y_te)

    # L: mean per-node Jacobian spectral norm of the cosine head
    sel = sample_idx(node_te.shape[0], NSAMPLE)
    Ls = [spec_jac(lambda r: readout(r.unsqueeze(0)).squeeze(0), node_te[i].detach().clone())
          for i in sel]
    L = float(torch.tensor(Ls).mean())
    frac_pred = marg / (L * rep_norm)

    # collapse: rep-space PGD sweep
    asrs = []
    for fr in FRACS:
        eps = fr * rep_norm
        delta = torch.zeros_like(node_te, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.15)
        for _ in range(STEPS):
            opt.zero_grad()
            loss = -F.cross_entropy(readout(node_te + delta), y_te)
            loss.backward(); opt.step()
            with torch.no_grad():
                delta.data = proj_l2(delta.data, eps)
        with torch.no_grad():
            acc = (readout(node_te + delta.detach()).argmax(-1) == y_te).float().mean().item()
        asrs.append(round((clean_acc - acc) / max(clean_acc, 1e-9), 4))
    collapse = collapse_threshold(FRACS, asrs)

    return dict(label=f"OFA/{dataset}", model="OFA", dataset=dataset, is_gfm=True,
                L=round(L, 5), margin=round(marg, 4), rep_norm=round(rep_norm, 4),
                frac_pred=round(frac_pred, 4),
                collapse=(round(collapse, 4) if collapse is not None else None),
                clean_acc=round(clean_acc, 4), n_test=int(len(idx_test)),
                sweep=dict(fracs=FRACS, asr=asrs))


def main():
    from gfmattack.models.ofa_wrapper import OFAGFM
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["Cora", "Pubmed", "wikics", "arxiv"])
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    t0 = time.time()
    gfm = OFAGFM(device=DEV)
    print(f"[env] torch={torch.__version__} device={DEV}")
    cells = []
    for ds in args.datasets:
        try:
            c = one_cell(gfm, ds)
        except Exception as e:
            print(f"  [{ds}] FAILED: {type(e).__name__}: {e}")
            continue
        cells.append(c)
        print(f"  [OFA/{ds:8s}] L={c['L']:.4f} margin={c['margin']:.4f} "
              f"rep_norm={c['rep_norm']:.3f} -> frac_pred={c['frac_pred']:.4f}  "
              f"collapse={c['collapse']}  (clean {c['clean_acc']:.3f})")
    res = {"meta": {
        "purpose": "REAL OFA cells for the decoder-Lipschitz collapse law (fig:predobs). "
                   "Text-space cosine stand-in decoder (OFA trained RGCN not run; same caveat "
                   "as ZeroG and the paper's OFA note).",
        "frac_pred": "margin/(L*rep_norm), L = mean per-node cosine-head Jacobian spectral norm",
        "collapse": "smallest rep-space budget frac with ASR>=0.5 on the cosine head"},
        "cells": cells}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print(f"[done] wrote {args.out}  ({len(cells)} OFA cells, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
