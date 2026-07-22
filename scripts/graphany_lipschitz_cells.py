"""GraphAny cells for the decoder-Lipschitz collapse law (supplement fig:predobs).

Companion to scripts/gft_lipschitz_cells.py, for the GraphAny fusion carrier. For
each exported GraphAny bundle (scratch_graphany_<ds>.pt) this computes, identically to the
existing GraphAny cell in scripts/lipschitz_offline.py::graphany:

  frac_pred = margin / (L * rep_norm)
      rep      = the K*C channel-logit vector the fused decoder reads (y_pred flattened),
      g        = attention-weighted convex combination of channel logits (attention held
                 clean, so g is linear in rep and L<=1 by construction),
      L        = mean per-node spectral norm of dg/drep at clean test reps (autograd),
      margin   = clean top1-top2 fused-logit gap on correctly classified test nodes,
      rep_norm = mean clean channel-logit vector L2 norm.
  collapse  = smallest rep-space budget fraction (of mean rep norm) at which a directed
              rep-space PGD on the fused decoder drives ASR past 0.5 (matching the GraphAny
              rep-space sweep in results/repspace_manifold.json that set collapse=0.689 on
              Cora, and scripts/fragility2_gft.py::collapse_threshold).

Self-contained from the bundle tensors (base gfm env, no GraphAny repo). Reads
results/bundles/scratch_graphany_<ds>.pt, writes
results/graphany_lipschitz_cells.json. Edits no .tex.
"""
import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

torch.set_num_threads(min(8, os.cpu_count() or 1))
DEV = "cpu"  # GraphAny channel solve is CPU-only; the decode here is tiny anyway
BUNDLE_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "bundles")
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "graphany_lipschitz_cells.json")

STEPS = 200
FRACS = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
NSAMPLE = 200


def spec_jac(f, x):
    J = torch.autograd.functional.jacobian(f, x, vectorize=True)
    return torch.linalg.matrix_norm(J, ord=2).item()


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


def one_cell(dataset):
    b = torch.load(os.path.join(BUNDLE_DIR, f"scratch_graphany_{dataset}.pt"),
                   map_location="cpu", weights_only=False)
    y_pred = b["y_pred"].float()           # [n, K, C]
    dist = b["dist"].float()               # [n, 20]
    y = b["y"]
    n, K, C = y_pred.shape
    lin0_w, lin0_b = b["lin0_w"].float(), b["lin0_b"].float()
    bn_rm, bn_rv, bn_w, bn_b, bn_eps = (b["bn0_rm"].float(), b["bn0_rv"].float(),
                                        b["bn0_w"].float(), b["bn0_b"].float(), b["bn0_eps"])
    lin1_w, lin1_b = b["lin1_w"].float(), b["lin1_b"].float()
    temp = b["att_temperature"]

    def mlp(x):
        h = F.linear(x, lin0_w, lin0_b)
        h = (h - bn_rm) / torch.sqrt(bn_rv + bn_eps) * bn_w + bn_b
        h = F.relu(h)
        return F.linear(h, lin1_w, lin1_b)

    att = torch.softmax(mlp(dist) / temp, dim=-1)   # [n, K], held clean
    fused = (att.unsqueeze(-1) * y_pred).sum(1)      # [n, C]
    rep = y_pred.reshape(n, K * C)                   # channel-logit carrier
    rep_norm = rep.norm(dim=-1).mean().item()
    marg = margin_of(fused, y)
    clean_acc = (fused.argmax(-1) == y).float().mean().item()

    # ---- L: mean per-node spectral norm of the fused-decoder Jacobian dg/drep ----
    idx = sample_idx(n, NSAMPLE)
    Ls = []
    for i in idx:
        a = att[i].detach()
        def g(s, a=a):
            return (a.unsqueeze(-1) * s.reshape(K, C)).sum(0)
        Ls.append(spec_jac(g, rep[i].detach().clone()))
    L = float(torch.tensor(Ls).mean())
    frac_pred = marg / (L * rep_norm)

    # ---- measured collapse: rep-space PGD sweep on the fused decoder (att held clean) ----
    def decode_rep(r):
        return (att.unsqueeze(-1) * r.reshape(-1, K, C)).sum(1)

    asrs = []
    for fr in FRACS:
        eps = fr * rep_norm
        delta = torch.zeros_like(rep, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.1)
        for _ in range(STEPS):
            opt.zero_grad()
            loss = -F.cross_entropy(decode_rep(rep + delta), y)
            loss.backward(); opt.step()
            with torch.no_grad():
                delta.data = proj_l2(delta.data, eps)
        with torch.no_grad():
            acc = (decode_rep(rep + delta.detach()).argmax(-1) == y).float().mean().item()
        asrs.append(round((clean_acc - acc) / max(clean_acc, 1e-9), 4))
    collapse = collapse_threshold(FRACS, asrs)

    return dict(label=f"GraphAny/{dataset}", model="GraphAny", dataset=dataset, is_gfm=True,
                L=round(L, 5), margin=round(marg, 4), rep_norm=round(rep_norm, 4),
                frac_pred=round(frac_pred, 4),
                collapse=(round(collapse, 4) if collapse is not None else None),
                clean_acc=round(clean_acc, 4), n_test=int(n),
                sweep=dict(fracs=FRACS, asr=asrs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cora", "citeseer", "pubmed", "wkcs"])
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    t0 = time.time()
    print(f"[env] torch={torch.__version__} device={DEV}")
    cells = []
    for ds in args.datasets:
        p = os.path.join(BUNDLE_DIR, f"scratch_graphany_{ds}.pt")
        if not os.path.exists(p):
            print(f"  [{ds}] bundle missing, skipping"); continue
        c = one_cell(ds)
        cells.append(c)
        print(f"  [GraphAny/{ds:9s}] L={c['L']:.4f} margin={c['margin']:.4f} "
              f"rep_norm={c['rep_norm']:.3f} -> frac_pred={c['frac_pred']:.4f}  "
              f"collapse={c['collapse']}  (clean {c['clean_acc']:.3f})")
    res = {"meta": {
        "purpose": "REAL GraphAny cells for the decoder-Lipschitz collapse law (fig:predobs).",
        "frac_pred": "margin / (L * rep_norm), L = mean per-node fused-decoder Jacobian "
                     "spectral norm (matches scripts/lipschitz_offline.py::graphany)",
        "collapse": "smallest rep-space budget frac (of mean rep norm) with ASR>=0.5 on the "
                    "fused decoder (matches the GraphAny sweep in results/repspace_manifold.json)"},
        "cells": cells}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print(f"[done] wrote {args.out}  ({len(cells)} GraphAny cells, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
