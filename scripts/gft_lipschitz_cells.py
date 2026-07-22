"""Add REAL GFT cells to the decoder-Lipschitz collapse law (supplement fig:predobs).

The supplement's structural flip-budget law frac_pred = margin / (L * ||S||) is fit on 11
cells of which only two are graph foundation models (OpenGraph/cora, GraphAny/cora); the
other nine are plain GNNs. Reviewers flag the thin GFM support. This script adds GFT cells
across datasets, each with BOTH quantities the law needs, computed identically to the
existing cells:

  frac_pred = margin / (L * rep_norm)
      L        = mean per-node spectral norm of the decoder Jacobian dg/dz at clean test
                 reps (autograd, matching scripts/lipschitz_offline.py::gft/spec_jac),
      margin   = clean top1-top2 logit gap on correctly classified test nodes,
      rep_norm = mean clean test z L2 norm.
  collapse  = smallest rep-space budget fraction (of the mean rep norm) at which a directed
              rep-space PGD on the real decoder drives ASR past 0.5 (matching
              scripts/fragility2_gft.py::collapse_threshold; the same measurement that gave
              GraphAny collapse=0.689 in results/repspace_manifold.json).

Both use the faithful z-only GFT decoder validated bit-for-bit in scripts/export_gft_cora.py,
so no GFT repo is needed here. Reads results/bundles/scratch_gft_<ds>.pt, writes
results/gft_lipschitz_cells.json. Edits no .tex.
"""
import argparse
import json
import os
import statistics as st
import sys
import time

import torch
import torch.nn.functional as F

torch.set_num_threads(min(8, os.cpu_count() or 1))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BUNDLE_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "bundles")
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "gft_lipschitz_cells.json")

STEPS = 200
FRACS = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
NSAMPLE = 200


# ------------------------------------------------- faithful z-only GFT decoder (from export)
class GFTDecoder:
    def __init__(self, b):
        self.pin_w = b["project_in_w"].to(DEV); self.pin_b = b["project_in_b"].to(DEV)
        self.embed = b["embed"].to(DEV)                       # [H,K,768]
        self.dec_w = b["decoder_w"].to(DEV); self.dec_b = b["decoder_b"].to(DEV)
        self.proto = b["proto_emb"].to(DEV)                   # [C,H,768]
        self.t = float(b["trade_off"]); self.H = int(b["num_heads"]); self.C = int(b["num_classes"])

    def head_sims(self, z):
        x = F.linear(z, self.pin_w, self.pin_b).reshape(z.shape[0], self.H, -1)
        x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return torch.einsum('n h d, h c d -> n h c', x, self.embed)

    def _lin_from_codes(self, codes):
        lin = F.linear(codes.reshape(codes.shape[0], -1), self.dec_w, self.dec_b)
        return lin.reshape(-1, self.H, self.C).mean(1)

    def _proto_logits(self, z):
        zq = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        pe = self.proto / self.proto.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        logits = 0
        for h in range(self.H):
            logits = logits + (2 * (zq @ pe[:, h, :].t()) - 2)
        return logits / self.H

    def decode_hard(self, z):
        sims = self.head_sims(z); idx = sims.argmax(-1)
        codes = torch.stack([self.embed[h][idx[:, h]] for h in range(self.H)], dim=1)
        lin = self._lin_from_codes(codes).softmax(-1)
        proto = self._proto_logits(z).softmax(-1)
        return (1 - self.t) * proto + self.t * lin

    def logits_for_L(self, z):
        """The differentiable dominant prototype head, the reader whose Jacobian sets L
        (matches scripts/lipschitz_offline.py::gft, which takes L of proto_logits)."""
        return self._proto_logits(z)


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


def repspace_attack(dec, z0, y, eps, seed=0):
    torch.manual_seed(seed)
    z0 = z0.to(DEV); y = y.to(DEV)
    delta = torch.zeros_like(z0, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.1)
    for _ in range(STEPS):
        opt.zero_grad()
        loss = -F.cross_entropy(dec.logits_for_L(z0 + delta), y)  # differentiable head
        loss.backward(); opt.step()
        with torch.no_grad():
            delta.data = proj_l2(delta.data, eps)
    with torch.no_grad():
        return (dec.decode_hard(z0 + delta.detach()).argmax(-1) == y).float().mean().item()


def one_cell(dataset):
    path = os.path.join(BUNDLE_DIR, f"scratch_gft_{dataset}.pt")
    b = torch.load(path, map_location="cpu", weights_only=False)
    dec = GFTDecoder(b)
    z = b["z"].float().to(DEV); y = b["y"].to(DEV); tm = b["test_mask"].bool()
    z_te, y_te = z[tm], y[tm]
    with torch.no_grad():
        logits = dec.logits_for_L(z_te)
    rep_norm = z_te.norm(dim=-1).mean().item()
    marg = margin_of(logits, y_te)
    clean_acc = (dec.decode_hard(z_te).argmax(-1) == y_te).float().mean().item()

    # ---- L = mean per-node spectral norm of the decoder Jacobian ----
    idx = sample_idx(z_te.shape[0], NSAMPLE)
    Ls = [spec_jac(dec.logits_for_L, z_te[i].detach().clone()) for i in idx]
    L = float(torch.tensor(Ls).mean())
    frac_pred = marg / (L * rep_norm)

    # ---- measured collapse: rep-space PGD sweep, smallest frac with ASR>=0.5 ----
    clean = clean_acc
    asrs = []
    for f in FRACS:
        acc = repspace_attack(dec, z_te, y_te, f * rep_norm)
        asrs.append(round((clean - acc) / max(clean, 1e-9), 4))
    collapse = collapse_threshold(FRACS, asrs)

    return dict(label=f"GFT/{dataset}", model="GFT", dataset=dataset, is_gfm=True,
                L=round(L, 5), margin=round(marg, 4), rep_norm=round(rep_norm, 4),
                frac_pred=round(frac_pred, 4),
                collapse=(round(collapse, 4) if collapse is not None else None),
                clean_acc=round(clean_acc, 4), n_test=int(tm.sum()),
                sweep=dict(fracs=FRACS, asr=asrs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cora", "pubmed", "wikics", "arxiv"])
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    t0 = time.time()
    print(f"[env] torch={torch.__version__} device={DEV}")
    cells = []
    for ds in args.datasets:
        p = os.path.join(BUNDLE_DIR, f"scratch_gft_{ds}.pt")
        if not os.path.exists(p):
            print(f"  [{ds}] bundle missing ({p}), skipping")
            continue
        c = one_cell(ds)
        cells.append(c)
        print(f"  [GFT/{ds:7s}] L={c['L']:.4f} margin={c['margin']:.4f} "
              f"rep_norm={c['rep_norm']:.3f} -> frac_pred={c['frac_pred']:.4f}  "
              f"collapse={c['collapse']}  (clean {c['clean_acc']:.3f})")
    res = {"meta": {
        "purpose": "REAL GFT cells for the decoder-Lipschitz collapse law (fig:predobs), to "
                   "grow the GFM count beyond the two cells (OpenGraph/cora, GraphAny/cora).",
        "frac_pred": "margin / (L * rep_norm), L = mean per-node decoder-Jacobian spectral "
                     "norm (matches scripts/lipschitz_offline.py::gft)",
        "collapse": "smallest rep-space budget frac (of mean rep norm) with ASR>=0.5 on the "
                    "real decoder (matches scripts/fragility2_gft.py::collapse_threshold)"},
        "cells": cells}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print(f"[done] wrote {args.out}  ({len(cells)} GFT cells, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
