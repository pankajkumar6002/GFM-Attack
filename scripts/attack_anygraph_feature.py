"""FEATURE attack on the REAL AnyGraph MoE (zero-shot link prediction).

AnyGraph's tokenizer is a JOINT SVD of BOTH channels:
  phi = TopoEncoder(trn_adj, Adj_Projector(asym_adj) + Feat_Projector(feats))
       = sum_{l=1..3} Abar^l @ LN( adj-SVD + feat-SVD ).
The prior work here only attacked the EDGE channel (Adj_Projector). This script
attacks the FEATURE channel: it perturbs the node feature matrix `feats` under an
L-inf budget to rotate the feature-SVD component of the token, WITHOUT touching a
single edge, then re-evaluates on AnyGraph's OWN pipeline (fresh joint SVD +
re-routing + the routed expert's link scores).

WHITE-BOX GRADIENT PATH (fixed-basis feature surrogate):
  The feature SVD projection is U_f diag(sqrt(s_f)) = feats @ V_f diag(1/sqrt(s_f)).
  We compute W = V_f diag(1/sqrt(s_f)) ONCE on the clean features and detach it, so
  feat_proj(feats) = flip(feats @ W) is a fixed LINEAR map -- exactly the fixed-basis
  surrogate used for the edge attack (svd_lowrank-backward on the real spectrum is
  unstable). Gradient flows: delta -> feats+delta -> feat_proj -> LN(adj_proj_detached
  + feat_proj) -> Abar smoothing (edges FIXED) -> routed expert MLP -> evasion loss.
  The adjacency SVD (adj_proj) and the smoothing operator Abar are held fixed (no edge
  edits). At EVAL the real pipeline re-runs the true joint SVD on the perturbed feats.

Budget: L-inf epsilon = budget-fraction of the clean feature scale (max |feats|).
Random baseline: uniform noise in the same L-inf ball. 2 seeds.

Run:  CUDA_VISIBLE_DEVICES=3 conda run -n gfm-hkuds python scripts/attack_anygraph_feature.py
"""
import argparse
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gfmattack.models.anygraph_wrapper import AnyGraphGFM
from gfmattack.eval.results import record

CKPT = os.path.join(ROOT, "third_party", "AnyGraph", "Models", "pretrain_link2.mod")
NOTES = os.path.join(ROOT, "third_party", "ANYGRAPH_REPRO.md")
DEV = os.environ.get("GFM_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
DATASETS = ["citeseer", "pubmed", "products_home"]  # link1 zero-shot, WITH feats
BUDGETS = [0.05, 0.10, 0.20]
SEEDS = [0, 1]
PGD_STEPS = 150
PGD_LR = 0.05
TOPK = 20


def dense_normalize_sym(A):
    deg = A.sum(-1)
    dinv = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
    return A * dinv.unsqueeze(1) * dinv.unsqueeze(0)


def recall_ndcg(scores, src_idx, tstLocs, topk=TOPK):
    top = torch.topk(scores, topk, dim=-1).indices.cpu().numpy()
    src_idx = src_idx.cpu().numpy()
    rec = ndcg = 0.0
    for i, s in enumerate(src_idx):
        tl = tstLocs[s]
        if not tl:
            continue
        tset = list(top[i])
        maxdcg = sum(1.0 / np.log2(l + 2) for l in range(min(len(tl), topk)))
        r = d = 0.0
        for v in tl:
            if v in tset:
                r += 1
                d += 1.0 / np.log2(tset.index(v) + 2)
        rec += r / len(tl)
        ndcg += d / maxdcg
    n = len(src_idx)
    return rec / n, ndcg / n


class FeatWhiteBox:
    """Fixed-basis differentiable FEATURE surrogate over the REAL AnyGraph forward."""

    def __init__(self, gfm, handler):
        from model import Adj_Projector

        self.gfm = gfm
        self.args = gfm.args
        self.h = handler
        self.latdim = self.args.latdim
        # raw symmetric 0/1 training adjacency (dense) -> fixed smoothing operator
        tm = handler.trn_mat.tocoo()
        N = tm.shape[0]
        A = np.zeros((N, N), dtype=np.float32)
        A[tm.row, tm.col] = 1.0
        A[tm.col, tm.row] = 1.0
        np.fill_diagonal(A, 0.0)
        self.N = N
        self.A0 = torch.tensor(A, device=DEV)
        self.Abar = dense_normalize_sym(self.A0).detach()
        # clean features [N, F]
        assert handler.feats is not None, "dataset has no features"
        self.feats = handler.feats.to(DEV).float().detach()
        self.F = self.feats.shape[1]
        self.feat_scale = float(self.feats.abs().max().item())
        # fixed adjacency-SVD projection (detached), the other joint-SVD channel
        with torch.no_grad():
            self.adj_p = Adj_Projector(handler.asym_adj.to(self.args.devices[0]))().to(DEV)
        # fixed-basis linear feature map W: feat_proj(feats) = flip(feats @ Wpad)
        self.Wpad = self._feature_map().detach()
        # evasion-loss test (src,pos) pairs
        self.src = gfm.test_nodes(handler).to(DEV)
        self.tstLocs = handler.tst_loader.dataset.tstLocs
        pairs = [(int(s), p) for s in self.src.cpu().numpy() for p in self.tstLocs[int(s)]]
        self.e_src = torch.tensor([a for a, _ in pairs], device=DEV).long()
        self.e_pos = torch.tensor([int(b) for _, b in pairs], device=DEV).long()

    def _feature_map(self):
        niter = getattr(self.args, "niter", 2)
        if self.latdim > self.N or self.latdim > self.F:
            q = min(self.N, self.F)
        else:
            q = self.latdim
        U, s, V = torch.svd_lowrank(self.feats, q=q, niter=niter)  # V:[F,q]
        W = V @ torch.diag(1.0 / torch.sqrt(s.clamp_min(1e-8)))     # [F,q]
        Wpad = torch.zeros(self.F, self.latdim, device=DEV)
        Wpad[:, :q] = W
        return Wpad

    def feat_proj(self, feats):
        return torch.flip(feats @ self.Wpad, dims=[-1])

    def tokens(self, feats):
        base = self.adj_p + self.feat_proj(feats)
        x0 = self.h.topo_encoder.layer_norm(base)
        e = torch.zeros_like(x0)
        cur = x0
        for _ in range(self.args.gnn_layer):
            cur = self.Abar @ cur
            e = e + cur
        return e

    def evasion_loss(self, feats, expert):
        emb = expert.trainable_nn(self.tokens(feats).to(self.args.devices[1]))
        neg = torch.randint(0, self.N, (self.e_pos.shape[0],), device=DEV)
        pos_s = (emb[self.e_src] * emb[self.e_pos]).sum(-1)
        neg_s = (emb[self.e_src] * emb[neg]).sum(-1)
        return (neg_s - pos_s).mean()  # maximize -> positives demoted


def pgd_feature(wb, expert, eps, steps=PGD_STEPS):
    delta = torch.zeros(wb.N, wb.F, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=PGD_LR * max(eps, 1e-6))
    for _ in range(steps):
        opt.zero_grad()
        loss = -wb.evasion_loss(wb.feats + delta, expert)
        loss.backward()
        opt.step()
        with torch.no_grad():
            delta.clamp_(-eps, eps)
    return delta.detach()


def random_feature(wb, eps, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.rand(wb.N, wb.F, generator=g, device=DEV) * 2 - 1) * eps


def rebuild_perturbed_feats(gfm, handler, wb, feats_pert):
    """Set perturbed feats, rebuild the JOINT SVD projectors through AnyGraph's OWN
    pipeline, and clear the router cache so the model RE-ROUTES. Returns restore()."""
    saved = (handler.feats, handler.projectors, dict(gfm._expert_cache))
    handler.feats = feats_pert.detach().cpu()
    handler.make_projectors()  # fresh joint SVD on perturbed feats (edges unchanged)
    gfm._expert_cache.clear()

    def restore():
        handler.feats, handler.projectors, cache = saved
        gfm._expert_cache.clear()
        gfm._expert_cache.update(cache)

    return restore


def eval_recall(gfm, handler, wb):
    scores = gfm.predict(handler, nodes=wb.src)
    return recall_ndcg(scores, wb.src, wb.tstLocs)


def run_dataset(gfm, name):
    handler = gfm.load_dataset(name)
    wb = FeatWhiteBox(gfm, handler)
    _, clean_eid = gfm.assigned_expert(handler)
    clean_rec, clean_ndcg = eval_recall(gfm, handler, wb)
    print(f"\n=== AnyGraph {name}: N={wb.N}, F={wb.F}, |E|={int(wb.A0.sum()//2)}, "
          f"feat_scale={wb.feat_scale:.4g}, clean expert e{clean_eid} ===")
    print(f"Clean Recall@20={clean_rec:.4f} NDCG@20={clean_ndcg:.4f}")
    expert = gfm.model.experts[clean_eid]

    rows = []
    for rate in BUDGETS:
        eps = rate * wb.feat_scale
        feat_recs, feat_eids, rand_recs, rand_eids = [], [], [], []
        for seed in SEEDS:
            torch.manual_seed(seed)
            # crafted L-inf feature attack
            delta = pgd_feature(wb, expert, eps)
            restore = rebuild_perturbed_feats(gfm, handler, wb, wb.feats + delta)
            _, aeid = gfm.assigned_expert(handler)
            arec, _ = eval_recall(gfm, handler, wb)
            restore()
            feat_recs.append(arec); feat_eids.append(aeid)
            # random L-inf baseline
            rdelta = random_feature(wb, eps, seed=seed)
            rrestore = rebuild_perturbed_feats(gfm, handler, wb, wb.feats + rdelta)
            _, reid = gfm.assigned_expert(handler)
            rrec, _ = eval_recall(gfm, handler, wb)
            rrestore()
            rand_recs.append(rrec); rand_eids.append(reid)
        fr, fs = float(np.mean(feat_recs)), float(np.std(feat_recs))
        rr, rs = float(np.mean(rand_recs)), float(np.std(rand_recs))
        f_asr = 1.0 - fr / clean_rec if clean_rec > 0 else 0.0
        r_asr = 1.0 - rr / clean_rec if clean_rec > 0 else 0.0
        print(f"[budget {rate:>4.0%} eps={eps:.4g}] feature: R@20 {clean_rec:.3f}->"
              f"{fr:.3f}+/-{fs:.3f} (ASR {f_asr:.3f}, e{clean_eid}->{feat_eids}) | "
              f"random: ->{rr:.3f}+/-{rs:.3f} (ASR {r_asr:.3f})")
        rows.append(dict(budget=rate, eps=eps, feat_rec=fr, feat_std=fs, feat_asr=f_asr,
                         feat_eids=feat_eids, rand_rec=rr, rand_std=rs, rand_asr=r_asr))
        for seed, arec in zip(SEEDS, feat_recs):
            record("evasion", dict(model="AnyGraph", dataset=name.capitalize(),
                                   attack="feature-linf-pgd", budget=rate, seed=seed,
                                   acc_clean=clean_rec, acc_attacked=arec,
                                   asr=1.0 - arec / clean_rec, metric="Recall@20",
                                   eps=eps, expert_clean=clean_eid))
        for seed, rrec in zip(SEEDS, rand_recs):
            record("evasion", dict(model="AnyGraph", dataset=name.capitalize(),
                                   attack="feature-random", budget=rate, seed=seed,
                                   acc_clean=clean_rec, acc_attacked=rrec,
                                   asr=1.0 - rrec / clean_rec, metric="Recall@20",
                                   eps=eps, expert_clean=clean_eid))
    return dict(name=name, N=wb.N, F=wb.F, E=int(wb.A0.sum() // 2),
                feat_scale=wb.feat_scale, clean_rec=clean_rec, clean_ndcg=clean_ndcg,
                clean_eid=clean_eid, rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    a = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(0)
    gfm = AnyGraphGFM(checkpoint=CKPT, device=DEV)
    results = [run_dataset(gfm, d) for d in a.datasets]
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    append_notes(results, time.time() - t0, peak)


def append_notes(results, secs, peak):
    L = ["\n\n## FEATURE attack (L-inf, joint-SVD feature channel) on the REAL model "
         "(2026-07-12)\n"]
    L.append(
        f"\nAttacks the FEATURE channel of AnyGraph's JOINT SVD tokenizer (Feat_Projector), "
        f"which the prior EDGE-attack runs never touched. Perturbs the node feature matrix "
        f"under an L-inf budget (eps = budget-fraction of the clean feature scale max|feats|) "
        f"WITHOUT editing any edge, using a fixed-basis linear feature surrogate "
        f"W=V_f diag(1/sqrt(s_f)) so feat_proj(feats)=flip(feats@W) is differentiable "
        f"(same fixed-basis rationale as the edge attack; the adj-SVD channel and the "
        f"smoothing operator Abar are held fixed, only features vary). Crafted feats are "
        f"re-evaluated on AnyGraph's OWN pipeline: the JOINT SVD is RE-RUN on the perturbed "
        f"feats and the model RE-ROUTES. REAL pretrain_link2, device {DEV}. Random L-inf "
        f"noise baseline at equal eps. Seeds {SEEDS} (mean +/- std). "
        f"Wall-clock {secs:.0f}s, peak GPU mem {peak:.2f} GB.\n")
    L.append("\n| Dataset | N | F | |E| | feat_scale | clean R@20 | clean expert |")
    L.append("\n|---------|---|---|-----|------------|------------|--------------|")
    for r in results:
        L.append(f"\n| {r['name']} | {r['N']} | {r['F']} | {r['E']} | "
                 f"{r['feat_scale']:.4g} | {r['clean_rec']:.3f} | e{r['clean_eid']} |")
    L.append("\n\nFeature (L-inf) vs random-feature, Recall@20 mean +/- std over 2 seeds:\n")
    L.append("\n| Dataset | Budget | eps | clean R@20 | feature R@20 | feature ASR | "
             "random R@20 | random ASR |")
    L.append("\n|---------|--------|-----|------------|--------------|-------------|"
             "-------------|------------|")
    for r in results:
        for row in r["rows"]:
            L.append(
                f"\n| {r['name']} | {row['budget']:.0%} | {row['eps']:.4g} | "
                f"{r['clean_rec']:.3f} | {row['feat_rec']:.3f}+/-{row['feat_std']:.3f} | "
                f"{row['feat_asr']:.3f} | {row['rand_rec']:.3f}+/-{row['rand_std']:.3f} | "
                f"{row['rand_asr']:.3f} |")
    L.append("\n")
    with open(NOTES, "a") as f:
        f.write("".join(L))
    print(f"\nAppended results to {NOTES}")


if __name__ == "__main__":
    main()
