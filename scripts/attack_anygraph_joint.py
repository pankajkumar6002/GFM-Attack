"""JOINT edge+feature attack on the REAL AnyGraph MoE (zero-shot link prediction).

AnyGraph's tokenizer is a JOINT SVD of BOTH input channels:
  phi = TopoEncoder(trn_adj, Adj_Projector(asym_adj) + Feat_Projector(feats))
       = sum_{l=1..3} Abar(A)^l @ LN( adj-SVD(A) + feat-SVD(feats) ).
The edge attack (attack_anygraph.py) perturbs only A; the feature attack
(attack_anygraph_feature.py) perturbs only feats. This script optimizes BOTH at
once toward the same evasion loss ("strongest realizable input attack" ablation),
then re-evaluates on AnyGraph's OWN pipeline (fresh joint SVD + re-routing).

Fixed-basis surrogate (identical rationale to the single-lever scripts, since
svd_lowrank-backward on the real spectrum is unstable):
  * edge lever: gradient flows through the smoothing operator Abar(A) (adj-SVD
    basis adj_p detached);
  * feature lever: gradient flows through feat_proj(feats)=flip(feats@W) with the
    fixed linear map W=V_f diag(1/sqrt(s_f)) detached.
At EVAL the real pipeline re-runs the TRUE joint SVD on the perturbed (A, feats).

Budgets: edges = fraction of |E| flips; features = L-inf eps = same fraction of
the clean feature scale. Single levers run at their own full budget; the joint
runs BOTH channels each at that same budget (so "joint > best single" == the two
channels are complementary, not redundant, on top of the best single channel).

Run:  CUDA_VISIBLE_DEVICES=2 conda run -n gfm-hkuds python scripts/attack_anygraph_joint.py
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gfmattack.models.anygraph_wrapper import AnyGraphGFM
from gfmattack.attacks.budget import apply_flips, edge_budget, project_topk_edges

CKPT = os.path.join(ROOT, "third_party", "AnyGraph", "Models", "pretrain_link2.mod")
OUT = os.path.join(ROOT, "results", "combined_extra.json")
DEV = os.environ.get("GFM_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
DATASETS = ["cora", "citeseer", "pubmed"]
RATES = [0.10, 0.20]
SEEDS = [0, 1]
PGD_STEPS = 150
EDGE_LR = 0.1
FEAT_LR = 0.05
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


class JointWhiteBox:
    """Fixed-basis differentiable surrogate over BOTH AnyGraph input channels."""

    def __init__(self, gfm, handler):
        from model import Adj_Projector

        self.gfm = gfm
        self.args = gfm.args
        self.h = handler
        tm = handler.trn_mat.tocoo()
        N = tm.shape[0]
        A = np.zeros((N, N), dtype=np.float32)
        A[tm.row, tm.col] = 1.0
        A[tm.col, tm.row] = 1.0
        np.fill_diagonal(A, 0.0)
        self.N = N
        self.A0 = torch.tensor(A, device=DEV)
        self.n_edges = int(self.A0.sum().item() // 2)
        self.tri = torch.triu(torch.ones(N, N, device=DEV), 1).bool()
        assert handler.feats is not None, "dataset has no features"
        self.feats = handler.feats.to(DEV).float().detach()
        self.F = self.feats.shape[1]
        self.feat_scale = float(self.feats.abs().max().item())
        self.latdim = self.args.latdim
        # fixed adjacency-SVD basis (detached) -- the OTHER channel for the edge lever
        with torch.no_grad():
            self.adj_p = Adj_Projector(handler.asym_adj.to(self.args.devices[0]))().to(DEV)
        # fixed linear feature map W: feat_proj(feats)=flip(feats@Wpad)
        self.Wpad = self._feature_map().detach()
        self.src = gfm.test_nodes(handler).to(DEV)
        self.tstLocs = handler.tst_loader.dataset.tstLocs
        pairs = [(int(s), p) for s in self.src.cpu().numpy() for p in self.tstLocs[int(s)]]
        self.e_src = torch.tensor([a for a, _ in pairs], device=DEV).long()
        self.e_pos = torch.tensor([int(b) for _, b in pairs], device=DEV).long()

    def _feature_map(self):
        niter = getattr(self.args, "niter", 2)
        q = min(self.N, self.F) if (self.latdim > self.N or self.latdim > self.F) else self.latdim
        U, s, V = torch.svd_lowrank(self.feats, q=q, niter=niter)
        W = V @ torch.diag(1.0 / torch.sqrt(s.clamp_min(1e-8)))
        Wpad = torch.zeros(self.F, self.latdim, device=DEV)
        Wpad[:, :q] = W
        return Wpad

    def feat_proj(self, feats):
        return torch.flip(feats @ self.Wpad, dims=[-1])

    def tokens(self, A, feats):
        Abar = dense_normalize_sym(A)
        base = self.adj_p + self.feat_proj(feats)
        x0 = self.h.topo_encoder.layer_norm(base)
        e = torch.zeros_like(x0)
        cur = x0
        for _ in range(self.args.gnn_layer):
            cur = Abar @ cur
            e = e + cur
        return e

    def evasion_loss(self, A, feats, expert):
        emb = expert.trainable_nn(self.tokens(A, feats).to(self.args.devices[1]))
        neg = torch.randint(0, self.N, (self.e_pos.shape[0],), device=DEV)
        pos_s = (emb[self.e_src] * emb[self.e_pos]).sum(-1)
        neg_s = (emb[self.e_src] * emb[neg]).sum(-1)
        return (neg_s - pos_s).mean()  # maximize -> positives demoted


def pgd_joint(wb, expert, rate, eps, steps=PGD_STEPS, seed=0):
    """Optimize edge logits theta and feature delta jointly. eps<=0 or rate<=0
    disables that channel (recovers a single-lever attack)."""
    torch.manual_seed(seed)
    use_edge = rate > 0
    use_feat = eps > 0
    theta = torch.full((wb.N, wb.N), -3.0, device=DEV, requires_grad=use_edge)
    delta = torch.zeros(wb.N, wb.F, device=DEV, requires_grad=use_feat)
    params = []
    if use_edge:
        params.append({"params": [theta], "lr": EDGE_LR})
    if use_feat:
        params.append({"params": [delta], "lr": FEAT_LR * max(eps, 1e-6)})
    opt = torch.optim.Adam(params)
    for _ in range(steps):
        opt.zero_grad()
        if use_edge:
            soft = torch.sigmoid(theta) * wb.tri
            soft = soft + soft.transpose(0, 1)
            A = apply_flips(wb.A0, soft)
        else:
            A = wb.A0
        feats = wb.feats + delta if use_feat else wb.feats
        loss = -wb.evasion_loss(A, feats, expert)
        loss.backward()
        opt.step()
        if use_feat:
            with torch.no_grad():
                delta.clamp_(-eps, eps)
    with torch.no_grad():
        if use_edge:
            budget = edge_budget(wb.n_edges, rate)
            flip = project_topk_edges(torch.sigmoid(theta) * wb.tri, budget, wb.tri)
        else:
            flip = torch.zeros(wb.N, wb.N, device=DEV)
        fdelta = delta.detach() if use_feat else torch.zeros(wb.N, wb.F, device=DEV)
    return flip, fdelta


def rebuild(gfm, handler, wb, flip, fdelta):
    """Apply hard edge flips + feature delta, rebuild the JOINT SVD via AnyGraph's
    OWN pipeline, clear the router cache (re-route). Returns restore()."""
    saved = (handler.trn_input_adj, handler.asym_adj, handler.projectors,
             handler.feats, handler.tst_loader.dataset.csrmat, dict(gfm._expert_cache))
    if flip.abs().sum() > 0:
        A_pert = apply_flips(wb.A0, flip).cpu().numpy().astype(np.float32)
        coo = sp.coo_matrix(np.triu(A_pert, 1))
        trn_input_adj = handler.make_torch_adj(coo)
        handler.trn_input_adj = trn_input_adj
        handler.asym_adj = trn_input_adj
        handler.tst_loader.dataset.csrmat = (coo.tocsr() != 0) * 1.0
    if fdelta.abs().sum() > 0:
        handler.feats = (wb.feats + fdelta).detach().cpu()
    handler.make_projectors()
    gfm._expert_cache.clear()

    def restore():
        (handler.trn_input_adj, handler.asym_adj, handler.projectors,
         handler.feats, handler.tst_loader.dataset.csrmat, cache) = saved
        gfm._expert_cache.clear()
        gfm._expert_cache.update(cache)

    return restore


def eval_recall(gfm, handler, wb):
    scores = gfm.predict(handler, nodes=wb.src)
    return recall_ndcg(scores, wb.src, wb.tstLocs)


def run_dataset(gfm, name):
    handler = gfm.load_dataset(name)
    wb = JointWhiteBox(gfm, handler)
    _, clean_eid = gfm.assigned_expert(handler)
    clean_rec, clean_ndcg = eval_recall(gfm, handler, wb)
    expert = gfm.model.experts[clean_eid]
    print(f"\n=== AnyGraph {name}: N={wb.N} F={wb.F} |E|={wb.n_edges} "
          f"feat_scale={wb.feat_scale:.4g} expert e{clean_eid} clean R@20={clean_rec:.4f} ===")

    rows = []
    for rate in RATES:
        eps = rate * wb.feat_scale
        for lever, r_e, r_f in [("edge", rate, 0.0), ("feature", 0.0, eps),
                                ("joint", rate, eps)]:
            recs = []
            for seed in (SEEDS if lever != "edge" else [0]):
                flip, fdelta = pgd_joint(wb, expert, r_e, r_f, seed=seed)
                restore = rebuild(gfm, handler, wb, flip, fdelta)
                rec, _ = eval_recall(gfm, handler, wb)
                restore()
                recs.append(rec)
                nflip = int(flip[wb.tri].sum().item())
            rec_m = float(np.mean(recs))
            asr = 1.0 - rec_m / clean_rec if clean_rec > 0 else 0.0
            print(f"  [rate {rate:.0%}] {lever:8s} flips={nflip:<5d} "
                  f"R@20 {clean_rec:.3f}->{rec_m:.3f}  ASR {asr:.3f}")
            rows.append(dict(dataset=name.capitalize(), rate=rate, lever=lever,
                             clean=clean_rec, attacked=rec_m, asr=asr,
                             flips=nflip, eps=eps if r_f > 0 else 0.0,
                             seeds=len(recs)))
    return dict(name=name.capitalize(), N=wb.N, F=wb.F, E=wb.n_edges,
                clean=clean_rec, clean_eid=clean_eid, rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    a = ap.parse_args()
    t0 = time.time()
    gfm = AnyGraphGFM(checkpoint=CKPT, device=DEV)
    results = [run_dataset(gfm, d) for d in a.datasets]
    payload = {"AnyGraph": results, "wall_s": time.time() - t0}
    merge_out({"anygraph_joint": payload})
    print(f"\nWrote AnyGraph joint results to {OUT} ({time.time()-t0:.0f}s)")


def merge_out(update):
    data = {}
    if os.path.exists(OUT):
        try:
            data = json.load(open(OUT))
        except Exception:
            data = {}
    data.update(update)
    json.dump(data, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
