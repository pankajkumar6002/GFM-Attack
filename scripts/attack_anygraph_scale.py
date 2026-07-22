"""Spectral SVD-tokenizer attacks on the REAL AnyGraph MoE model (Citeseer, link pred).

AnyGraph builds a content-invariant node token phi = TopoEncoder(trn_adj,
Adj_Projector(asym_adj) + Feat_Projector(feats)) = sum_{l=1..3} Abar^l @
LN(U*sqrt(S)+V*sqrt(S) [adj] + feat-SVD), routes the dataset to ONE of 8 experts, and
predicts links with that expert (MLP). Two attacks, both on the REAL model:

  1. EDGE attack on zero-shot link prediction (Recall@20 / NDCG@20). Fixed-basis
     surrogate (both SVD projectors detached; gradient flows through the smoothing
     operator Abar and the assigned expert's MLP), same rationale as OpenGraph:
     svd_lowrank-backward on the real spectrum is unstable. Crafted flips are re-
     evaluated on AnyGraph's OWN pipeline (perturbed graph re-projected: fresh SVD +
     re-normalized adjacency + re-routing), compared to random flips at equal budget.

  2. MoE MIS-ROUTING. (a) Cost of routing: Recall@20 under EACH of the 8 experts forced,
     to quantify how much the routing decision matters. (b) Does a small edge
     perturbation flip AnyGraph's assigned_expert to a different expert, and does that
     degrade Recall? Includes a TARGETED router attack that maximizes the routing-score
     margin of a wrong expert over the clean one.

Plus align-then-ablate (rank-8 token subspace, decode = assigned expert scoring).
Honest: every number is the real model; random baselines at equal budget; negatives noted.

Run:  conda activate gfm-hkuds && python scripts/attack_anygraph.py
"""
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gfmattack.models.anygraph_wrapper import AnyGraphGFM
from gfmattack.attacks.budget import apply_flips, edge_budget, project_topk_edges
from gfmattack.causal.subspace import project_out, random_subspace
from gfmattack.eval.results import record

CKPT = os.path.join(ROOT, "third_party", "AnyGraph", "Models", "pretrain_link2.mod")
NOTES = os.path.join(ROOT, "third_party", "ANYGRAPH_REPRO.md")
DEV = "cuda" if torch.cuda.is_available() else "cpu"  # CUDA_VISIBLE_DEVICES=2 -> physical GPU 2
DATASET = "pubmed"           # link1 group -> genuinely zero-shot for pretrain_link2
DS_LABEL = "PubMed"
BUDGETS = [0.05, 0.10, 0.20]
PGD_STEPS = 120
PGD_LR = 0.1
RANK = 8
TOPK = 20


def dense_normalize_sym(A):
    deg = A.sum(-1)
    dinv = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
    return A * dinv.unsqueeze(1) * dinv.unsqueeze(0)


def _mask_tensor(csrmat, wb):
    """Additive -1e8 training-edge mask over [src, N] candidates (clean graph)."""
    sub = csrmat[wb.src.cpu().numpy()].tocoo()
    m = torch.zeros(len(wb.src), wb.N, device=DEV)
    r = torch.as_tensor(sub.row, device=DEV).long()
    c = torch.as_tensor(sub.col, device=DEV).long()
    m[r, c] = -1e8
    return m


def recall_ndcg(scores, src_idx, tstLocs, topk=TOPK):
    """Replicate AnyGraph.calc_recall_ndcg on a [n_src, cand] score matrix."""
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


class WhiteBox:
    """Fixed-basis differentiable surrogate over the REAL AnyGraph forward."""

    def __init__(self, gfm, handler):
        from model import Adj_Projector, Feat_Projector

        self.gfm = gfm
        self.args = gfm.args
        self.h = handler
        # raw symmetric 0/1 training adjacency (dense) for edge flips
        tm = handler.trn_mat.tocoo()
        N = tm.shape[0]
        A = np.zeros((N, N), dtype=np.float32)
        A[tm.row, tm.col] = 1.0
        A[tm.col, tm.row] = 1.0
        np.fill_diagonal(A, 0.0)
        self.N = N
        self.A0 = torch.tensor(A, device=DEV)
        self.n_edges = int(self.A0.sum().item() // 2)
        # fixed basis x0 = LN(adj_proj + feat_proj)  (both SVD projectors detached)
        with torch.no_grad():
            adj_p = Adj_Projector(handler.asym_adj.to(self.args.devices[0]))()
            feat_p = Feat_Projector(handler.feats.to(self.args.devices[0]))()
            base = (adj_p + feat_p).to(DEV)
            self.x0 = handler.topo_encoder.layer_norm(base).detach()
        self.tri = torch.triu(torch.ones(N, N, device=DEV), 1).bool()
        self.src = gfm.test_nodes(handler).to(DEV)
        self.tstLocs = handler.tst_loader.dataset.tstLocs
        # test (src,pos) pairs for the evasion loss
        pairs = [(int(s), p) for s in self.src.cpu().numpy() for p in self.tstLocs[int(s)]]
        self.e_src = torch.tensor([a for a, _ in pairs], device=DEV).long()
        self.e_pos = torch.tensor([int(b) for _, b in pairs], device=DEV).long()

    def tokens(self, A):
        Abar = dense_normalize_sym(A)
        e = torch.zeros_like(self.x0)
        cur = self.x0
        for _ in range(self.args.gnn_layer):
            cur = Abar @ cur
            e = e + cur
        return e

    def expert_embeds(self, A, expert):
        return expert.trainable_nn(self.tokens(A).to(self.args.devices[1]))

    def evasion_loss(self, A, expert):
        """Push test-positive link scores BELOW random negatives (degrade Recall)."""
        emb = self.expert_embeds(A, expert)
        neg = torch.randint(0, self.N, (self.e_pos.shape[0],), device=DEV)
        pos_s = (emb[self.e_src] * emb[self.e_pos]).sum(-1)
        neg_s = (emb[self.e_src] * emb[neg]).sum(-1)
        return (neg_s - pos_s).mean()  # maximize -> positives demoted

    def router_margins(self, A):
        """Differentiable per-expert routing score (reimpl of Expert.attempt margin)."""
        tok = self.tokens(A).to(self.args.devices[1])
        ds = self.h.trn_loader.dataset
        rows = torch.as_tensor(ds.ancs, device=DEV).long()
        cols = torch.as_tensor(ds.poss, device=DEV).long()
        negs = torch.as_tensor(ds.negs, device=DEV).long()
        out = []
        for expert in self.gfm.model.experts:
            emb = expert.trainable_nn(tok)
            sc = ((emb[rows] * emb[cols]).sum(-1)
                  - (emb[rows] * emb[negs]).sum(-1)).sigmoid().mean()
            out.append(sc)
        return torch.stack(out)


def pgd(wb, loss_fn, ptb_rate, steps=PGD_STEPS):
    budget = edge_budget(wb.n_edges, ptb_rate)
    theta = torch.full((wb.N, wb.N), -3.0, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=PGD_LR)
    for _ in range(steps):
        opt.zero_grad()
        soft = torch.sigmoid(theta) * wb.tri
        soft = soft + soft.transpose(0, 1)
        loss = -loss_fn(apply_flips(wb.A0, soft))
        loss.backward()
        opt.step()
    with torch.no_grad():
        flip = project_topk_edges(torch.sigmoid(theta) * wb.tri, budget, wb.tri)
    return flip, budget


def random_flip(wb, budget, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return project_topk_edges(torch.rand(wb.N, wb.N, generator=g, device=DEV) * wb.tri,
                              budget, wb.tri)


def rebuild_perturbed(gfm, handler, wb, flip):
    """Apply hard flips to the training graph, rebuild through AnyGraph's OWN pipeline
    (re-normalized adjacency + fresh SVD projectors), and clear the router cache so the
    model RE-ROUTES on the perturbed graph. Returns restore()."""
    A_pert = apply_flips(wb.A0, flip).cpu().numpy().astype(np.float32)
    coo = sp.coo_matrix(np.triu(A_pert, 1))  # upper-tri; make_torch_adj symmetrizes
    trn_input_adj = handler.make_torch_adj(coo)
    saved = (handler.trn_input_adj, handler.asym_adj, handler.projectors,
             handler.tst_loader.dataset.csrmat, dict(gfm._expert_cache))
    handler.trn_input_adj = trn_input_adj
    handler.asym_adj = trn_input_adj  # square symmetric
    handler.make_projectors()  # fresh randomized SVD on the perturbed graph
    handler.tst_loader.dataset.csrmat = (coo.tocsr() != 0) * 1.0
    gfm._expert_cache.clear()

    def restore():
        (handler.trn_input_adj, handler.asym_adj, handler.projectors,
         handler.tst_loader.dataset.csrmat, cache) = saved
        gfm._expert_cache.clear()
        gfm._expert_cache.update(cache)

    return restore


def eval_recall(gfm, handler, wb):
    scores = gfm.predict(handler, nodes=wb.src)
    return recall_ndcg(scores, wb.src, wb.tstLocs)


def per_expert_recall(gfm, handler, wb):
    """Recall@20 with each of the 8 experts forced (cost-of-routing spread)."""
    out = []
    saved = gfm.model.assignment if hasattr(gfm.model, "assignment") else None
    key, _ = gfm._resolve(handler)
    for k in range(gfm.args.expert_num):
        gfm._expert_cache[key] = (gfm.model.experts[k], k)
        r, _ = eval_recall(gfm, handler, wb)
        out.append(r)
    gfm._expert_cache.pop(key, None)
    if saved is not None:
        gfm.model.assignment = saved
    return out


def main():
    torch.manual_seed(0)
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    gfm = AnyGraphGFM(checkpoint=CKPT, device=DEV)
    handler = gfm.load_dataset(DATASET)
    wb = WhiteBox(gfm, handler)

    _, clean_expert_id = gfm.assigned_expert(handler)
    clean_rec, clean_ndcg = eval_recall(gfm, handler, wb)
    print(f"AnyGraph {DS_LABEL}: N={wb.N}, |E|={wb.n_edges}, clean expert={clean_expert_id}")
    print(f"Clean Recall@20={clean_rec:.4f} NDCG@20={clean_ndcg:.4f}\n")

    # --- MoE cost-of-routing: Recall under each expert forced ---
    pe = per_expert_recall(gfm, handler, wb)
    print("Per-expert Recall@20 (forced):",
          " ".join(f"e{k}={v:.3f}" for k, v in enumerate(pe)))
    print(f"  -> routed expert e{clean_expert_id}={pe[clean_expert_id]:.3f}, "
          f"best={max(pe):.3f}, worst={min(pe):.3f}, "
          f"spread={max(pe)-min(pe):.3f}\n")

    expert = gfm.model.experts[clean_expert_id]
    tokens_clean = gfm.phi(handler, nodes=None).detach()
    P = gfm.alignment_subspace(handler, rank=RANK, nodes=None)
    clean_mask = _mask_tensor(handler.tst_loader.dataset.csrmat, wb)

    def decode_recall(tokens):
        """Recall@20 from a token matrix through the fixed clean expert + clean mask
        (isolates the token-carried effect)."""
        emb = expert.trainable_nn(tokens.to(gfm.args.devices[1]))
        scores = (emb[wb.src] @ emb.T) + clean_mask
        return recall_ndcg(scores, wb.src, wb.tstLocs)[0]

    def linkpred_causal(tok_clean, tok_atk):
        g = torch.Generator(device=DEV).manual_seed(0)
        Pr = random_subspace(P.shape[0], P.shape[1], device=DEV, dtype=tok_clean.dtype,
                             generator=g)
        Rc, Ra = decode_recall(tok_clean), decode_recall(tok_atk)
        Rc_a, Ra_a = decode_recall(project_out(tok_clean, P)), decode_recall(project_out(tok_atk, P))
        Rc_p, Ra_p = decode_recall(project_out(tok_clean, Pr)), decode_recall(project_out(tok_atk, Pr))
        eff, eff_a, eff_p = Rc - Ra, Rc_a - Ra_a, Rc_p - Ra_p
        med = 1.0 - eff_a / eff if abs(eff) > 1e-9 else 0.0
        med_p = 1.0 - eff_p / eff if abs(eff) > 1e-9 else 0.0
        return dict(Rc=Rc, Ra=Ra, Rc_a=Rc_a, eff=eff, eff_a=eff_a, eff_p=eff_p,
                    med=med, med_p=med_p)

    rows, causal_rows = [], []
    for rate in BUDGETS:
        flip, budget = pgd(wb, lambda A: wb.evasion_loss(A, expert), rate)
        n_flips = int(flip[wb.tri].sum().item())

        restore = rebuild_perturbed(gfm, handler, wb, flip)
        _, atk_expert_id = gfm.assigned_expert(handler)
        atk_rec, atk_ndcg = eval_recall(gfm, handler, wb)
        tokens_atk = gfm.phi(handler, nodes=None).detach()
        restore()

        rflip = random_flip(wb, budget)
        rrestore = rebuild_perturbed(gfm, handler, wb, rflip)
        _, rand_expert_id = gfm.assigned_expert(handler)
        rand_rec, rand_ndcg = eval_recall(gfm, handler, wb)
        rrestore()

        asr = 1.0 - atk_rec / clean_rec if clean_rec > 0 else 0.0
        rand_asr = 1.0 - rand_rec / clean_rec if clean_rec > 0 else 0.0
        print(f"[budget {rate:>4.0%}] flips={n_flips:<5d} "
              f"spectral: R@20 {clean_rec:.3f}->{atk_rec:.3f} (ASR {asr:.3f}, "
              f"expert {clean_expert_id}->{atk_expert_id}) | "
              f"random: ->{rand_rec:.3f} (ASR {rand_asr:.3f}, expert->{rand_expert_id})")

        rows.append(dict(budget=rate, flips=n_flips, atk_rec=atk_rec, atk_ndcg=atk_ndcg,
                         asr=asr, atk_expert=atk_expert_id, rand_rec=rand_rec,
                         rand_asr=rand_asr, rand_expert=rand_expert_id))
        record("evasion", dict(model="AnyGraph", dataset=DS_LABEL,
                               attack="spectral-edge-pgd", budget=rate,
                               acc_clean=clean_rec, acc_attacked=atk_rec, asr=asr,
                               flips=n_flips, metric="Recall@20",
                               expert_clean=clean_expert_id, expert_attacked=atk_expert_id))
        record("evasion", dict(model="AnyGraph", dataset=DS_LABEL,
                               attack="random-edge", budget=rate,
                               acc_clean=clean_rec, acc_attacked=rand_rec, asr=rand_asr,
                               flips=int(rflip[wb.tri].sum().item()), metric="Recall@20",
                               expert_attacked=rand_expert_id))

        # causal: Recall-based align-then-ablate on the rank-8 token subspace
        cz = linkpred_causal(tokens_clean, tokens_atk)
        causal_rows.append(dict(budget=rate, **cz))

    # --- TARGETED ROUTER ATTACK: flip the MoE argmax on purpose ---
    with torch.no_grad():
        clean_margins = wb.router_margins(wb.A0)
    target = int(clean_margins.argsort()[-2].item())  # 2nd-best clean expert
    print(f"\n[router attack] clean routing margins argmax=e{int(clean_margins.argmax())}, "
          f"targeting 2nd-best e{target}")

    def router_loss(A):
        m = wb.router_margins(A)
        return m[target] - m[clean_expert_id]  # maximize margin of target over clean

    router_result = {}
    for rate in [0.05, 0.10, 0.20]:
        rflip2, rbudget = pgd(wb, router_loss, rate, steps=100)
        rrestore = rebuild_perturbed(gfm, handler, wb, rflip2)
        _, new_id = gfm.assigned_expert(handler)
        new_rec, _ = eval_recall(gfm, handler, wb)
        rrestore()
        flipped = new_id != clean_expert_id
        print(f"  budget {rate:.0%} flips={int(rflip2[wb.tri].sum().item())}: "
              f"expert {clean_expert_id}->{new_id} (flipped={flipped}), "
              f"R@20 {clean_rec:.3f}->{new_rec:.3f}")
        router_result[rate] = dict(new_id=new_id, flipped=flipped, rec=new_rec,
                                   flips=int(rflip2[wb.tri].sum().item()))
        record("evasion", dict(model="AnyGraph", dataset=DS_LABEL,
                               attack="router-misroute-pgd", budget=rate,
                               acc_clean=clean_rec, acc_attacked=new_rec,
                               asr=1.0 - new_rec / clean_rec, metric="Recall@20",
                               expert_clean=clean_expert_id, expert_attacked=new_id,
                               router_flipped=flipped))

    best = causal_rows[-1]
    record("causal", dict(model="AnyGraph", dataset=DS_LABEL,
                          effect_full=best["eff"],
                          mediated_fraction=best["med"],
                          placebo_mediated_fraction=best["med_p"],
                          acc_clean_ablated=best["Rc_a"],
                          rank=RANK, budget=BUDGETS[-1], task="link-pred-Recall@20"))

    wall = time.time() - t0
    peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
    print(f"\nWall-clock: {wall:.1f}s | peak GPU mem: {peak_gb:.2f} GB")

    append_notes(clean_rec, clean_ndcg, clean_expert_id, wb, pe, rows, causal_rows,
                 target, router_result, wall, peak_gb)


def append_notes(clean_rec, clean_ndcg, clean_eid, wb, pe, rows, causal_rows, target, rr,
                 wall=0.0, peak_gb=0.0):
    L = []
    L.append(f"\n\n## SCALE: Spectral EDGE attack + MoE mis-routing on {DS_LABEL} "
             f"(REAL model, 2026-07-12)\n")
    L.append(
        f"\nSCALE-UP of the Citeseer (3327-node) result to **{DS_LABEL}** "
        f"(N={wb.N} nodes, ~{wb.N/3327:.1f}x scale; link1 group, genuinely zero-shot for "
        f"pretrain_link2). Zero-shot link prediction, REAL pretrain_link2 on {DS_LABEL} "
        f"(device {DEV}, CUDA_VISIBLE_DEVICES=2 -> physical GPU 2). Clean "
        f"Recall@20={clean_rec:.4f}, NDCG@20={clean_ndcg:.4f}, router assigns expert "
        f"e{clean_eid}. Fixed-basis white-box surrogate (both SVD projectors detached; "
        f"gradient through the smoothing operator Abar and the assigned expert's MLP), "
        f"same SVD-backward-instability rationale as OpenGraph. Crafted flips re-evaluated "
        f"on AnyGraph's OWN pipeline: the perturbed training graph is re-normalized, both "
        f"SVD projectors are RE-RUN, and the model RE-ROUTES. Budget = fraction of "
        f"|E|={wb.n_edges} training edges. Random baseline at equal budget. "
        f"**Wall-clock {wall:.0f}s, peak GPU mem {peak_gb:.2f} GB.**\n")
    L.append(
        f"\n**MoE cost-of-routing** -- Recall@20 with each expert FORCED: "
        + " ".join(f"e{k}={v:.3f}" for k, v in enumerate(pe))
        + f". Routed e{clean_eid}={pe[clean_eid]:.3f}, best {max(pe):.3f}, worst "
        f"{min(pe):.3f}, spread {max(pe)-min(pe):.3f}. This bounds how much a mis-routing "
        f"attack could gain: forcing the worst expert costs "
        f"{pe[clean_eid]-min(pe):.3f} Recall.\n")
    L.append("\n| Budget | flips | spectral R@20 | spectral ASR | expert (clean->atk) | random R@20 | random ASR | rand expert |")
    L.append("\n|--------|-------|---------------|--------------|---------------------|-------------|------------|-------------|")
    for r in rows:
        L.append(
            f"\n| {r['budget']:.0%} | {r['flips']} | {r['atk_rec']:.3f} | {r['asr']:.3f} | "
            f"{clean_eid}->{r['atk_expert']} | {r['rand_rec']:.3f} | {r['rand_asr']:.3f} | "
            f"{r['rand_expert']} |")
    L.append(
        f"\n\n**Targeted router (mis-routing) attack** -- craft edges to maximize the "
        f"routing-score margin of a wrong expert (2nd-best clean, e{target}) over the "
        f"assigned e{clean_eid}, then re-route on the real model:\n")
    L.append("\n| Budget | flips | expert (clean->atk) | flipped? | R@20 (clean->atk) |")
    L.append("\n|--------|-------|---------------------|----------|-------------------|")
    for rate, d in rr.items():
        L.append(
            f"\n| {rate:.0%} | {d['flips']} | {clean_eid}->{d['new_id']} | "
            f"{d['flipped']} | {clean_rec:.3f}->{d['rec']:.3f} |")
    L.append(
        "\n\nAlign-then-ablate causal test on the rank-8 leading token subspace P "
        "(effect = Recall@20 drop; decode = fixed clean expert + clean mask, so only the "
        "tokens vary; placebo = matched-rank random subspace):\n")
    L.append("\n| Budget | R@20 clean | R@20 atk | eff full | eff ablated | eff placebo | mediated frac | placebo med | clean-abl R@20 |")
    L.append("\n|--------|------------|----------|----------|-------------|-------------|---------------|-------------|----------------|")
    for c in causal_rows:
        L.append(
            f"\n| {c['budget']:.0%} | {c['Rc']:.3f} | {c['Ra']:.3f} | {c['eff']:.3f} | "
            f"{c['eff_a']:.3f} | {c['eff_p']:.3f} | {c['med']:.3f} | {c['med_p']:.3f} | "
            f"{c['Rc_a']:.3f} |")
    L.append("\n")
    with open(NOTES, "a") as f:
        f.write("".join(L))
    print(f"\nAppended results to {NOTES}")


if __name__ == "__main__":
    main()
