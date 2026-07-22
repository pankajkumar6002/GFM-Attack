"""Representation-space UPPER BOUND for AnyGraph (Table 1 Rep. UB column).

Referee item 11: AnyGraph's INPUT-space (edge) attack is moderate (~0.10-0.47) and
its FEATURE channel is inert (~0.00). That leaves open whether the alignment
representation itself is fragile. This script perturbs the joint adjacency+feature
SVD token representation the routed expert reads DIRECTLY (this adapter's phi =
DataHandler.projectors [n, 512]): a bounded per-node L2 perturbation is added to the
SOURCE (test) node token rows, then the REAL assigned expert scores links and we
read Recall@20. This is the analogue of the text node-emb rep-space UB.

If the rep-space UB is HIGH, the alignment layer is fragile and the edge channel was
merely a weak lever (SUPPORTS the thesis). If LOW, the layer is genuinely robust.

Budget = per-node L2 as a fraction of the mean per-node token norm. Crafting
minimizes the softmax mass the expert scorer places on each source node's true
link targets (directly lowers Recall@20); a matched-L2 random baseline is run.

Run (gfm-hkuds env, GPU):  python scripts/attack_anygraph_repspace.py
"""
from __future__ import annotations

import os
import sys
import statistics as st
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gfmattack.models.anygraph_wrapper import AnyGraphGFM
from gfmattack.eval.metrics import attack_success_rate
from gfmattack.eval.results import record

CKPT = os.path.join(REPO, "third_party", "AnyGraph", "Models", "pretrain_link2.mod")
REPSPACE_PATH = os.path.join(REPO, "results", "repspace_extra.json")
FRACS = [0.05, 0.10, 0.20, 0.40, 0.80]
STEPS = 200
TOPK = 20
SEEDS = [0, 1, 2]
DATASETS = ["citeseer", "pubmed"]   # both link1 = genuinely zero-shot for pretrain_link2


def project_rows_l2(delta, eps):
    n = delta.norm(dim=-1, keepdim=True)
    return delta * (eps / n.clamp_min(1e-12)).clamp(max=1.0)


def recall_at_k(scores, src_nodes, tstLocs, k):
    _, top = torch.topk(scores, k)
    top = top.cpu().numpy()
    total = 0.0
    for i, node in enumerate(src_nodes.cpu().numpy()):
        gt = tstLocs[node]
        hit = sum(1 for v in gt if v in set(top[i]))
        total += hit / len(gt)
    return total / len(src_nodes)


def score_from_tokens(expert, tokens, src, cand_size, train_mask_rc, device):
    final = expert.forward(tokens)
    src_embeds = final[src]
    cand_embeds = final[-cand_size:]
    scores = src_embeds @ cand_embeds.T
    r, c = train_mask_rc
    scores[r, c] = -1e8
    return scores


def run(gfm, dataset):
    handler = gfm.load_dataset(dataset)
    expert, expert_id = gfm.assigned_expert(dataset)
    src = gfm.test_nodes(dataset)
    tstLocs = gfm.test_targets(dataset)
    tokens0 = gfm.phi(dataset).detach().to(gfm.device)
    csrmat = handler.tst_loader.dataset.csrmat
    cand_size = csrmat.shape[1]
    sub = csrmat[src.cpu().numpy()].tocoo()
    train_rc = (torch.as_tensor(sub.row, device=gfm.device).long(),
                torch.as_tensor(sub.col, device=gfm.device).long())
    rep_norm = tokens0[src].norm(dim=-1).mean().item()

    # dense positive-target mask over candidates for the crafting loss
    pos_mask = torch.zeros(len(src), cand_size, device=gfm.device)
    for i, node in enumerate(src.cpu().numpy()):
        gt = tstLocs[node]
        if len(gt):
            pos_mask[i, torch.as_tensor(list(gt), device=gfm.device).long()] = 1.0

    with torch.no_grad():
        clean_scores = score_from_tokens(expert, tokens0, src, cand_size, train_rc, gfm.device)
    clean_recall = recall_at_k(clean_scores, src, tstLocs, TOPK)
    print(f"\n== AnyGraph / {dataset} == clean R@20 {clean_recall:.4f}, expert e{expert_id}, "
          f"N {tokens0.shape[0]}, n_src {len(src)}, mean token L2/node {rep_norm:.3f}")

    def craft(eps, seed):
        torch.manual_seed(seed)
        delta = torch.zeros(len(src), tokens0.shape[1], device=gfm.device, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.15)
        for _ in range(STEPS):
            opt.zero_grad()
            tokens = tokens0.clone()
            tokens[src] = tokens0[src] + delta
            scores = score_from_tokens(expert, tokens, src, cand_size, train_rc, gfm.device)
            probs = torch.softmax(scores, dim=-1)
            loss = (probs * pos_mask).sum(-1).mean()   # minimize mass on true targets
            loss.backward()
            opt.step()
            with torch.no_grad():
                delta.data = project_rows_l2(delta.data, eps)
        return delta.detach()

    rows = []
    for frac in FRACS:
        eps = frac * rep_norm
        recs, asrs, r_recs, r_asrs = [], [], [], []
        for seed in SEEDS:
            delta = craft(eps, seed)
            tokens = tokens0.clone(); tokens[src] = tokens0[src] + delta
            with torch.no_grad():
                s = score_from_tokens(expert, tokens, src, cand_size, train_rc, gfm.device)
            rec = recall_at_k(s, src, tstLocs, TOPK)
            g = torch.Generator(device="cpu").manual_seed(2000 + seed)
            rnd = torch.randn(len(src), tokens0.shape[1], generator=g).to(gfm.device)
            rnd = project_rows_l2(rnd, eps)
            tokens_r = tokens0.clone(); tokens_r[src] = tokens0[src] + rnd
            with torch.no_grad():
                sr = score_from_tokens(expert, tokens_r, src, cand_size, train_rc, gfm.device)
            rec_r = recall_at_k(sr, src, tstLocs, TOPK)
            recs.append(rec); asrs.append(attack_success_rate(clean_recall, rec))
            r_recs.append(rec_r); r_asrs.append(attack_success_rate(clean_recall, rec_r))
        rec_m, asr_m = st.mean(recs), st.mean(asrs)
        asr_sd = st.pstdev(asrs) if len(asrs) > 1 else 0.0
        rr_m, rasr_m = st.mean(r_recs), st.mean(r_asrs)
        print(f"[frac {frac:.2f} eps {eps:.3f}] R@20 {clean_recall:.3f} -> {rec_m:.3f} "
              f"(ASR {asr_m:.3f}+/-{asr_sd:.3f}) | random -> {rr_m:.3f} (ASR {rasr_m:.3f})")
        rows.append(dict(frac=frac, eps=eps, recall=rec_m, asr=asr_m, asr_sd=asr_sd,
                         rand_recall=rr_m, rand_asr=rasr_m))
        record("evasion", dict(model="AnyGraph", dataset=dataset,
                               attack="repspace-token", space="representation",
                               realizable=False, budget=round(eps, 4), frac=frac,
                               metric="recall@20", acc_clean=clean_recall,
                               acc_attacked=rec_m, asr=asr_m, asr_std=asr_sd,
                               rand_asr=rasr_m, n_seeds=len(SEEDS)),
               path=REPSPACE_PATH)
    peak = max(r["asr"] for r in rows)
    print(f"AnyGraph {dataset} REP-SPACE UB (peak ASR) = {peak:.3f}")
    return dict(dataset=dataset, clean_recall=clean_recall, rep_norm=rep_norm,
                rows=rows, peak_asr=peak)


def main():
    t0 = time.time()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    gfm = AnyGraphGFM(checkpoint=CKPT, device=dev)
    out = [run(gfm, d) for d in DATASETS]
    print(f"\n[done in {time.time()-t0:.0f}s]")
    for o in out:
        print(f"  {o['dataset']}: Rep-space UB peak ASR = {o['peak_asr']:.3f} "
              f"(clean R@20 {o['clean_recall']:.3f})")


if __name__ == "__main__":
    main()
