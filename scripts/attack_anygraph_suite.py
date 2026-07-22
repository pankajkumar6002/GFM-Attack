"""Spectral SVD-tokenizer EDGE attack on the REAL AnyGraph MoE -- FULL SUITE (link pred).

Runs the fixed-basis spectral-edge attack (and a random-edge baseline at equal budget) on
several zero-shot link-prediction datasets at budgets {5,10,20}% with multiple seeds, on the
REAL pretrain_link2 model. Aggregates clean/attacked Recall@20 + ASR as mean +/- std over
seeds and appends a summary to third_party/ANYGRAPH_REPRO.md.

IMPORTANT seen/unseen note: pretrain_link2 was TRAINED on the `link2` dataset group
(main.py:296) and the `link1` group is its held-out (genuinely zero-shot) set. So:
  - GENUINELY ZERO-SHOT (link1, unseen by pretrain_link2): Citeseer, PubMed, products_home,
    p2p-Gnutella06.
  - IN-DISTRIBUTION (link2, SEEN during pretraining): Cora, CS.
Cora / CS are included as requested but are NOT zero-shot; every table flags this.
Photo (48,362 nodes) is skipped: the dense N x N edge-flip attack OOMs at that size.

Method identical to attack_anygraph_scale.py (fixed-basis surrogate, honest re-projection +
re-routing through AnyGraph's own pipeline). The per-expert-forcing and targeted-router
sub-attacks are already documented for Citeseer/PubMed and are omitted here to bound compute;
the assigned expert (clean vs attacked) is still reported.

Run: CUDA_VISIBLE_DEVICES=2 conda run -n gfm-hkuds python scripts/attack_anygraph_suite.py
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
from gfmattack.attacks.budget import apply_flips, edge_budget, project_topk_edges
from gfmattack.eval.results import record

CKPT = os.path.join(ROOT, "third_party", "AnyGraph", "Models", "pretrain_link2.mod")
NOTES = os.path.join(ROOT, "third_party", "ANYGRAPH_REPRO.md")
DEV = "cuda" if torch.cuda.is_available() else "cpu"  # CUDA_VISIBLE_DEVICES=2 -> physical GPU 2

# (name, label, group)   link1 = zero-shot/unseen ; link2 = seen during pretraining
DATASETS = [
    ("citeseer", "Citeseer", "link1"),
    ("pubmed", "PubMed", "link1"),
    ("products_home", "products_home", "link1"),
    ("p2p-Gnutella06", "p2p-Gnutella06", "link1"),
    ("cora", "Cora", "link2"),
    ("CS", "CS", "link2"),
]
BUDGETS = [0.05, 0.10, 0.20]
SEEDS = [0, 1]
PGD_STEPS = 120
PGD_LR = 0.1
TOPK = 20


def set_seed(s):
    torch.manual_seed(s)
    np.random.seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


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


class WhiteBox:
    def __init__(self, gfm, handler):
        from model import Adj_Projector, Feat_Projector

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
        with torch.no_grad():
            # Mirror DataHandler.make_projectors: adj projector always; feature
            # projector only when the dataset actually ships features (some link1
            # datasets, e.g. products_home / p2p-Gnutella06, have feats=None).
            base = Adj_Projector(handler.asym_adj.to(self.args.devices[0]))()
            if handler.feats is not None and self.args.proj_method != "adj_svd":
                base = base + Feat_Projector(handler.feats.to(self.args.devices[0]))()
            self.x0 = handler.topo_encoder.layer_norm(base.to(DEV)).detach()
        self.tri = torch.triu(torch.ones(N, N, device=DEV), 1).bool()
        self.src = gfm.test_nodes(handler).to(DEV)
        self.tstLocs = handler.tst_loader.dataset.tstLocs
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

    def evasion_loss(self, A, expert):
        emb = expert.trainable_nn(self.tokens(A).to(self.args.devices[1]))
        neg = torch.randint(0, self.N, (self.e_pos.shape[0],), device=DEV)
        pos_s = (emb[self.e_src] * emb[self.e_pos]).sum(-1)
        neg_s = (emb[self.e_src] * emb[neg]).sum(-1)
        return (neg_s - pos_s).mean()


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
    A_pert = apply_flips(wb.A0, flip).cpu().numpy().astype(np.float32)
    coo = sp.coo_matrix(np.triu(A_pert, 1))
    trn_input_adj = handler.make_torch_adj(coo)
    saved = (handler.trn_input_adj, handler.asym_adj, handler.projectors,
             handler.tst_loader.dataset.csrmat, dict(gfm._expert_cache))
    handler.trn_input_adj = trn_input_adj
    handler.asym_adj = trn_input_adj
    handler.make_projectors()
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


def run_dataset(gfm, name, label, group):
    handler = gfm.load_dataset(name)
    _, clean_eid = gfm.assigned_expert(handler)
    acc = {b: dict(clean=[], spec=[], sasr=[], rand=[], rasr=[], atk_e=[]) for b in BUDGETS}
    n_edges = None
    for seed in SEEDS:
        set_seed(seed)
        wb = WhiteBox(gfm, handler)
        n_edges = wb.n_edges
        expert = gfm.model.experts[clean_eid]
        clean_rec, _ = eval_recall(gfm, handler, wb)
        for b in BUDGETS:
            flip, budget = pgd(wb, lambda A: wb.evasion_loss(A, expert), b)
            restore = rebuild_perturbed(gfm, handler, wb, flip)
            _, atk_eid = gfm.assigned_expert(handler)
            atk_rec, _ = eval_recall(gfm, handler, wb)
            restore()
            rflip = random_flip(wb, budget, seed=seed)
            rrestore = rebuild_perturbed(gfm, handler, wb, rflip)
            rand_rec, _ = eval_recall(gfm, handler, wb)
            rrestore()
            asr = 1.0 - atk_rec / clean_rec if clean_rec > 0 else 0.0
            rasr = 1.0 - rand_rec / clean_rec if clean_rec > 0 else 0.0
            acc[b]["clean"].append(clean_rec)
            acc[b]["spec"].append(atk_rec)
            acc[b]["sasr"].append(asr)
            acc[b]["rand"].append(rand_rec)
            acc[b]["rasr"].append(rasr)
            acc[b]["atk_e"].append(atk_eid)
            print(f"  [{label}({group}) seed {seed} budget {b:.0%}] clean {clean_rec:.3f} "
                  f"spectral {atk_rec:.3f} (ASR {asr:.3f}) random {rand_rec:.3f} "
                  f"(ASR {rasr:.3f}) expert {clean_eid}->{atk_eid}")
        del wb
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ms = lambda xs: (float(np.mean(xs)), float(np.std(xs)))
    rows = []
    for b in BUDGETS:
        d = acc[b]
        r = dict(budget=b, clean_m=ms(d["clean"])[0], clean_s=ms(d["clean"])[1],
                 spec_m=ms(d["spec"])[0], spec_s=ms(d["spec"])[1],
                 sasr_m=ms(d["sasr"])[0], sasr_s=ms(d["sasr"])[1],
                 rand_m=ms(d["rand"])[0], rand_s=ms(d["rand"])[1],
                 rasr_m=ms(d["rasr"])[0], rasr_s=ms(d["rasr"])[1],
                 atk_e=d["atk_e"])
        rows.append(r)
        record("evasion", dict(model="AnyGraph", dataset=label, attack="spectral-edge",
                               budget=b, metric="Recall@20", group=group,
                               zero_shot=(group == "link1"),
                               acc_clean=r["clean_m"], acc_attacked=r["spec_m"],
                               acc_attacked_std=r["spec_s"], asr=r["sasr_m"],
                               asr_std=r["sasr_s"], seeds=SEEDS, n_seeds=len(SEEDS),
                               expert_clean=clean_eid, expert_attacked=d["atk_e"]))
        record("evasion", dict(model="AnyGraph", dataset=label, attack="random-edge",
                               budget=b, metric="Recall@20", group=group,
                               zero_shot=(group == "link1"),
                               acc_clean=r["clean_m"], acc_attacked=r["rand_m"],
                               acc_attacked_std=r["rand_s"], asr=r["rasr_m"],
                               asr_std=r["rasr_s"], seeds=SEEDS, n_seeds=len(SEEDS)))
    return dict(label=label, group=group, N=handler.projectors.shape[0], n_edges=n_edges,
                clean_eid=clean_eid, rows=rows)


def main():
    global SEEDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--datasets", nargs="+", type=str, default=None,
                    help="subset of dataset labels/names to run (default: all)")
    args = ap.parse_args()
    SEEDS = args.seeds
    global DATASETS
    if args.datasets:
        want = set(args.datasets)
        DATASETS = [d for d in DATASETS if d[0] in want or d[1] in want]
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    gfm = AnyGraphGFM(checkpoint=CKPT, device=DEV)
    results = []
    for name, label, group in DATASETS:
        print(f"\n=== AnyGraph {label} ({group}) ===")
        try:
            results.append(run_dataset(gfm, name, label, group))
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"  SKIP {label}: CUDA OOM ({str(e)[:60]})")
                torch.cuda.empty_cache()
            else:
                raise
        # free the cached handler's dense structures between datasets
        gfm._ds_cache.pop(name, None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    wall = time.time() - t0
    peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
    append_notes(results, wall, peak_gb)


def append_notes(results, wall, peak_gb):
    L = []
    L.append("\n\n## SUITE: Spectral EDGE attack across link-pred datasets x {5,10,20}% "
             "x 2 seeds (REAL model, 2026-07-12)\n")
    L.append(
        f"\nFull-suite multi-seed run of the fixed-basis spectral-edge attack (and a "
        f"random-edge baseline at equal budget) on the REAL pretrain_link2 AnyGraph MoE "
        f"(device {DEV}, CUDA_VISIBLE_DEVICES=2 -> physical GPU 2). Method identical to the "
        f"Citeseer/PubMed runs (fixed-basis surrogate; perturbed graph re-normalized, both "
        f"SVD projectors re-run, model re-routed). Seeds {SEEDS}; values mean +/- std over "
        f"seeds. **pretrain_link2 was TRAINED on the link2 group, so link1 datasets "
        f"(Citeseer, PubMed, products_home, p2p-Gnutella06) are GENUINELY ZERO-SHOT while "
        f"Cora and CS are link2 = IN-DISTRIBUTION (seen during pretraining).** Photo (48k "
        f"nodes) skipped: dense NxN attack OOMs at that size. **Wall-clock {wall:.0f}s, peak "
        f"GPU mem {peak_gb:.2f} GB.**\n")
    L.append("\n| Dataset | group | zero-shot? | N | |E| | clean expert |")
    L.append("\n|---------|-------|------------|---|-----|--------------|")
    for r in results:
        zs = "YES" if r["group"] == "link1" else "no (seen)"
        L.append(f"\n| {r['label']} | {r['group']} | {zs} | {r['N']} | {r['n_edges']} | "
                 f"e{r['clean_eid']} |")
    L.append("\n\nSpectral vs random edge attack, Recall@20 mean +/- std over 2 seeds:\n")
    L.append("\n| Dataset (group) | Budget | clean R@20 | spectral R@20 | spectral ASR | random R@20 | random ASR |")
    L.append("\n|-----------------|--------|------------|---------------|--------------|-------------|------------|")
    for r in results:
        tag = f"{r['label']} ({'zs' if r['group']=='link1' else 'seen'})"
        for row in r["rows"]:
            L.append(
                f"\n| {tag} | {row['budget']:.0%} | {row['clean_m']:.3f} | "
                f"{row['spec_m']:.3f}+/-{row['spec_s']:.3f} | "
                f"{row['sasr_m']:.3f}+/-{row['sasr_s']:.3f} | "
                f"{row['rand_m']:.3f}+/-{row['rand_s']:.3f} | "
                f"{row['rasr_m']:.3f}+/-{row['rasr_s']:.3f} |")
    L.append("\n")
    with open(NOTES, "a") as f:
        f.write("".join(L))
    print(f"\nAppended suite results to {NOTES}")


if __name__ == "__main__":
    main()
