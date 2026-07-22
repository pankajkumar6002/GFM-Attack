"""Spectral SVD-tokenizer EDGE attack on the REAL OpenGraph model -- FULL SUITE.

Runs the fixed-basis spectral-edge attack (and a random-edge baseline at equal budget)
on Cora / Citeseer / PubMed at budgets {5,10,20}% with multiple seeds, on the REAL
pretrn_gen1 model. Aggregates clean/attacked accuracy + ASR as mean +/- std over seeds
and appends a summary to third_party/OPENGRAPH_REPRO.md.

This is the multi-dataset / multi-seed generalization of attack_opengraph_scale.py; the
white-box surrogate, honest re-projection through OpenGraph's own pipeline, and the
real-real-only editable region are unchanged (see that file's header for the full method).
Purpose: confirm the OpenGraph reversal (resists on Cora, breaks on PubMed) across budgets
and seeds, and settle whether Citeseer (6-class, low clean acc) patterns like Cora
(7-class, resists) or PubMed (3-class, breaks) -- i.e. is robustness class-count or
margin/fragility driven.

Run: CUDA_VISIBLE_DEVICES=2 conda run -n gfm-hkuds python scripts/attack_opengraph_suite.py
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

from gfmattack.models.opengraph_wrapper import OpenGraphGFM
from gfmattack.attacks.budget import apply_flips, edge_budget, project_topk_edges
from gfmattack.causal.subspace import principal_angles
from gfmattack.eval.metrics import attack_success_rate
from gfmattack.eval.results import record

CKPT = os.path.join(ROOT, "third_party", "OpenGraph", "Models", "pretrn_gen1.mod")
NOTES = os.path.join(ROOT, "third_party", "OPENGRAPH_REPRO.md")
DEV = "cuda" if torch.cuda.is_available() else "cpu"  # CUDA_VISIBLE_DEVICES=2 -> physical GPU 2

DATASETS = [("cora", "Cora"), ("citeseer", "Citeseer"), ("pubmed", "PubMed")]
BUDGETS = [0.05, 0.10, 0.20]
SEEDS = [0, 1, 2]
PGD_STEPS = 150
PGD_LR = 0.1
RANK = 8
N_EVAL = 10


def set_seed(s):
    torch.manual_seed(s)
    np.random.seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def dense_normalize_sym(A):
    deg = A.sum(-1)
    dinv = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
    return A * dinv.unsqueeze(1) * dinv.unsqueeze(0)


class WhiteBox:
    """Fixed-basis differentiable surrogate over the REAL OpenGraph forward."""

    def __init__(self, gfm, handler, dataset, craft_seed):
        self.gfm = gfm
        self.args = gfm.args
        self.craft_seed = craft_seed
        self.N = handler.adj.shape[0]
        self.C = self.args.class_num
        A = np.asarray(handler.adj.todense(), dtype=np.float32)
        self.A0 = torch.tensor(A, device=DEV)
        proj = handler.initial_projector().detach().to(DEV)
        self.x0 = gfm.model.topoEncoder.layer_norm(proj).detach()
        self.test = gfm.test_nodes(dataset).to(DEV)
        self.labels = gfm.labels(dataset, nodes=self.test).to(DEV)
        tri = torch.triu(torch.ones(self.N, self.N, device=DEV), 1)
        tri[self.N - self.C:, :] = 0
        tri[:, self.N - self.C:] = 0
        self.tri = tri.bool()
        self.n_real_edges = int(self.A0[: self.N - self.C, : self.N - self.C].sum().item() // 2)

    def smooth(self, A):
        Abar = dense_normalize_sym(A)
        e = torch.zeros_like(self.x0)
        cur = self.x0
        for _ in range(self.args.gnn_layer):
            cur = Abar @ cur
            e = e + cur
        return e

    def logits_from_E(self, E):
        torch.manual_seed(self.craft_seed)
        final = self.gfm.model.graphTransformer(E.to(self.args.devices[1]))
        return final[self.test] @ final[-self.C:].T

    def task_loss(self, A):
        return F.cross_entropy(self.logits_from_E(self.smooth(A)), self.labels)


def pgd_edge(wb, ptb_rate):
    budget = edge_budget(wb.n_real_edges, ptb_rate)
    theta = torch.full((wb.N, wb.N), -3.0, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=PGD_LR)
    for _ in range(PGD_STEPS):
        opt.zero_grad()
        soft = torch.sigmoid(theta) * wb.tri
        soft = soft + soft.transpose(0, 1)
        loss = -wb.task_loss(apply_flips(wb.A0, soft))
        loss.backward()
        opt.step()
    with torch.no_grad():
        flip = project_topk_edges(torch.sigmoid(theta) * wb.tri, budget, wb.tri)
    return flip, budget


def random_edge(wb, budget, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    scores = torch.rand(wb.N, wb.N, generator=g, device=DEV) * wb.tri
    return project_topk_edges(scores, budget, wb.tri)


def rebuild_perturbed(gfm, handler, flip):
    from model import InitialProjector

    A0 = torch.tensor(np.asarray(handler.adj.todense(), dtype=np.float32), device=DEV)
    A_pert = apply_flips(A0, flip).cpu().numpy().astype(np.float32)
    coo = sp.coo_matrix(A_pert)
    torch_adj, asym_adj = handler.make_torch_adj(coo)
    asym_adj = asym_adj.to(DEV)
    new_proj = InitialProjector(asym_adj)
    saved = (handler.torch_adj, handler.asym_adj, handler.initial_projector)
    handler.torch_adj = torch_adj.to(DEV)
    handler.asym_adj = asym_adj
    handler.initial_projector = new_proj

    def restore():
        handler.torch_adj, handler.asym_adj, handler.initial_projector = saved

    return restore


def eval_acc_margin(gfm, handler, test, labels, n_pass=N_EVAL, want_margin=False):
    accs, preds_last, margins = [], None, []
    for _ in range(n_pass):
        logits = gfm.predict(handler, nodes=test)
        pred = logits.argmax(-1)
        accs.append(float((pred == labels).float().mean()))
        preds_last = pred
        if want_margin:
            top2 = torch.topk(logits, 2, dim=-1).values
            margins.append(float((top2[:, 0] - top2[:, 1]).mean()))
    m = float(np.mean(margins)) if want_margin else None
    return float(np.mean(accs)), preds_last, m


def run_dataset(gfm, dataset, label):
    handler = gfm._resolve(dataset)
    test = gfm.test_nodes(dataset).to(DEV)
    labels = gfm.labels(dataset, nodes=test).to(DEV)
    C = gfm.args.class_num

    # per-seed accumulation:  budget -> lists over seeds
    acc = {b: dict(clean=[], spec=[], spec_asr=[], rand=[], rand_asr=[],
                   flip=[], ang=[]) for b in BUDGETS}
    clean_over_seeds, margin_over_seeds, n_real = [], [], None

    for seed in SEEDS:
        set_seed(seed)
        wb = WhiteBox(gfm, handler, dataset, craft_seed=12345 + seed)
        n_real = wb.n_real_edges
        clean_acc, clean_pred, clean_margin = eval_acc_margin(
            gfm, handler, test, labels, want_margin=True)
        clean_over_seeds.append(clean_acc)
        margin_over_seeds.append(clean_margin)
        Vc = gfm.alignment_subspace(handler, rank=RANK, nodes=test)

        for b in BUDGETS:
            flip, budget = pgd_edge(wb, b)
            restore = rebuild_perturbed(gfm, handler, flip)
            atk_acc, atk_pred, _ = eval_acc_margin(gfm, handler, test, labels)
            Vp = gfm.alignment_subspace(handler, rank=RANK, nodes=test)
            ang = float(principal_angles(Vc, Vp).max())
            restore()
            asr = attack_success_rate(clean_acc, atk_acc)
            flip_rate = float((atk_pred != clean_pred).float().mean())

            rflip = random_edge(wb, budget, seed=seed)
            rrestore = rebuild_perturbed(gfm, handler, rflip)
            rand_acc, _, _ = eval_acc_margin(gfm, handler, test, labels)
            rrestore()
            rand_asr = attack_success_rate(clean_acc, rand_acc)

            acc[b]["clean"].append(clean_acc)
            acc[b]["spec"].append(atk_acc)
            acc[b]["spec_asr"].append(asr)
            acc[b]["rand"].append(rand_acc)
            acc[b]["rand_asr"].append(rand_asr)
            acc[b]["flip"].append(flip_rate)
            acc[b]["ang"].append(ang)
            print(f"  [{label} seed {seed} budget {b:.0%}] clean {clean_acc:.3f} "
                  f"spectral {atk_acc:.3f} (ASR {asr:.3f}) random {rand_acc:.3f} "
                  f"(ASR {rand_asr:.3f}) flip {flip_rate:.3f} ang {ang:.2f}")

    ms = lambda xs: (float(np.mean(xs)), float(np.std(xs)))
    clean_m, clean_s = ms(clean_over_seeds)
    margin_m, margin_s = ms(margin_over_seeds)
    rows = []
    for b in BUDGETS:
        d = acc[b]
        r = dict(budget=b, C=C, n_real=n_real,
                 clean_m=clean_m, clean_s=clean_s,
                 spec_m=ms(d["spec"])[0], spec_s=ms(d["spec"])[1],
                 sasr_m=ms(d["spec_asr"])[0], sasr_s=ms(d["spec_asr"])[1],
                 rand_m=ms(d["rand"])[0], rand_s=ms(d["rand"])[1],
                 rasr_m=ms(d["rand_asr"])[0], rasr_s=ms(d["rand_asr"])[1],
                 flip_m=ms(d["flip"])[0], flip_s=ms(d["flip"])[1],
                 ang_m=ms(d["ang"])[0])
        rows.append(r)
        record("evasion", dict(model="OpenGraph", dataset=label, attack="spectral-edge",
                               budget=b, metric="accuracy",
                               acc_clean=clean_m, acc_attacked=r["spec_m"],
                               acc_attacked_std=r["spec_s"], asr=r["sasr_m"],
                               asr_std=r["sasr_s"], seeds=SEEDS, n_seeds=len(SEEDS),
                               class_num=C, clean_margin=margin_m, flip_rate=r["flip_m"],
                               subspace_angle_max=r["ang_m"]))
        record("evasion", dict(model="OpenGraph", dataset=label, attack="random-edge",
                               budget=b, metric="accuracy",
                               acc_clean=clean_m, acc_attacked=r["rand_m"],
                               acc_attacked_std=r["rand_s"], asr=r["rasr_m"],
                               asr_std=r["rasr_s"], seeds=SEEDS, n_seeds=len(SEEDS),
                               class_num=C))
    return dict(label=label, C=C, n_real=n_real, clean_m=clean_m, clean_s=clean_s,
                margin_m=margin_m, margin_s=margin_s, rows=rows)


def main():
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    gfm = OpenGraphGFM(checkpoint=CKPT, device=DEV)
    results = []
    for ds, label in DATASETS:
        print(f"\n=== OpenGraph {label} ===")
        results.append(run_dataset(gfm, ds, label))
    wall = time.time() - t0
    peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
    append_notes(results, wall, peak_gb)


def append_notes(results, wall, peak_gb):
    L = []
    L.append("\n\n## SUITE: Spectral EDGE attack across Cora/Citeseer/PubMed x {5,10,20}% "
             "x 3 seeds (REAL model, 2026-07-12)\n")
    L.append(
        f"\nFull-suite multi-seed run of the fixed-basis spectral-edge attack (and a "
        f"random-edge baseline at equal budget) on the REAL pretrn_gen1 OpenGraph model "
        f"(device {DEV}, CUDA_VISIBLE_DEVICES=2 -> physical GPU 2). Method identical to the "
        f"Cora/PubMed scale runs (fixed-basis white-box surrogate, honest re-projection "
        f"through OpenGraph's own pipeline, real-real-only edits, {N_EVAL}-pass clean+attacked "
        f"eval). Seeds {SEEDS} vary global RNG, the GraphTransformer crafting anchors "
        f"(craft_seed=12345+seed), and the random baseline. All values mean +/- std over "
        f"seeds. **Wall-clock {wall:.0f}s, peak GPU mem {peak_gb:.2f} GB.**\n")
    L.append(
        "\nPer-dataset clean accuracy, class count, and clean prediction margin "
        "(top1-top2 logit, a fragility proxy):\n")
    L.append("\n| Dataset | classes C | clean acc | clean margin | editable real-real |E| |")
    L.append("\n|---------|-----------|-----------|--------------|--------------------------|")
    for r in results:
        L.append(f"\n| {r['label']} | {r['C']} | {r['clean_m']:.3f}+/-{r['clean_s']:.3f} | "
                 f"{r['margin_m']:.3f} | {r['n_real']} |")
    L.append("\n\nSpectral vs random edge attack, mean +/- std over 3 seeds:\n")
    L.append("\n| Dataset | Budget | clean | spectral acc | spectral ASR | pred-flip | subspace angle (max) | random acc | random ASR |")
    L.append("\n|---------|--------|-------|--------------|--------------|-----------|----------------------|------------|------------|")
    for r in results:
        for row in r["rows"]:
            L.append(
                f"\n| {r['label']} | {row['budget']:.0%} | {row['clean_m']:.3f} | "
                f"{row['spec_m']:.3f}+/-{row['spec_s']:.3f} | "
                f"{row['sasr_m']:.3f}+/-{row['sasr_s']:.3f} | "
                f"{row['flip_m']:.3f} | {row['ang_m']:.2f} | "
                f"{row['rand_m']:.3f}+/-{row['rand_s']:.3f} | "
                f"{row['rasr_m']:.3f}+/-{row['rasr_s']:.3f} |")
    L.append("\n")
    with open(NOTES, "a") as f:
        f.write("".join(L))
    print(f"\nAppended suite results to {NOTES}")


if __name__ == "__main__":
    main()
