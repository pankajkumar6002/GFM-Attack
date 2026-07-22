"""Representation-space UPPER BOUND for GraphAny (Table 1 Rep. UB column).

Referee item 11: for the spectral models we never measured whether the ALIGNMENT
REPRESENTATION the decoder reads is itself fragile, only whether the input (edge/
feature) channel is a good lever on it. This script perturbs the representation the
GraphAny fusion decoder reads DIRECTLY -- the per-node channel logits (the solved
LinearGNN per-channel predictions that are fused into the output) -- under a bounded
per-node L2 budget, then reads the REAL fusion decoder. This is the analogue of the
text models' node-embedding rep-space UB.

GraphAny anchors the column HIGH by design: its input-space feature attack already
reaches ~0.88-0.98, so the rep-space UB (a strictly stronger, decoder-direct
perturbation) should confirm the fusion decoder is fragile.

Budget = per-node L2 as a fraction of the mean per-node norm of the (stacked)
pred-channel logits. dist (hence attention) held at clean, so the reported ASR is
the honest effect of moving only the fused representation.

Run (CPU):  conda activate gfm-graphany && python scripts/attack_graphany_repspace.py
"""
from __future__ import annotations

import os
import sys
import time

import torch
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gfmattack.models.graphany_wrapper import GraphAnyGFM
from gfmattack.eval.metrics import attack_success_rate
from gfmattack.eval.results import record

CKPT = os.path.join(REPO, "third_party", "GraphAny", "checkpoints", "graph_any_arxiv.pt")
REPSPACE_PATH = os.path.join(REPO, "results", "repspace_extra.json")
FRACS = [0.05, 0.10, 0.20, 0.40, 0.80, 1.60]
STEPS = 200
SEEDS = [0, 1, 2]
DATASETS = ["Cora", "Citeseer"]


def acc_of(logits, y):
    return (logits.argmax(-1) == y).float().mean().item()


def project_rows_l2(delta, eps):
    n = delta.norm(dim=-1, keepdim=True)
    return delta * (eps / n.clamp_min(1e-12)).clamp(max=1.0)


def repspace_attack(gfm, ds, test_idx, y, eps, seed, steps=STEPS):
    """Perturb the stacked pred-channel logits [n, K*C] under per-node L2 eps."""
    torch.manual_seed(seed)
    pred_channels = gfm.model.pred_channels
    clean = {c: ds.unmasked_pred[c][test_idx].detach().clone() for c in ds.unmasked_pred}
    dist = ds.dist[test_idx].detach()
    # stacked pred-channel tensor we perturb: [n, K, C]
    stack0 = torch.stack([clean[c] for c in pred_channels], dim=1)
    delta = torch.zeros_like(stack0, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.1)
    for _ in range(steps):
        opt.zero_grad()
        logit_dict = dict(clean)
        for k, c in enumerate(pred_channels):
            logit_dict[c] = clean[c] + delta[:, k, :]
        fused, _ = gfm.model(logit_dict, dist=dist)
        loss = -F.cross_entropy(fused, y)
        loss.backward()
        opt.step()
        with torch.no_grad():
            # per-node budget across the flattened K*C dims
            d = delta.data.reshape(delta.shape[0], -1)
            d = project_rows_l2(d, eps)
            delta.data = d.reshape(delta.shape)
    logit_dict = dict(clean)
    for k, c in enumerate(pred_channels):
        logit_dict[c] = clean[c] + delta.detach()[:, k, :]
    with torch.no_grad():
        fused, _ = gfm.model(logit_dict, dist=dist)
    return fused


def repspace_random(gfm, ds, test_idx, eps, seed):
    pred_channels = gfm.model.pred_channels
    clean = {c: ds.unmasked_pred[c][test_idx].detach().clone() for c in ds.unmasked_pred}
    dist = ds.dist[test_idx].detach()
    stack0 = torch.stack([clean[c] for c in pred_channels], dim=1)
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(stack0.shape[0], stack0.shape[1] * stack0.shape[2], generator=g)
    r = project_rows_l2(r, eps).reshape(stack0.shape)
    logit_dict = dict(clean)
    for k, c in enumerate(pred_channels):
        logit_dict[c] = clean[c] + r[:, k, :]
    with torch.no_grad():
        fused, _ = gfm.model(logit_dict, dist=dist)
    return fused


def run(gfm, dataset):
    ds = gfm.load_dataset(dataset)
    test_idx = gfm.test_nodes(dataset)
    y = gfm.labels(dataset, nodes=test_idx)
    clean = gfm.predict(dataset, nodes=test_idx)
    clean_acc = acc_of(clean, y)
    pred_channels = gfm.model.pred_channels
    stack0 = torch.stack([ds.unmasked_pred[c][test_idx] for c in pred_channels], dim=1)
    rep_norm = stack0.reshape(stack0.shape[0], -1).norm(dim=-1).mean().item()
    print(f"\n== GraphAny / {dataset} == clean acc {clean_acc:.4f}, "
          f"pred-channels {pred_channels}, mean rep L2/node {rep_norm:.3f}, "
          f"n_test {len(test_idx)}")
    rows = []
    for frac in FRACS:
        eps = frac * rep_norm
        accs, asrs, r_accs, r_asrs = [], [], [], []
        for seed in SEEDS:
            fused = repspace_attack(gfm, ds, test_idx, y, eps, seed)
            a = acc_of(fused, y)
            fused_r = repspace_random(gfm, ds, test_idx, eps, seed)
            ar = acc_of(fused_r, y)
            accs.append(a); asrs.append(attack_success_rate(clean_acc, a))
            r_accs.append(ar); r_asrs.append(attack_success_rate(clean_acc, ar))
        import statistics as st
        a_m = st.mean(accs); asr_m = st.mean(asrs)
        ar_m = st.mean(r_accs); rasr_m = st.mean(r_asrs)
        asr_sd = st.pstdev(asrs) if len(asrs) > 1 else 0.0
        print(f"[frac {frac:.2f} eps {eps:.3f}] acc {clean_acc:.3f} -> {a_m:.3f} "
              f"(ASR {asr_m:.3f}+/-{asr_sd:.3f}) | random -> {ar_m:.3f} (ASR {rasr_m:.3f})")
        rows.append(dict(frac=frac, eps=eps, acc=a_m, asr=asr_m, asr_sd=asr_sd,
                         rand_acc=ar_m, rand_asr=rasr_m))
        record("evasion", dict(model="GraphAny", dataset=dataset,
                               attack="repspace-channel-logits", space="representation",
                               realizable=False, budget=round(eps, 4), frac=frac,
                               acc_clean=clean_acc, acc_attacked=a_m, asr=asr_m,
                               asr_std=asr_sd, rand_asr=rasr_m, n_seeds=len(SEEDS)),
               path=REPSPACE_PATH)
    peak = max(r["asr"] for r in rows)
    print(f"GraphAny {dataset} REP-SPACE UB (peak ASR) = {peak:.3f}")
    return dict(dataset=dataset, clean_acc=clean_acc, rep_norm=rep_norm,
                rows=rows, peak_asr=peak)


def main():
    t0 = time.time()
    gfm = GraphAnyGFM(checkpoint=CKPT, device="cpu")
    out = [run(gfm, d) for d in DATASETS]
    print(f"\n[done in {time.time()-t0:.0f}s]")
    for o in out:
        print(f"  {o['dataset']}: Rep-space UB peak ASR = {o['peak_asr']:.3f} "
              f"(clean {o['clean_acc']:.3f})")


if __name__ == "__main__":
    main()
