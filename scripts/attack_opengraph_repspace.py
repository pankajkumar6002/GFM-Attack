"""Representation-space UPPER BOUND for OpenGraph (Table 1 Rep. UB column).

Referee item 11: OpenGraph's INPUT-space (edge) attack is weak (~0.02-0.30), which
leaves two worlds indistinguishable -- (a) the alignment layer is robust, or (b) it
is fragile but the edge channel is a bad lever on it. This script settles it by
perturbing the ALIGNMENT REPRESENTATION the decoder reads DIRECTLY: the spectral
token matrix E = LN(U sqrt(S)+V sqrt(S)) smoothed by the TopoEncoder (this adapter's
phi), i.e. the [n, latdim] tokens the GraphTransformer consumes. We add a bounded
per-node L2 perturbation to the TEST-node token rows (class-prototype rows left
clean, mirroring the text node-emb UB), then read the REAL decoder = the pretrained
GraphTransformer + class-node scoring, averaged over 10 stochastic-anchor passes.

If the rep-space UB is HIGH, the alignment layer is fragile and the edge channel was
merely a weak lever (SUPPORTS the thesis). If LOW, the layer is genuinely robust.

Budget = per-node L2 as a fraction of the mean per-node token norm. Crafting
optimizes delta through the trained GraphTransformer with fresh random anchors per
step (so delta is robust to anchor sampling); a matched-L2 random baseline is run.

Run (gfm-hkuds env, GPU):  python scripts/attack_opengraph_repspace.py
"""
from __future__ import annotations

import os
import sys
import statistics as st
import time

import torch
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gfmattack.models.opengraph_wrapper import OpenGraphGFM
from gfmattack.eval.metrics import attack_success_rate
from gfmattack.eval.results import record

CKPT = os.path.join(REPO, "third_party", "OpenGraph", "Models", "pretrn_gen1.mod")
REPSPACE_PATH = os.path.join(REPO, "results", "repspace_extra.json")
FRACS = [0.05, 0.10, 0.20, 0.40, 0.80]
STEPS = 150
CRAFT_PASSES = 4     # average the crafting loss over N anchor draws per step
EVAL_PASSES = 10     # match upstream 10-pass eval
SEEDS = [0, 1, 2]
DATASETS = ["cora", "citeseer"]


def project_rows_l2(delta, eps):
    n = delta.norm(dim=-1, keepdim=True)
    return delta * (eps / n.clamp_min(1e-12)).clamp(max=1.0)


def clean_topo(gfm, handler):
    adj, proj = gfm._adj_and_proj(handler)
    with torch.no_grad():
        topo = gfm.model.topoEncoder(adj, proj()).to(gfm.device)
    return topo.detach()


def eval_acc(gfm, topo, test_idx, y, class_num, passes=EVAL_PASSES):
    accs = []
    with torch.no_grad():
        for _ in range(passes):
            final = gfm.model.graphTransformer(topo)
            logits = final[test_idx] @ final[-class_num:].T
            accs.append((logits.argmax(-1) == y).float().mean().item())
    return sum(accs) / len(accs)


def craft(gfm, topo0, test_idx, y, class_num, eps, seed, steps=STEPS):
    torch.manual_seed(seed)
    delta = torch.zeros(len(test_idx), topo0.shape[1], device=gfm.device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.15)
    for _ in range(steps):
        opt.zero_grad()
        topo = topo0.clone()
        topo[test_idx] = topo0[test_idx] + delta
        loss = 0.0
        for _ in range(CRAFT_PASSES):
            final = gfm.model.graphTransformer(topo)
            logits = final[test_idx] @ final[-class_num:].T
            loss = loss - F.cross_entropy(logits, y)
        (loss / CRAFT_PASSES).backward()
        opt.step()
        with torch.no_grad():
            delta.data = project_rows_l2(delta.data, eps)
    return delta.detach()


def run(gfm, dataset):
    handler = gfm._resolve(dataset)
    class_num = gfm.args.class_num
    test_idx = gfm.test_nodes(dataset)
    y = gfm.labels(dataset, nodes=test_idx)
    topo0 = clean_topo(gfm, handler)
    rep_norm = topo0[test_idx].norm(dim=-1).mean().item()
    clean_acc = eval_acc(gfm, topo0, test_idx, y, class_num)
    print(f"\n== OpenGraph / {dataset} == clean acc {clean_acc:.4f}, C={class_num}, "
          f"n_test {len(test_idx)}, mean token L2/node {rep_norm:.3f}")
    rows = []
    for frac in FRACS:
        eps = frac * rep_norm
        accs, asrs, r_accs, r_asrs = [], [], [], []
        for seed in SEEDS:
            delta = craft(gfm, topo0, test_idx, y, class_num, eps, seed)
            topo = topo0.clone(); topo[test_idx] = topo0[test_idx] + delta
            a = eval_acc(gfm, topo, test_idx, y, class_num)
            # matched-L2 random
            g = torch.Generator(device="cpu").manual_seed(1000 + seed)
            r = torch.randn(len(test_idx), topo0.shape[1], generator=g).to(gfm.device)
            r = project_rows_l2(r, eps)
            topo_r = topo0.clone(); topo_r[test_idx] = topo0[test_idx] + r
            ar = eval_acc(gfm, topo_r, test_idx, y, class_num)
            accs.append(a); asrs.append(attack_success_rate(clean_acc, a))
            r_accs.append(ar); r_asrs.append(attack_success_rate(clean_acc, ar))
        a_m, asr_m = st.mean(accs), st.mean(asrs)
        asr_sd = st.pstdev(asrs) if len(asrs) > 1 else 0.0
        ar_m, rasr_m = st.mean(r_accs), st.mean(r_asrs)
        print(f"[frac {frac:.2f} eps {eps:.3f}] acc {clean_acc:.3f} -> {a_m:.3f} "
              f"(ASR {asr_m:.3f}+/-{asr_sd:.3f}) | random -> {ar_m:.3f} (ASR {rasr_m:.3f})")
        rows.append(dict(frac=frac, eps=eps, acc=a_m, asr=asr_m, asr_sd=asr_sd,
                         rand_acc=ar_m, rand_asr=rasr_m))
        record("evasion", dict(model="OpenGraph", dataset=dataset,
                               attack="repspace-token", space="representation",
                               realizable=False, budget=round(eps, 4), frac=frac,
                               acc_clean=clean_acc, acc_attacked=a_m, asr=asr_m,
                               asr_std=asr_sd, rand_asr=rasr_m, n_seeds=len(SEEDS)),
               path=REPSPACE_PATH)
    peak = max(r["asr"] for r in rows)
    print(f"OpenGraph {dataset} REP-SPACE UB (peak ASR) = {peak:.3f}")
    return dict(dataset=dataset, clean_acc=clean_acc, rep_norm=rep_norm,
                rows=rows, peak_asr=peak)


def main():
    t0 = time.time()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    gfm = OpenGraphGFM(checkpoint=CKPT, device=dev)
    out = [run(gfm, d) for d in DATASETS]
    print(f"\n[done in {time.time()-t0:.0f}s]")
    for o in out:
        print(f"  {o['dataset']}: Rep-space UB peak ASR = {o['peak_asr']:.3f} "
              f"(clean {o['clean_acc']:.3f})")


if __name__ == "__main__":
    main()
