"""Seeded (3-seed) re-run of the GraphAny adaptive-defense numbers for the compact
main-text defense table.

Same attack surface/budget as adaptive_defense_graphany.py: fusion PGD on the
entropy-normalized channel-distance features `dist`, per-node L2 eps=2.0. Reports
undefended / static / adaptive ASR and clean-under-defense for the two defenses that
appear in Table 4 (standardize C3, smoothing sigma=0.5 C2), mean +/- std over 3 seeds.
Writes to results/defbaseline_extra.json. Does NOT touch results.json.

Run: conda run -n gfm-graphany python scripts/defense_graphany_seeded.py
"""
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gfmattack.models.graphany_wrapper import GraphAnyGFM
from gfmattack.defenses import smoothing as sm
from gfmattack.defenses.normalize import standardize

CKPT = os.path.join(ROOT, "third_party", "GraphAny", "checkpoints", "graph_any_arxiv.pt")
OUT = os.path.join(ROOT, "results", "_defbaseline_graphany.json")
DATASET = "Cora"
ATTACK_EPS = 2.0
ATTACK_STEPS = 200
ATTACK_LR = 0.05
SIGMA = 0.5
EOT_K = 32
N_VOTE = 1000
SEEDS = [0, 1, 2]


def pgd_dist(readout, dist0, y, eps, steps, lr, transform=None, eot_sigma=None, eot_k=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    delta = torch.zeros_like(dist0, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = 0.0
        for _k in range(eot_k):
            inp = dist0 + delta
            if eot_sigma is not None:
                inp = inp + eot_sigma * torch.randn(dist0.shape, generator=g)
            if transform is not None:
                inp = transform(inp)
            loss = loss - torch.nn.functional.cross_entropy(readout(inp), y)
        (loss / eot_k).backward()
        opt.step()
        with torch.no_grad():
            n = delta.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            delta.mul_((eps / n).clamp(max=1.0))
    return (dist0 + delta).detach()


def main():
    t0 = time.time()
    model = GraphAnyGFM(CKPT, dataset_lookup="CoraCiteInference")
    ds = model.load_dataset(DATASET)
    test = model.test_nodes(ds).long()
    y = model.labels(ds, test)
    logit_dict = {c: p[test].clone() for c, p in ds.unmasked_pred.items()}
    dist0 = ds.dist[test].clone()
    C = next(iter(logit_dict.values())).shape[1]

    def readout(dist):
        fused, _ = model.model(logit_dict, dist=dist)
        return fused

    def acc(logits):
        return (logits.argmax(-1) == y).float().mean().item()

    def smoothed_acc(dist, sigma, seed):
        torch.manual_seed(seed)
        return (sm.smoothed_predict(readout, dist, sigma, C, n=N_VOTE) == y).float().mean().item()

    acc_und, asr_und = [], []
    std_clean, std_static, std_adaptive = [], [], []
    sm_clean, sm_static, sm_adaptive = [], [], []

    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)
        clean = acc(readout(dist0))

        dist_und = pgd_dist(readout, dist0, y, ATTACK_EPS, ATTACK_STEPS, ATTACK_LR, seed=seed)
        a_und = acc(readout(dist_und))
        acc_und.append(clean)
        asr_und.append(1 - a_und / clean)

        # C3 standardize
        c_std = acc(readout(standardize(dist0)))
        static_std = acc(readout(standardize(dist_und)))
        dist_adp = pgd_dist(readout, dist0, y, ATTACK_EPS, ATTACK_STEPS, ATTACK_LR,
                            transform=standardize, seed=seed)
        adp_std = acc(readout(standardize(dist_adp)))
        std_clean.append(c_std)
        std_static.append(1 - static_std / c_std)
        std_adaptive.append(1 - adp_std / c_std)

        # C2 smoothing sigma=0.5 EOT
        c_sm = smoothed_acc(dist0, SIGMA, seed)
        static_sm = smoothed_acc(dist_und, SIGMA, seed)
        dist_eot = pgd_dist(readout, dist0, y, ATTACK_EPS, ATTACK_STEPS, ATTACK_LR,
                            eot_sigma=SIGMA, eot_k=EOT_K, seed=seed)
        adp_sm = smoothed_acc(dist_eot, SIGMA, seed)
        sm_clean.append(c_sm)
        sm_static.append(1 - static_sm / c_sm)
        sm_adaptive.append(1 - adp_sm / c_sm)
        print(f"[seed {seed}] clean {clean:.3f} undef {asr_und[-1]:.3f} | "
              f"std stat {std_static[-1]:.3f} adp {std_adaptive[-1]:.3f} | "
              f"smooth stat {sm_static[-1]:.3f} adp {sm_adaptive[-1]:.3f}")

    ms = lambda xs: [round(float(np.mean(xs)), 4), round(float(np.std(xs)), 4)]
    payload = {
        "graphany_defense_seeded": {
            "meta": dict(
                model="GraphAny", dataset=DATASET, carrier="continuous (dist, 20d)",
                attack="fusion PGD on dist", budget_per_node_L2=ATTACK_EPS,
                steps=ATTACK_STEPS, eot_k=EOT_K, sigma=SIGMA, seeds=SEEDS, device="cpu",
                note=("ASR = 1 - atk_acc/clean_acc under the SAME defense; this is the "
                      "smaller fusion-dist budget (undefended ASR ~0.38), NOT the headline "
                      "L0/Linf feature-attack budget (ASR ~0.98)."),
            ),
            "clean_acc": ms(acc_und),
            "undefended_asr": ms(asr_und),
            "standardize": dict(clean_def=ms(std_clean), asr_static=ms(std_static),
                                asr_adaptive=ms(std_adaptive)),
            "smoothing_sigma0.5": dict(clean_def=ms(sm_clean), asr_static=ms(sm_static),
                                       asr_adaptive=ms(sm_adaptive)),
            "wall_s": round(time.time() - t0, 1),
        }
    }
    existing = {}
    if os.path.exists(OUT):
        with open(OUT) as f:
            existing = json.load(f)
    existing.update(payload)
    with open(OUT, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"\nWrote {OUT}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
