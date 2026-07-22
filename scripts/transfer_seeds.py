"""TASK B (review3 item 3): seeded budget-matched cross-domain transfer.

Table 2 (generic full-embedding vector vs shared-subspace/Phi-targeted vector, crafted on
Cora, applied to Cora/Citeseer/PubMed) is the SOLE evidence for the cross-domain
differentiator and is currently ONE crafted vector -- no seeds, no CIs. The load-bearing
claim is "the shared subspace transfers ~4x better to far-domain PubMed" (~0.22 vs ~0.06 at
budget 2.68). Small absolute numbers, so a CI could swallow the gap.

This re-runs it with several seeds, varying the crafting INIT (random start for the universal
vector) so each seed lands in a different optimizer basin, and reports mean +/- std for every
cell at budgets 1.34 and 2.68. Faithful: same ZeroG real cosine decoder, same L2 budgets,
same top-16 Phi subspace, same matched-L2 random control as scripts/baseline_e2e_vs_phi.py;
only the init is seeded.

Writes results/transfer_seeds.json (NOT results.json). Edits no .tex.
"""
from __future__ import annotations

import json
import os
import sys
import statistics as st

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gfmattack.models.zerog_wrapper import ZeroGGFM
from scripts.transfer_e2 import ZeroGDomain, project_l2, acc

OUT = os.path.join(ROOT, "results", "transfer_seeds.json")
SOURCE = "Cora"
DOMAINS = ["Cora", "Citeseer", "Pubmed"]
K_PHI = 16
STEPS = 300
SEEDS = [0, 1, 2]
FRACS = [1.0, 2.0]  # eps ~ 1.34 and ~2.68 (frac * mean node-dec norm)


def phi_subspace(dom, k):
    c = dom.node_dec - dom.node_dec.mean(0, keepdim=True)
    _, _, Vh = torch.linalg.svd(c, full_matrices=False)
    return Vh[:k].t()  # [768, k]


def craft_universal_dec(dom, eps, P=None, steps=STEPS, seed=0):
    """One universal vector u (added to every node's decision rep) maximizing source CE.
    Random per-seed init (projected into the ball / subspace) so seeds differ; then Adam."""
    base, y, test = dom.node_dec, dom.y[dom.test], dom.test
    g = torch.Generator().manual_seed(1000 + seed)
    u0 = torch.randn(base.shape[1], generator=g)
    if P is not None:
        u0 = P @ (P.t() @ u0)
    u0 = project_l2(u0, eps * 0.5)  # start inside the ball, off-zero, seed-dependent
    u = u0.clone().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=max(eps, 1e-3) * 0.1)
    for _ in range(steps):
        opt.zero_grad()
        logits = dom.decode_from_dec(base + u)[test]
        (-F.cross_entropy(logits, y)).backward()
        opt.step()
        with torch.no_grad():
            if P is not None:
                u.data = P @ (P.t() @ u.data)
            u.data = project_l2(u.data, eps)
    return u.detach()


def eval_vec(doms, clean, u, seed):
    """Per-domain ASR for u and a matched-L2 random control (seeded)."""
    g = torch.Generator().manual_seed(seed)
    ur = torch.randn(u.shape, generator=g)
    ur = ur / ur.norm() * u.norm()
    asr, rnd = {}, {}
    for name, dom in doms.items():
        a = acc(dom.decode_from_dec(dom.node_dec + u), dom.y, dom.test)
        ar = acc(dom.decode_from_dec(dom.node_dec + ur), dom.y, dom.test)
        asr[name] = (clean[name] - a) / clean[name]
        rnd[name] = (clean[name] - ar) / clean[name]
    return asr, rnd


def msd(vals):
    return {"mean": round(st.mean(vals), 4),
            "std": round(st.pstdev(vals), 4) if len(vals) > 1 else 0.0,
            "n": len(vals), "raw": [round(v, 4) for v in vals]}


def main():
    gfm = ZeroGGFM(device="cpu", use_prompt_bp=True, if_norm=True, R=10)
    doms = {d: ZeroGDomain(gfm, d) for d in DOMAINS}
    clean = {}
    for name, dom in doms.items():
        real = dom.predict_real()
        a = acc(real, dom.y, dom.test)
        dev = (dom.decode_from_raw(dom.node_raw) - real).abs().max().item()
        assert dev < 1e-4, f"{name}: decode dev {dev:.2e}"
        clean[name] = a
        print(f"  clean {name:9s} acc {a:.4f}")
    src = doms[SOURCE]
    P = phi_subspace(src, K_PHI)
    norm_dec = src.node_dec.norm(dim=-1).mean().item()
    print(f"  mean node-dec norm {norm_dec:.4f}  (eps = frac * norm)")

    results = {}
    for frac in FRACS:
        eps = frac * norm_dec
        # collect per-seed cells
        gen = {d: [] for d in DOMAINS}
        phi = {d: [] for d in DOMAINS}
        rnd_g = {d: [] for d in DOMAINS}
        rnd_p = {d: [] for d in DOMAINS}
        for seed in SEEDS:
            ug = craft_universal_dec(src, eps, P=None, seed=seed)
            up = craft_universal_dec(src, eps, P=P, seed=seed)
            ag, rg = eval_vec(doms, clean, ug, seed)
            ap, rp = eval_vec(doms, clean, up, seed)
            for d in DOMAINS:
                gen[d].append(ag[d]); phi[d].append(ap[d])
                rnd_g[d].append(rg[d]); rnd_p[d].append(rp[d])
            print(f"  [frac {frac} eps {eps:.3f} seed {seed}] "
                  f"gen PubMed {ag['Pubmed']:.3f} | phi PubMed {ap['Pubmed']:.3f}")
        results[f"eps_{round(eps,4)}"] = {
            "frac": frac, "eps": round(eps, 4),
            "generic": {d: msd(gen[d]) for d in DOMAINS},
            "phi_targeted": {d: msd(phi[d]) for d in DOMAINS},
            "random_control": {d: msd(rnd_g[d]) for d in DOMAINS},
            "pubmed_shared_minus_generic": {
                "mean": round(st.mean(phi["Pubmed"]) - st.mean(gen["Pubmed"]), 4),
                # std of the paired per-seed difference (this is the CI-relevant quantity)
                "paired_diff_mean": round(st.mean([p - q for p, q in zip(phi["Pubmed"], gen["Pubmed"])]), 4),
                "paired_diff_std": round(st.pstdev([p - q for p, q in zip(phi["Pubmed"], gen["Pubmed"])]), 4)
                if len(SEEDS) > 1 else 0.0,
                "paired_diff_raw": [round(p - q, 4) for p, q in zip(phi["Pubmed"], gen["Pubmed"])],
            },
        }

    out = {
        "meta": {
            "task": "review3 item 3 -- seeded budget-matched cross-domain transfer (Table 2)",
            "model": "ZeroG", "source": SOURCE, "domains": DOMAINS,
            "clean_acc": {d: round(v, 4) for d, v in clean.items()},
            "k_phi": K_PHI, "steps": STEPS, "seeds": SEEDS,
            "note": "seed varies the universal-vector INIT (random start); mean/pstd over seeds. "
                    "generic = delta free in full 768-dim; phi_targeted = delta in top-16 shared "
                    "subspace. Same real ZeroG cosine decoder as baseline_e2e_vs_phi.py.",
        },
        "results": results,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[done] wrote {OUT}")


if __name__ == "__main__":
    main()
