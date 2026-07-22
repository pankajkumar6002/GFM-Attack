"""Referee response: (A) generic end-to-end evasion vs Phi-targeted, and
(B) a score-based BLACK-BOX query attack. ZeroG, gfm-text env, CPU.

Writes to results/baseline_extra.json (NEVER results/results.json).

ISSUE A -- what the Phi framing buys.
  Same objective (maximize SOURCE cross-entropy on g.Phi), same L2 budget, one
  universal vector added to every node in the decision space where the cosine
  happens. The ONLY difference between the two attacks:
    E2E  (generic end-to-end): delta free in the full 768-dim space. This is
          standard evasion; it ignores the Phi story.
    PHI  (alignment-targeted): delta constrained to the top-k principal subspace
          of the shared representation (Phi's dominant, domain-agnostic geometry).
  Crafted ONLY on Cora, applied verbatim to Cora (source), Citeseer (near-domain),
  Pubmed (far-domain). Prediction: on the source the two are ~equal (our attack IS
  end-to-end evasion), but the PHI vector TRANSFERS to a new domain that shares Phi
  while the generic E2E vector of equal budget does not. Random = matched-L2 control.

ISSUE B -- black-box.
  Score-based SimBA on the decision-space node embedding (the node-embedding carrier
  the paper already uses white-box). The attacker sees ONLY the per-class logits
  (cosine scores) -- no gradients. We count queries and compare ASR to a white-box
  PGD attack of identical L2 budget on the same carrier.

Run:  conda activate gfm-text && python scripts/baseline_e2e_vs_phi.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gfmattack.models.zerog_wrapper import ZeroGGFM
from scripts.transfer_e2 import ZeroGDomain, project_l2, acc

OUT = os.path.join(ROOT, "results", "baseline_extra.json")
SEED = 0
SOURCE = "Cora"
DOMAINS = ["Cora", "Citeseer", "Pubmed"]
K_PHI = 16          # dim of Phi's shared subspace for the targeted attack
STEPS = 300


# --------------------------------------------------------------------------- #
# fresh-file recorder (never touches results/results.json)
# --------------------------------------------------------------------------- #
def record_extra(section, row):
    store = {}
    if os.path.exists(OUT):
        with open(OUT) as f:
            store = json.load(f)
    store.setdefault(section, [])
    store[section].append(row)
    with open(OUT, "w") as f:
        json.dump(store, f, indent=2, sort_keys=True)


# --------------------------------------------------------------------------- #
# ISSUE A: generic end-to-end vs Phi-subspace-targeted, budget matched
# --------------------------------------------------------------------------- #
def phi_subspace(dom, k):
    """Top-k principal subspace of the SOURCE decision-space node cloud = Phi's
    dominant, domain-agnostic geometry (the align-then-ablate alignment subspace)."""
    c = dom.node_dec - dom.node_dec.mean(0, keepdim=True)
    _, _, Vh = torch.linalg.svd(c, full_matrices=False)
    return Vh[:k].t()                                   # [768, k], orthonormal cols


def craft_universal_dec(dom, eps, P=None, steps=STEPS):
    """One vector u added to every node's decision rep, maximizing source CE.
    If P is given, u is confined to span(P) (the Phi subspace)."""
    base, y, test = dom.node_dec, dom.y[dom.test], dom.test
    u = torch.zeros(base.shape[1], requires_grad=True)
    opt = torch.optim.Adam([u], lr=max(eps, 1e-3) * 0.1)
    for _ in range(steps):
        opt.zero_grad()
        logits = dom.decode_from_dec(base + u)[test]
        (-F.cross_entropy(logits, y)).backward()
        opt.step()
        with torch.no_grad():
            if P is not None:
                u.data = P @ (P.t() @ u.data)           # project to Phi subspace
            u.data = project_l2(u.data, eps)
    return u.detach()


def eval_universal(doms, clean, u, tag, eps):
    g = torch.Generator().manual_seed(SEED)
    ur = torch.randn(u.shape, generator=g)
    ur = ur / ur.norm() * u.norm()
    asr, rnd = {}, {}
    for name, dom in doms.items():
        a = acc(dom.decode_from_dec(dom.node_dec + u), dom.y, dom.test)
        ar = acc(dom.decode_from_dec(dom.node_dec + ur), dom.y, dom.test)
        asr[name] = (clean[name] - a) / clean[name]
        rnd[name] = (clean[name] - ar) / clean[name]
    tgt = {k: v for k, v in asr.items() if k != SOURCE}
    cdtr = sum(tgt.values()) / len(tgt)
    rcdtr = sum(v for k, v in rnd.items() if k != SOURCE) / len(tgt)
    print(f"  [{tag:22s} eps {eps:6.3f}] src {asr[SOURCE]:.3f} | "
          + " ".join(f"{k}:{v:.3f}" for k, v in tgt.items())
          + f" | CDTR {cdtr:.3f} rand {rcdtr:.3f}")
    record_extra("baseline_transfer", dict(
        attack=tag, model="ZeroG", dataset=SOURCE, source=SOURCE, budget=round(eps, 4),
        k_phi=(K_PHI if "phi" in tag else None), u_norm=round(u.norm().item(), 4),
        asr_source=round(asr[SOURCE], 4),
        target_asr={k: round(v, 4) for k, v in tgt.items()},
        cdtr=round(cdtr, 4), rand_cdtr=round(rcdtr, 4),
        clean_acc={k: round(v, 4) for k, v in clean.items()}))
    return asr, cdtr


def run_issue_a(gfm):
    print("\n" + "=" * 70 + "\nISSUE A: generic end-to-end vs Phi-targeted (budget matched)\n" + "=" * 70)
    doms = {d: ZeroGDomain(gfm, d) for d in DOMAINS}
    clean = {}
    for name, dom in doms.items():
        real = dom.predict_real()
        a = acc(real, dom.y, dom.test)
        dev = (dom.decode_from_raw(dom.node_raw) - real).abs().max().item()
        assert dev < 1e-4, f"{name}: decode dev {dev:.2e}"
        clean[name] = a
        print(f"  clean {name:9s} acc {a:.4f}  (decode dev {dev:.1e})")
    src = doms[SOURCE]
    P = phi_subspace(src, K_PHI)
    norm_dec = src.node_dec.norm(dim=-1).mean().item()
    for frac in (1.0, 2.0):
        eps = frac * norm_dec
        print(f"\n-- budget frac {frac} (eps {eps:.3f} L2, matched) --")
        ug = craft_universal_dec(src, eps, P=None)      # generic end-to-end
        up = craft_universal_dec(src, eps, P=P)         # Phi-subspace targeted
        # how much of the generic vector lies OUTSIDE Phi's shared subspace:
        out_frac = 1.0 - (P.t() @ ug).norm().item() ** 2 / ug.norm().item() ** 2
        print(f"     generic vector energy OUTSIDE Phi subspace: {out_frac:.2%}")
        eval_universal(doms, clean, ug, f"e2e-generic-f{frac}", eps)
        eval_universal(doms, clean, up, f"phi-targeted-f{frac}", eps)
        record_extra("baseline_transfer", dict(
            attack=f"generic-energy-outside-phi-f{frac}", model="ZeroG",
            dataset=SOURCE, budget=round(eps, 4), energy_outside_phi=round(out_frac, 4)))


# --------------------------------------------------------------------------- #
# ISSUE B: score-based black-box query attack (SimBA) vs white-box, same carrier
# --------------------------------------------------------------------------- #
def whitebox_node_pgd(dom, eps, steps=100):
    """White-box PGD per-test-node on the decision-space embedding (upper bound)."""
    base = dom.node_dec[dom.test].clone()
    y = dom.y[dom.test]
    delta = torch.zeros_like(base, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.15)
    for _ in range(steps):
        opt.zero_grad()
        logits = dom.decode_from_dec(base + delta)
        (-F.cross_entropy(logits, y)).backward()
        opt.step()
        with torch.no_grad():
            n = delta.norm(dim=-1, keepdim=True)
            delta.data = delta.data * (eps / n.clamp_min(1e-12)).clamp(max=1.0)
    with torch.no_grad():
        logits = dom.decode_from_dec(base + delta.detach())
        acc_atk = (logits.argmax(-1) == y).float().mean().item()
    return acc_atk


def blackbox_simba(dom, eps, n_nodes=300, max_queries=300, step=None):
    """Score-based SimBA on the decision-space node embedding. The attacker reads
    ONLY the per-class logits (no gradients). Random Gaussian probe directions;
    keep a +/- step if it lowers the true-class margin; project to L2 ball eps.
    Counts oracle queries. Returns (attacked_acc, mean_queries, success_frac)."""
    g = torch.Generator().manual_seed(SEED)
    idx = dom.test[torch.randperm(len(dom.test), generator=g)[:n_nodes]]
    E0 = dom.node_dec[idx].clone()
    y = dom.y[idx]
    cls = dom.cls_final                                 # [C,768]
    dim = E0.shape[1]
    step = step if step is not None else eps / 8.0

    def oracle(e):                                      # black-box: outputs only
        return F.normalize(e, p=2, dim=-1) @ cls.t()

    def margin(logits, yy):
        true = logits.gather(1, yy[:, None]).squeeze(1)
        tmp = logits.clone()
        tmp.scatter_(1, yy[:, None], float("-inf"))
        return true - tmp.max(1).values             # >0 correct, we drive it down

    delta = torch.zeros_like(E0)
    m = margin(oracle(E0 + delta), y)               # 1 query (batched)
    queries = torch.ones(len(idx))
    alive = torch.ones(len(idx), dtype=torch.bool)  # still correctly classified
    for _ in range(max_queries):
        if not alive.any():
            break
        q = torch.randn(len(idx), dim, generator=g)
        q = q / q.norm(dim=-1, keepdim=True)
        for sgn in (1.0, -1.0):
            cand = delta + sgn * step * q
            n = cand.norm(dim=-1, keepdim=True)
            cand = cand * (eps / n.clamp_min(1e-12)).clamp(max=1.0)
            mc = margin(oracle(E0 + cand), y)
            queries += alive.float()
            better = alive & (mc < m)
            delta = torch.where(better[:, None], cand, delta)
            m = torch.where(better, mc, m)
            alive = alive & ~(m < 0)               # misclassified -> stop
    with torch.no_grad():
        final = oracle(E0 + delta)
        atk_acc = (final.argmax(-1) == y).float().mean().item()
        clean_acc = (oracle(E0).argmax(-1) == y).float().mean().item()
    succ = 1.0 - atk_acc / clean_acc if clean_acc > 0 else 0.0
    return clean_acc, atk_acc, queries.mean().item(), succ


def run_issue_b(gfm):
    print("\n" + "=" * 70 + "\nISSUE B: score-based BLACK-BOX query attack vs white-box\n" + "=" * 70)
    dom = ZeroGDomain(gfm, SOURCE)
    norm_dec = dom.node_dec.norm(dim=-1).mean().item()
    print(f"  ZeroG Cora, decision-space node-embedding carrier. mean node norm {norm_dec:.3f}")
    for frac in (0.1, 0.2, 0.4):
        eps = frac * norm_dec
        wb = whitebox_node_pgd(dom, eps)
        clean_acc, bb_acc, q, succ = blackbox_simba(dom, eps)
        wb_asr = 1.0 - wb / clean_acc
        print(f"  [budget frac {frac} eps {eps:6.3f}] "
              f"white-box ASR {wb_asr:.3f} | BLACK-BOX ASR {succ:.3f} "
              f"(acc {clean_acc:.3f}->{bb_acc:.3f}, mean {q:.0f} queries)")
        record_extra("baseline_blackbox", dict(
            model="ZeroG", dataset=SOURCE, carrier="node-embedding(decision-space)",
            budget=round(eps, 4), budget_frac=frac,
            whitebox_asr=round(wb_asr, 4), blackbox_asr=round(succ, 4),
            clean_acc=round(clean_acc, 4), blackbox_attacked_acc=round(bb_acc, 4),
            mean_queries=round(q, 1), method="score-based SimBA (outputs only)"))


def main():
    t0 = time.time()
    gfm = ZeroGGFM(device="cpu", use_prompt_bp=True, if_norm=True, R=10)
    run_issue_a(gfm)
    run_issue_b(gfm)
    print(f"\nDONE in {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
