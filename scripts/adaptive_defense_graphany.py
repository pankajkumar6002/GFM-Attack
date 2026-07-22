"""ADAPTIVE-attack stress test of the GraphAny defenses.

A non-adaptive defense that lowers ASR can be broken by an attacker who KNOWS the defense.
Here we take the two GraphAny inference-time defenses that lowered ASR in E10
(scripts/defense_rgfm_graphany.py) and build an attacker that optimizes THROUGH the defense,
holding the SAME attack surface and budget so the three numbers are directly comparable:

  representation phi = GraphAny's entropy-normalized channel-distance features dist [n_test,20]
  readout           = trained fusion MLP  model.model(logit_dict, dist) -> fused logits
  budget            = per-node L2 eps=2.0 on dist (identical to E10)

C3 standardize (our strongest, static ASR 0.377 -> 0.107):
  ADAPTIVE attack maximizes CE(readout(standardize(dist0 + delta)), y). Standardize is
  (x - mean)/std per feature across nodes -- pure torch, differentiable -- so the attacker
  gets gradients that account for the mean/std cancellation the NON-adaptive attack rode on.

C2 smoothing (static ASR 0.377 -> 0.187 at sigma=0.5):
  ADAPTIVE attack is EOT (expectation over transformations): each step averages the gradient
  of CE(readout(dist0 + delta + noise_k), y) over K Gaussian noise draws at the defense sigma,
  so the perturbation is optimized against the smoothed decision, not a single clean pass.

For each defense we report: undefended ASR | static-defense ASR (non-adaptive attack, defended
eval) | adaptive-attack-vs-defense ASR. Honest verdict: if the defended ASR under the adaptive
attacker climbs back toward undefended, the defense only worked against a naive attacker.

Run:  conda activate gfm-graphany && python scripts/adaptive_defense_graphany.py
"""
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gfmattack.models.graphany_wrapper import GraphAnyGFM
from gfmattack.defenses import smoothing as sm
from gfmattack.defenses.normalize import standardize
from gfmattack.eval.results import record

CKPT = os.path.join(ROOT, "third_party", "GraphAny", "checkpoints", "graph_any_arxiv.pt")
NOTES = os.path.join(ROOT, "third_party", "DEFENSES_NOTES.md")
DATASET = "Cora"
ATTACK_EPS = 2.0          # per-node L2 on dist (matches E10 static-defense run)
ATTACK_STEPS = 200
ATTACK_LR = 0.05
SIGMAS = [0.1, 0.25, 0.5]
EOT_K = 32                # noise samples averaged per gradient step (EOT)
N0, N = 100, 1000         # smoothing MC votes for eval (matches E10)
SEED = 0


def pgd_dist(readout, dist0, y, eps, steps, lr, transform=None, eot_sigma=None, eot_k=1,
             seed=0):
    """L2-projected PGD on dist. `transform` (differentiable) is applied before the readout
    for a defense-aware attack; `eot_sigma` adds K Gaussian draws per step (EOT)."""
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
    torch.manual_seed(SEED)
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

    def smoothed_acc(dist, sigma):
        return (sm.smoothed_predict(readout, dist, sigma, C, n=N) == y).float().mean().item()

    clean = acc(readout(dist0))
    print(f"[clean] acc={clean:.4f}  n_test={len(test)} C={C}\n")

    # ---- baseline (undefended) attack: plain readout, no defense ----
    dist_und = pgd_dist(readout, dist0, y, ATTACK_EPS, ATTACK_STEPS, ATTACK_LR)
    atk_und = acc(readout(dist_und))
    asr_und = 1 - atk_und / clean
    print(f"[undefended] clean {clean:.4f} -> attacked {atk_und:.4f}  ASR {asr_und:.3f}\n")

    rows = []  # (defense, undef_asr, static_asr, adaptive_asr, clean_def, extra)

    # ================= C3 standardize =================
    clean_std = acc(readout(standardize(dist0)))
    # static: NON-adaptive attack (dist_und), evaluate through standardize
    static_std = acc(readout(standardize(dist_und)))
    asr_static_std = 1 - static_std / clean_std
    # adaptive: optimize through standardize
    dist_adp = pgd_dist(readout, dist0, y, ATTACK_EPS, ATTACK_STEPS, ATTACK_LR,
                        transform=standardize)
    adp_std = acc(readout(standardize(dist_adp)))
    asr_adp_std = 1 - adp_std / clean_std
    print(f"[C3 standardize] clean {clean_std:.4f} | static-def ASR {asr_static_std:.3f} "
          f"(atk {static_std:.4f}) | ADAPTIVE ASR {asr_adp_std:.3f} (atk {adp_std:.4f})")
    rows.append(("standardize", asr_und, asr_static_std, asr_adp_std, clean_std, ""))
    record("defense", dict(
        model="GraphAny", dataset=DATASET, defense="standardize",
        attack="adaptive-vs-standardize", budget=ATTACK_EPS,
        clean_acc=round(clean_std, 4), asr_undefended=round(asr_und, 4),
        asr_defended_static=round(asr_static_std, 4),
        asr_defended_adaptive=round(asr_adp_std, 4), n_test=int(len(test))))

    # ================= C2 smoothing (EOT) =================
    for sigma in SIGMAS:
        ts = time.time()
        clean_s = smoothed_acc(dist0, sigma)
        # static: NON-adaptive attack, evaluate through smoothing
        static_s = smoothed_acc(dist_und, sigma)
        asr_static_s = 1 - static_s / clean_s
        # adaptive: EOT attack at this sigma, evaluate through smoothing
        dist_eot = pgd_dist(readout, dist0, y, ATTACK_EPS, ATTACK_STEPS, ATTACK_LR,
                            eot_sigma=sigma, eot_k=EOT_K)
        adp_s = smoothed_acc(dist_eot, sigma)
        asr_adp_s = 1 - adp_s / clean_s
        name = f"smoothing(sigma={sigma})"
        print(f"[C2 {name}] clean {clean_s:.4f} | static-def ASR {asr_static_s:.3f} "
              f"(atk {static_s:.4f}) | ADAPTIVE(EOT K={EOT_K}) ASR {asr_adp_s:.3f} "
              f"(atk {adp_s:.4f}) ({time.time()-ts:.0f}s)")
        rows.append((name, asr_und, asr_static_s, asr_adp_s, clean_s, f"EOT K={EOT_K}"))
        record("defense", dict(
            model="GraphAny", dataset=DATASET, defense=name,
            attack=f"adaptive-eot-vs-{name}", budget=ATTACK_EPS,
            clean_acc=round(clean_s, 4), asr_undefended=round(asr_und, 4),
            asr_defended_static=round(asr_static_s, 4),
            asr_defended_adaptive=round(asr_adp_s, 4), eot_k=EOT_K, n=N,
            n_test=int(len(test))))

    append_notes(clean, asr_und, rows)
    print(f"\nTotal {time.time()-t0:.0f}s")


def append_notes(clean, asr_und, rows):
    L = []
    L.append("\n## ADAPTIVE-attack stress test (does the defense survive a defense-aware "
             "attacker?) (2026-07-12)\n")
    L.append(f"\nSame attack surface/budget as E10 (fusion PGD on dist, per-node L2 eps="
             f"{ATTACK_EPS}). UNDEFENDED = attack the plain readout. STATIC-DEF = the SAME "
             f"non-adaptive perturbation, evaluated through the defense (the E10 number). "
             f"ADAPTIVE = attacker optimizes THROUGH the defense: C3 differentiates through "
             f"standardize; C2 uses EOT (K={EOT_K} noise draws averaged per step) at the "
             f"defense sigma. Clean acc {clean:.3f}, undefended ASR {asr_und:.3f}. GraphAny, "
             f"Cora, arxiv ckpt, CPU.\n")
    L.append("\n| defense | clean acc (def) | undefended ASR | static-def ASR | "
             "ADAPTIVE ASR | verdict |")
    L.append("\n|---------|-----------------|----------------|----------------|"
             "--------------|---------|")
    for name, au, ast, aad, cdef, extra in rows:
        # verdict: broken if adaptive recovers most of the gap the static defense removed
        removed = au - ast
        recovered = aad - ast
        frac = recovered / removed if removed > 1e-6 else 0.0
        if aad >= au - 0.03:
            v = "BROKEN (fully recovered)"
        elif frac >= 0.5:
            v = f"weak (recovers {frac*100:.0f}% of gap)"
        elif aad <= ast + 0.03:
            v = "SURVIVES"
        else:
            v = f"partial ({frac*100:.0f}% of gap)"
        tag = f" {extra}" if extra else ""
        L.append(f"\n| {name}{tag} | {cdef:.3f} | {au:.3f} | {ast:.3f} | {aad:.3f} | {v} |")
    L.append("\n")
    with open(NOTES, "a") as f:
        f.write("".join(L))
    print(f"Appended results to {NOTES}")


if __name__ == "__main__":
    main()
