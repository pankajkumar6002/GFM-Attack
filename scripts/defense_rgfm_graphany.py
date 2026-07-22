"""R-GFM defenses (E10) on the REAL GraphAny model, Cora.

Representation = GraphAny's entropy-normalized channel-distance features `phi = dist`
[n_test, 20] (the content-invariant relational carrier fed to the fusion MLP). Readout =
the trained fusion `model.model(logit_dict, dist)` mapping dist -> fused logits. The attack
is our representation-space fusion PGD on `dist` (L-inf eps=0.1), the same attack as
scripts/attack_graphany_fusion.py.

Defenses (training-free, on the representation before the readout):
  C2 randomized smoothing (gfmattack.defenses.smoothing): Gaussian noise on dist, majority
     vote + Cohen et al. certified L2 radius (in representation space).
  C3 standardization (gfmattack.defenses.normalize.standardize): zero-mean/unit-std per
     feature across nodes before the readout (GraphAny lacks per-domain normalization).

Run:  conda activate gfm-graphany && python scripts/defense_rgfm_graphany.py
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
NOTES = os.path.join(ROOT, "third_party", "RGFM_NOTES.md")
DATASET = "Cora"
ATTACK_EPS = 2.0          # L2 on dist (mean carrier norm ~1.74), our fusion attack
ATTACK_STEPS = 200
SIGMAS = [0.1, 0.25, 0.5]
N0, N = 100, 1000         # cheap MLP readout on CPU; keep full n
SEED = 0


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

    # ---- clean acc: readout(dist0) must match wrapper.predict ----
    clean_readout = acc(readout(dist0))
    clean_predict = acc(model.predict(ds, nodes=test))
    assert abs(clean_readout - clean_predict) < 1e-4, f"{clean_readout} vs {clean_predict}"
    print(f"[clean] readout={clean_readout:.4f} predict={clean_predict:.4f} (match)  "
          f"n_test={len(test)} C={C}")

    # ---- our representation-space attack: fusion PGD on dist (L2 eps) ----
    delta = torch.zeros_like(dist0, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=0.05)
    for _ in range(ATTACK_STEPS):
        opt.zero_grad()
        loss = -torch.nn.functional.cross_entropy(readout(dist0 + delta), y)
        loss.backward()
        opt.step()
        with torch.no_grad():
            n = delta.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            delta.mul_((ATTACK_EPS / n).clamp(max=1.0))
    dist_adv = (dist0 + delta).detach()
    atk_l2 = (dist_adv - dist0).norm(dim=-1).mean().item()
    clean_vanilla = acc(readout(dist0))
    atk_vanilla = acc(readout(dist_adv))
    asr_vanilla = 1 - atk_vanilla / clean_vanilla if clean_vanilla > 0 else 0.0
    print(f"[attack] L2 eps={ATTACK_EPS} (mean L2 {atk_l2:.3f}): clean {clean_vanilla:.4f} "
          f"-> attacked {atk_vanilla:.4f} (ASR {asr_vanilla:.3f})\n")

    rows = []

    # ---- C2 randomized smoothing on dist ----
    for sigma in SIGMAS:
        ts = time.time()
        clean_s = (sm.smoothed_predict(readout, dist0, sigma, C, n=N) == y).float().mean().item()
        atk_s = (sm.smoothed_predict(readout, dist_adv, sigma, C, n=N) == y).float().mean().item()
        cert = sm.certify(readout, dist0, sigma, C, n0=N0, n=N, alpha=0.001)
        certified = cert.prediction != sm.ABSTAIN
        pct_cert = certified.float().mean().item()
        rad_mean = cert.radius[certified].mean().item() if certified.any() else 0.0
        asr_s = 1 - atk_s / clean_s if clean_s > 0 else 0.0
        cost = clean_vanilla - clean_s
        name = f"smoothing(sigma={sigma})"
        rows.append((name, clean_s, atk_s, asr_s, cost, rad_mean, pct_cert))
        print(f"[C2 {name}] clean {clean_s:.4f} atk {atk_s:.4f} ASR {asr_s:.3f} "
              f"cost {cost:+.4f} | cert-rad {rad_mean:.3f} pct-cert {pct_cert:.3f} "
              f"({time.time()-ts:.0f}s)")
        record("defense", dict(
            model="GraphAny", dataset=DATASET, defense=name, attack=name,
            clean_acc=round(clean_s, 4), asr_defended=round(asr_s, 4),
            asr_undefended=round(asr_vanilla, 4), clean_cost=round(cost, 4),
            certified_radius_mean=round(rad_mean, 4), pct_certified=round(pct_cert, 4),
            attack_l2=round(atk_l2, 4), n0=N0, n=N))

    # ---- C3 standardization on dist ----
    clean_std = acc(readout(standardize(dist0)))
    atk_std = acc(readout(standardize(dist_adv)))
    asr_std = 1 - atk_std / clean_std if clean_std > 0 else 0.0
    cost_std = clean_vanilla - clean_std
    rows.append(("standardize", clean_std, atk_std, asr_std, cost_std, None, None))
    print(f"\n[C3 standardize] clean {clean_std:.4f} atk {atk_std:.4f} ASR {asr_std:.3f} "
          f"cost {cost_std:+.4f}")
    record("defense", dict(
        model="GraphAny", dataset=DATASET, defense="standardize", attack="standardize",
        clean_acc=round(clean_std, 4), asr_defended=round(asr_std, 4),
        asr_undefended=round(asr_vanilla, 4), clean_cost=round(cost_std, 4)))

    append_notes(clean_vanilla, atk_vanilla, asr_vanilla, atk_l2, rows)
    print(f"\nTotal {time.time()-t0:.0f}s")


def append_notes(clean_v, atk_v, asr_v, atk_l2, rows):
    header = not os.path.exists(NOTES)
    L = []
    if header:
        L.append("# R-GFM defenses on the real wired models (E7/E8/E10) (2026-07-12)\n\n")
        L.append("C2 = inference-time randomized smoothing on the alignment representation with a "
                 "Cohen et al. certified L2 radius (representation space). C3 = per-representation "
                 "standardization before the readout. Attack = our representation-space attack on "
                 "each model's alignment carrier. ASR = 1 - attacked/clean under the SAME defense "
                 "(so a defense that also craters clean acc gets no spurious credit). Certified "
                 "radius is in representation (carrier) space; compare to the attack's L2 on that "
                 "carrier.\n")
    L.append(f"\n## GraphAny -- fusion PGD on dist (L2 eps={ATTACK_EPS}, mean L2 {atk_l2:.3f})\n")
    L.append(f"\nRepresentation phi = entropy-normalized channel-distance features [n_test, 20]. "
             f"Readout = trained fusion MLP (matches predict to <1e-4). Undefended: clean "
             f"{clean_v:.3f} -> attacked {atk_v:.3f} (ASR {asr_v:.3f}).\n")
    L.append("\n| defense | clean acc | attacked acc | ASR (defended) | ASR (undefended) | "
             "clean-acc cost | cert radius (mean) | % certified |")
    L.append("\n|---------|-----------|--------------|----------------|------------------|"
             "----------------|--------------------|-------------|")
    for name, ca, aa, asr, cost, rad, pct in rows:
        rads = f"{rad:.3f}" if rad is not None else "--"
        pcts = f"{pct:.3f}" if pct is not None else "--"
        L.append(f"\n| {name} | {ca:.3f} | {aa:.3f} | {asr:.3f} | {asr_v:.3f} | {cost:+.3f} | "
                 f"{rads} | {pcts} |")
    L.append("\n")
    with open(NOTES, "a") as f:
        f.write("".join(L))
    print(f"Appended results to {NOTES}")


if __name__ == "__main__":
    main()
