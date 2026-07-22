"""A3 (ablation battery, headline causal): rank dose-response on GraphAny's dist.

Ablate rank 1..k of the alignment subspace P (right singular vectors of GraphAny's
entropy-normalized channel-distance features `dist`, the content-invariant relational
carrier) and watch the mediated fraction climb as more of P is removed. A graded
collapse (mediated -> ~1 only after enough of the subspace is ablated) is the causal
signature that the attack is routed through the alignment representation, not a
diffuse effect.

Reuses the validated white-box FEATURE attack from scripts/attack_graphany_feature.py:
X-space L-inf PGD, re-evaluated on GraphAny's real pipeline. decode = fuse the CLEAN
prediction channels with a given dist (isolates the phi/dist pathway), exactly as in
that script's causal block.

Run:  conda activate gfm-graphany && python scripts/ablation_a3_dose.py
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gfmattack.models.graphany_wrapper import GraphAnyGFM
from gfmattack.causal.align_then_ablate import dose_response, align_then_ablate
from gfmattack.eval.results import record
from scripts.attack_graphany_feature import TorchPipeline, pgd_feature_attack, real_eval

CKPT = os.path.join(ROOT, "third_party", "GraphAny", "checkpoints", "graph_any_arxiv.pt")
EPS = 0.2
N_STEPS = 60
RANKS = [1, 2, 3, 4, 6, 8, 10, 12]
RANK_FULL = 12


def main():
    torch.manual_seed(0)
    model = GraphAnyGFM(CKPT, dataset_lookup="CoraCiteInference")
    ds = model.load_dataset("Cora")
    pipe = TorchPipeline(model, ds)
    test = model.test_nodes(ds).long()
    y = ds.label[test]

    logit_dict_clean = {c: p[test] for c, p in ds.unmasked_pred.items()}
    dist_clean = ds.dist[test].clone()
    with torch.no_grad():
        fused_clean, _ = model.model(logit_dict_clean, dist=dist_clean)
        clean_acc = (fused_clean.argmax(-1) == y).float().mean().item()
    print(f"GraphAny Cora clean test acc = {clean_acc:.4f}  (n_test={len(test)})")

    def decode(dist):
        fused, _ = model.model(logit_dict_clean, dist=dist)
        return fused

    X_adv, delta = pgd_feature_attack(pipe, test, y, EPS, N_STEPS)
    _, dist_adv = real_eval(model, ds, pipe, X_adv, test)
    dist_adv = dist_adv.detach()
    atk_acc = (decode(dist_adv).argmax(-1) == y).float().mean().item()
    print(f"phi-pathway attacked acc (eps={EPS}) = {atk_acc:.4f}  "
          f"effect_full = {clean_acc - atk_acc:.4f}\n")

    # full-rank alignment subspace, then dose-response over prefixes
    P_full = model.alignment_subspace(ds, rank=RANK_FULL, nodes=test)
    dose = dose_response(dist_clean, dist_adv, decode, y, P_full, RANKS)

    print(f"{'rank':>5} {'mediated_fraction':>18}")
    for r, mf in dose:
        print(f"{r:>5} {mf:>18.4f}")

    # full 2x2 at RANK_FULL for the placebo comparison + comparable record
    tab = align_then_ablate(dist_clean, dist_adv, decode, y,
                            P_full, seed=0).as_dict()
    print(f"\nfull rank-{RANK_FULL}: effect={tab['effect_full']:.4f} "
          f"mediated={tab['mediated_fraction']:.4f} "
          f"placebo={tab['placebo_mediated_fraction']:.4f} "
          f"clean-abl={tab['acc_clean_ablated']:.4f}")

    record("causal", dict(
        model="GraphAny", dataset="Cora", attack="A3-feature-dose", budget=EPS,
        rank=RANK_FULL, dose_response=[[r, round(mf, 4)] for r, mf in dose],
        **{k: round(v, 4) for k, v in tab.items()}))
    return dose, tab


if __name__ == "__main__":
    main()
