"""First real-model attack: GraphAny's entropy-normalized fusion (a non-GNN component).

GraphAny fuses fixed spectral channels with attention weights = softmax(MLP(dist)/T),
where `dist` is the entropy-normalized channel-distance feature (the model's alignment
representation, phi). We attack that representation directly: find a bounded perturbation
to `dist` that reweights the fusion so test-node predictions flip. This is a
representation-space evasion of the fusion/alignment stage; input-space (feature/edge)
realization is the next step. We then run align-then-ablate on the REAL model to check the
effect is carried by the alignment subspace.

Run in the gfm-graphany env:
    conda activate gfm-graphany
    python scripts/attack_graphany_fusion.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gfmattack.models.graphany_wrapper import GraphAnyGFM
from gfmattack.causal.align_then_ablate import align_then_ablate

CKPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "third_party", "GraphAny", "checkpoints", "graph_any_arxiv.pt")


def main():
    torch.manual_seed(0)
    model = GraphAnyGFM(CKPT, dataset_lookup="CoraCiteInference")
    ds = model.load_dataset("Cora")
    test = model.test_nodes(ds)
    y = model.labels(ds, test)
    logit_dict = {c: p[test] for c, p in ds.unmasked_pred.items()}
    dist0 = ds.dist[test].clone()

    def decode(dist):
        fused, _ = model.model(logit_dict, dist=dist)
        return fused

    with torch.no_grad():
        clean_acc = (decode(dist0).argmax(-1) == y).float().mean().item()

    # PGD on the dist representation, L-inf budget, maximize CE (untargeted).
    for eps in (0.05, 0.1, 0.2):
        delta = torch.zeros_like(dist0, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=0.02)
        for _ in range(200):
            opt.zero_grad()
            loss = -torch.nn.functional.cross_entropy(decode(dist0 + delta), y)
            loss.backward()
            opt.step()
            with torch.no_grad():
                delta.clamp_(-eps, eps)
        with torch.no_grad():
            dist_adv = dist0 + delta.clamp(-eps, eps)
            adv_acc = (decode(dist_adv).argmax(-1) == y).float().mean().item()
            flip = (decode(dist_adv).argmax(-1) != decode(dist0).argmax(-1)).float().mean().item()
        print(f"[fusion attack] eps={eps:<4}  clean {clean_acc:.3f} -> adv {adv_acc:.3f}"
              f"  (ASR {1 - adv_acc / clean_acc:.3f}, flip {flip:.3f})")

        if eps == 0.1:
            # Align-then-ablate on the real model at this budget.
            P = model.alignment_subspace(ds, rank=6, nodes=test)
            tab = align_then_ablate(dist0, dist_adv.detach(), decode, y, P)
            print(f"  causal: effect full {tab.effect_full:.3f} | ablated "
                  f"{tab.effect_ablated:.3f} | placebo {tab.effect_placebo:.3f}")
            print(f"  causal: mediated {tab.mediated_fraction:.3f} | placebo "
                  f"{tab.placebo_mediated_fraction:.3f} | clean-abl acc "
                  f"{tab.acc_clean_ablated:.3f}")


if __name__ == "__main__":
    main()
