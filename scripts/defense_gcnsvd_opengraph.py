"""Off-the-shelf GCN-SVD purification vs the spectral edge attack on REAL OpenGraph.

Reviewer item 12: the paper builds+breaks three of its own defenses but evaluates no
existing purification defense, and two carriers ARE SVDs, so GCN-SVD (Entezari et al.
WSDM 2020, low-rank adjacency truncation) is the natural omission to fill.

For each dataset where the spectral edge attack works (Citeseer, PubMed at 20% budget;
Cora as a resist-control) we craft the paper's fixed-basis spectral edge flip, then read
zero-shot accuracy through OpenGraph's own pipeline in three conditions:
  clean (no defense), attacked (no defense), attacked + GCN-SVD purified (rank r),
and clean + GCN-SVD purified (rank r) for the clean-accuracy cost.
ASR = 1 - attacked_acc / clean_acc_under_the_same_defense (a defense that craters clean
acc gets no spurious credit). 3 seeds, mean +/- std.

Run: CUDA_VISIBLE_DEVICES=2 conda run -n gfm-hkuds python scripts/defense_gcnsvd_opengraph.py
"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gfmattack.models.opengraph_wrapper import OpenGraphGFM
from gfmattack.attacks.budget import apply_flips
from gfmattack.eval.metrics import attack_success_rate
from gfmattack.defenses.purify import gcn_svd_purify

# reuse the exact spectral-edge harness (WhiteBox, pgd_edge, eval) from the suite
from scripts.attack_opengraph_suite import (
    WhiteBox, pgd_edge, eval_acc_margin, set_seed, DEV, N_EVAL,
)

CKPT = os.path.join(ROOT, "third_party", "OpenGraph", "Models", "pretrn_gen1.mod")
OUT = os.path.join(ROOT, "results", "defbaseline_extra.json")

DATASETS = [("citeseer", "Citeseer"), ("pubmed", "PubMed"), ("cora", "Cora")]
BUDGET = 0.20          # the budget at which the spectral attack breaks OpenGraph
RANKS = [10, 50]       # GCN-SVD truncation ranks (r=50 is the Entezari default)
SEEDS = [0, 1, 2]


def rebuild_from_coo(handler, coo):
    """Swap the handler's adjacency/projector to a given (purified or perturbed) coo,
    rebuilt through OpenGraph's OWN normalize + fresh randomized-SVD projector."""
    from model import InitialProjector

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


def dense_of(coo_or_dense):
    if sp.issparse(coo_or_dense):
        return np.asarray(coo_or_dense.todense(), dtype=np.float32)
    return np.asarray(coo_or_dense, dtype=np.float32)


def eval_through(gfm, handler, coo, test, labels):
    r = rebuild_from_coo(handler, coo)
    acc, _, _ = eval_acc_margin(gfm, handler, test, labels)
    r()
    return acc


def run_dataset(gfm, dataset, label):
    handler = gfm._resolve(dataset)
    test = gfm.test_nodes(dataset).to(DEV)
    labels = gfm.labels(dataset, nodes=test).to(DEV)
    C = gfm.args.class_num
    A_clean = dense_of(handler.adj)  # full N x N incl. class nodes
    N = A_clean.shape[0]

    per_seed = {r: dict(clean_def=[], atk_def=[], asr_def=[]) for r in RANKS}
    clean_nodef, atk_nodef, asr_nodef = [], [], []

    for seed in SEEDS:
        set_seed(seed)
        wb = WhiteBox(gfm, handler, dataset, craft_seed=12345 + seed)

        # clean, no defense
        clean_acc, _, _ = eval_acc_margin(gfm, handler, test, labels)
        clean_nodef.append(clean_acc)

        # craft the spectral edge flip at BUDGET
        flip, budget = pgd_edge(wb, BUDGET)
        A_pert = apply_flips(wb.A0, flip).cpu().numpy().astype(np.float32)
        coo_pert = sp.coo_matrix(A_pert)

        # attacked, no defense
        a_atk = eval_through(gfm, handler, coo_pert, test, labels)
        atk_nodef.append(a_atk)
        asr_nodef.append(attack_success_rate(clean_acc, a_atk))

        # GCN-SVD purification at each rank
        for r in RANKS:
            coo_clean_pure = gcn_svd_purify(A_clean, r)
            coo_atk_pure = gcn_svd_purify(A_pert, r)
            a_clean_def = eval_through(gfm, handler, coo_clean_pure, test, labels)
            a_atk_def = eval_through(gfm, handler, coo_atk_pure, test, labels)
            per_seed[r]["clean_def"].append(a_clean_def)
            per_seed[r]["atk_def"].append(a_atk_def)
            per_seed[r]["asr_def"].append(attack_success_rate(a_clean_def, a_atk_def))
            print(f"  [{label} seed{seed} r={r}] cleanDef {a_clean_def:.3f} "
                  f"atkDef {a_atk_def:.3f} ASRdef {per_seed[r]['asr_def'][-1]:.3f}")

        print(f"  [{label} seed{seed}] clean {clean_acc:.3f} atk {a_atk:.3f} "
              f"ASR(undef) {asr_nodef[-1]:.3f}  flips {int(flip.sum().item()//2)}/{wb.n_real_edges}")

    ms = lambda xs: [float(np.mean(xs)), float(np.std(xs))]
    out = dict(
        dataset=label, N=N, C=C, budget=BUDGET, n_real_edges=wb.n_real_edges,
        clean_nodef=ms(clean_nodef), atk_nodef=ms(atk_nodef), asr_nodef=ms(asr_nodef),
        ranks={},
    )
    for r in RANKS:
        out["ranks"][str(r)] = dict(
            clean_def=ms(per_seed[r]["clean_def"]),
            atk_def=ms(per_seed[r]["atk_def"]),
            asr_def=ms(per_seed[r]["asr_def"]),
            clean_cost=[out["clean_nodef"][0] - ms(per_seed[r]["clean_def"])[0]],
        )
    return out


def main():
    t0 = time.time()
    gfm = OpenGraphGFM(checkpoint=CKPT, device=DEV)
    results = {}
    for ds, label in DATASETS:
        print(f"\n=== GCN-SVD defense on OpenGraph / {label} (budget {BUDGET:.0%}) ===")
        results[label] = run_dataset(gfm, ds, label)

    payload = {
        "gcn_svd_opengraph": {
            "meta": dict(
                model="OpenGraph", attack="spectral-edge (fixed-basis PGD)",
                defense="GCN-SVD low-rank adjacency purification (Entezari 2020)",
                budget=BUDGET, ranks=RANKS, seeds=SEEDS, n_eval_passes=N_EVAL,
                device=DEV, note=("ASR = 1 - atk_acc/clean_acc under the SAME defense; "
                                  "purify truncates the full adjacency to top-r SVD "
                                  "before OpenGraph's own normalize+SVD-proj pipeline"),
            ),
            "datasets": results,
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
