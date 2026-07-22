"""E6 defense stress-test: inference-time defenses vs the GraphAny feature attack.

Takes the strongest GraphAny attack we have (white-box L-inf PGD on node features, eps=0.1,
ASR ~0.87) and asks whether simple, training-free, inference-time defenses recover accuracy
under attack -- and at what cost to clean accuracy. All defenses transform the FULL feature
matrix (the defender does not know which rows are adversarial) and every number is evaluated
on GraphAny's REAL pipeline (base.real_eval: torch propagation -> gelss channel solve ->
sklearn dist -> trained MLP).

Defenses (no retraining):
  - clip      : clamp features back into the valid BoW range [0, X.max()] (L-inf PGD pushes
                entries outside it; clipping removes the out-of-range mass).
  - smooth-g  : randomized smoothing -- add N(0, sigma) feature noise, average fused logits
                over T draws.
  - lowrank-r : project features onto the top-r PCA subspace of the CLEAN feature matrix
                before the solve (a spectral / low-rank input purification).

Run:  conda activate gfm-graphany && python scripts/defense_graphany.py
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from gfmattack.models.graphany_wrapper import GraphAnyGFM
from gfmattack.eval.results import record
import attack_graphany_feature as base

CKPT = os.path.join(ROOT, "third_party", "GraphAny", "checkpoints", "graph_any_arxiv.pt")
NOTES = os.path.join(ROOT, "third_party", "DEFENSES_NOTES.md")
ATTACK_EPS = 0.1        # strongest reasonable L-inf feature budget (ASR ~0.87 undefended)
N_STEPS = 60
SMOOTH_SIGMA = 0.05
SMOOTH_T = 8
LOWRANK_R = 256


def acc_of(fused, y):
    return (fused.argmax(-1) == y).float().mean().item()


def eval_real(model, ds, pipe, X, test, y):
    fused, _ = base.real_eval(model, ds, pipe, X, test)
    return acc_of(fused, y)


def eval_smooth(model, ds, pipe, X, test, y, sigma, T, seed=0):
    g = torch.Generator().manual_seed(seed)
    probs = None
    for _ in range(T):
        Xn = X + sigma * torch.randn(X.shape, generator=g)
        fused, _ = base.real_eval(model, ds, pipe, Xn, test)
        p = torch.softmax(fused, -1)
        probs = p if probs is None else probs + p
    return acc_of(probs, y)


def make_lowrank(X0, r):
    mu = X0.mean(0, keepdim=True)
    _, _, Vh = torch.linalg.svd(X0 - mu, full_matrices=False)
    V = Vh[:r].transpose(-1, -2)  # [d, r]

    def proj(X):
        return mu + (X - mu) @ V @ V.transpose(-1, -2)
    return proj


def main():
    torch.manual_seed(0)
    model = GraphAnyGFM(CKPT, dataset_lookup="CoraCiteInference")
    ds = model.load_dataset("Cora")
    pipe = base.TorchPipeline(model, ds)
    test = model.test_nodes(ds).long()
    y = ds.label[test]
    xmax = pipe.X0.max().item()

    # clean acc via real model (no defense)
    logit_clean = {c: p[test] for c, p in ds.unmasked_pred.items()}
    with torch.no_grad():
        fused_c, _ = model.model(logit_clean, dist=ds.dist[test].clone())
    clean_nodef = acc_of(fused_c, y)

    # build the attack once (strongest L-inf feature PGD)
    X_adv, delta = base.pgd_feature_attack(pipe, test, y, ATTACK_EPS, N_STEPS)
    atk_nodef = eval_real(model, ds, pipe, X_adv, test, y)
    print(f"Clean (no def) {clean_nodef:.4f} | Attacked (no def, eps={ATTACK_EPS}) "
          f"{atk_nodef:.4f} | undefended ASR {1 - atk_nodef/clean_nodef:.3f}\n")

    X_clean = pipe.X0
    lowrank = make_lowrank(X_clean, LOWRANK_R)

    defenses = {
        "none": (lambda X: X, False),
        "clip": (lambda X: X.clamp(0.0, xmax), False),
        f"smooth-g(s={SMOOTH_SIGMA},T={SMOOTH_T})": ("smooth", True),
        f"lowrank-r{LOWRANK_R}": (lowrank, False),
    }

    rows = []
    print(f"{'defense':<24} {'clean acc':>10} {'atk acc':>9} {'ASR':>7} {'clean cost':>11}")
    for name, (fn, _) in defenses.items():
        if fn == "smooth":
            ca = eval_smooth(model, ds, pipe, X_clean, test, y, SMOOTH_SIGMA, SMOOTH_T)
            aa = eval_smooth(model, ds, pipe, X_adv, test, y, SMOOTH_SIGMA, SMOOTH_T)
        else:
            ca = eval_real(model, ds, pipe, fn(X_clean), test, y)
            aa = eval_real(model, ds, pipe, fn(X_adv), test, y)
        asr = 1 - aa / ca if ca > 0 else 0.0
        cost = clean_nodef - ca
        rows.append((name, ca, aa, asr, cost))
        print(f"{name:<24} {ca:>10.4f} {aa:>9.4f} {asr:>7.3f} {cost:>+11.4f}")
        record("evasion", dict(
            model="GraphAny", dataset="Cora",
            attack=f"feature-Linf+defense-{name}", budget=ATTACK_EPS,
            acc_clean=round(ca, 4), acc_attacked=round(aa, 4), asr=round(asr, 4),
            clean_cost=round(cost, 4), n_test=int(len(test))))

    append_notes(clean_nodef, atk_nodef, rows)


def append_notes(clean_nodef, atk_nodef, rows):
    header = not os.path.exists(NOTES)
    L = []
    if header:
        L.append("# Defense stress-test (E6): do simple training-free defenses hold? (2026-07-12)\n\n")
        L.append("Two strongest attacks (GraphAny feature L-inf PGD; GFT codebook-flip). For each, "
                 "1-2 inference-time defenses that need NO retraining. Question: does the defense "
                 "recover accuracy under attack, and at what clean-accuracy cost? ASR is 1 - "
                 "attacked/clean-with-the-same-defense (so a defense that also craters clean acc "
                 "does not get spurious credit).\n")
    L.append("\n## GraphAny -- feature L-inf PGD (eps=%.2f)\n" % ATTACK_EPS)
    L.append(f"\nUndefended: clean {clean_nodef:.3f} -> attacked {atk_nodef:.3f} "
             f"(ASR {1-atk_nodef/clean_nodef:.3f}). Defenses applied to the full feature matrix, "
             "re-evaluated on the real GraphAny pipeline.\n")
    L.append("\n| defense | clean acc | attacked acc | ASR (w/ def) | clean-acc cost |")
    L.append("\n|---------|-----------|--------------|--------------|----------------|")
    for name, ca, aa, asr, cost in rows:
        L.append(f"\n| {name} | {ca:.3f} | {aa:.3f} | {asr:.3f} | {cost:+.3f} |")
    L.append("\n")
    with open(NOTES, "a") as f:
        f.write("".join(L))
    print(f"\nAppended results to {NOTES}")


if __name__ == "__main__":
    main()
