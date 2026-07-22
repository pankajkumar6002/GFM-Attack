"""L0 / sparse feature attack on the real GraphAny model (fairer budget).

The L-inf feature attack (scripts/attack_graphany_feature.py) moves ~93% of the sparse
BoW entries per node -- strong ASR but a generous, unrealistic budget. This variant
constrains the L0 count: perturb only k feature entries per node (k in {5,10,25,50}),
each set to a VALID feature value (BoW is nonnegative and row-normalized, so we clamp the
resulting entries to [0, X.max()]). That is a realistic "edit a few words per document"
threat model.

Method: sparse PGD. Each step takes a signed-gradient step, then hard-projects the per-node
perturbation to its top-k coordinates by magnitude (Croce & Hein style L0 projection), then
clamps the resulting features into the valid range. Gradients come from the SAME validated
torch surrogate as the L-inf script (dist reimplemented in torch, ~1e-6 vs sklearn); every
reported number is RE-EVALUATED on GraphAny's real pipeline (gelss lstsq + sklearn dist +
trained MLP) via the reused real_eval().

Baseline: random-L0 -- pick k random coordinates per node and push each to the farther valid
extreme (0 or X.max()); isolates whether the ATTACK'S CHOICE OF WHICH entries matters.

Run:  conda activate gfm-graphany && python scripts/attack_graphany_feature_l0.py
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from gfmattack.models.graphany_wrapper import GraphAnyGFM
from gfmattack.eval.results import record
import attack_graphany_feature as base  # reuse TorchPipeline + real_eval + torch dist

CKPT = os.path.join(ROOT, "third_party", "GraphAny", "checkpoints", "graph_any_arxiv.pt")
NOTES = os.path.join(ROOT, "third_party", "GRAPHANY_ATTACK_NOTES.md")
K_LIST = (5, 10, 25, 50)
N_STEPS = 120


def l0_project(delta, k):
    """Keep EXACTLY the top-k entries per row by magnitude (topk breaks ties); zero rest."""
    if k >= delta.shape[1]:
        return delta
    idx = delta.abs().topk(k, dim=1).indices
    out = torch.zeros_like(delta)
    out.scatter_(1, idx, delta.gather(1, idx))
    return out


def pgd_l0_attack(pipe, test, y, k, n_steps, xmax):
    """Sparse (L0<=k per node) PGD maximizing test cross-entropy.

    Raw-gradient ascent (per-step max-normalized so magnitudes stay informative for the
    top-k selection -- unlike a sign step, which makes all coordinates equal and defeats
    L0 selection), then EXACT top-k projection, then clamp resulting features to [0, xmax].
    """
    X0_test = pipe.X0[test]
    alpha = xmax / 4.0
    delta = torch.zeros(len(test), pipe.X0.shape[1])
    for _ in range(n_steps):
        delta.requires_grad_(True)
        X = pipe.X0.clone()
        X[test] = X0_test + delta
        fused = pipe.fused_on(X, test)
        loss = torch.nn.functional.cross_entropy(fused, y)
        (grad,) = torch.autograd.grad(loss, delta)
        with torch.no_grad():
            g = grad / grad.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
            delta = delta + alpha * g
            delta = l0_project(delta, k)  # enforce L0 <= k
            X_new = (X0_test + delta).clamp_(0.0, xmax)
            delta = X_new - X0_test  # still <= k nonzeros (zero coords stay in range)
    X = pipe.X0.clone()
    X[test] = X0_test + delta
    return X.detach(), delta.detach()


def random_l0_baseline(pipe, test, k, xmax, seed=0):
    """Pick k random coords per node; push each to the farther valid extreme (0 or xmax)."""
    g = torch.Generator().manual_seed(seed)
    X0_test = pipe.X0[test]
    n, d = X0_test.shape
    delta = torch.zeros(n, d)
    # random k distinct coords per row
    scores = torch.rand(n, d, generator=g)
    idx = scores.topk(k, dim=1).indices
    cur = X0_test.gather(1, idx)
    # farther extreme: if cur closer to 0 push to xmax, else to 0
    target = torch.where(cur <= xmax / 2.0, torch.full_like(cur, xmax), torch.zeros_like(cur))
    delta.scatter_(1, idx, target - cur)
    X = pipe.X0.clone()
    X[test] = X0_test + delta
    return X.detach(), delta.detach()


def main():
    torch.manual_seed(0)
    model = GraphAnyGFM(CKPT, dataset_lookup="CoraCiteInference")
    ds = model.load_dataset("Cora")
    pipe = base.TorchPipeline(model, ds)
    test = model.test_nodes(ds).long()
    y = ds.label[test]
    xmax = pipe.X0.max().item()
    nnz_per_node = (pipe.X0[test] != 0).float().sum(1).mean().item()

    logit_dict_clean = {c: p[test] for c, p in ds.unmasked_pred.items()}
    dist_clean = ds.dist[test].clone()
    with torch.no_grad():
        fused_clean, _ = model.model(logit_dict_clean, dist=dist_clean)
        clean_acc = (fused_clean.argmax(-1) == y).float().mean().item()
        clean_pred = fused_clean.argmax(-1)

    print(f"Cora clean test acc: {clean_acc:.4f}  n_test={len(test)}  feat_dim={pipe.X0.shape[1]}")
    print(f"feature max: {xmax:.4f}  mean nonzero entries/node: {nnz_per_node:.1f}")
    print(f"(L-inf variant baseline moved ~93% of entries; here L0<=k)\n")

    rows_atk, rows_rand = [], []
    for k in K_LIST:
        # --- L0 PGD attack ---
        X_adv, delta = pgd_l0_attack(pipe, test, y, k, N_STEPS, xmax)
        fused_adv, _ = base.real_eval(model, ds, pipe, X_adv, test)
        adv_acc = (fused_adv.argmax(-1) == y).float().mean().item()
        flip = (fused_adv.argmax(-1) != clean_pred).float().mean().item()
        asr = 1.0 - adv_acc / clean_acc
        l0_ach = (delta.abs() > 1e-8).float().sum(1).mean().item()
        linf = delta.abs().max().item()

        # --- random-L0 baseline (same k) ---
        Xr, dr = random_l0_baseline(pipe, test, k, xmax)
        fused_r, _ = base.real_eval(model, ds, pipe, Xr, test)
        adv_acc_r = (fused_r.argmax(-1) == y).float().mean().item()
        asr_r = 1.0 - adv_acc_r / clean_acc

        print(f"[L0={k:<3}] attack: clean {clean_acc:.3f} -> adv {adv_acc:.3f} "
              f"(ASR {asr:.3f}, flip {flip:.3f}, L0_ach {l0_ach:.1f}, Linf {linf:.3f})   "
              f"| random-L0: adv {adv_acc_r:.3f} (ASR {asr_r:.3f})")

        rows_atk.append((k, adv_acc, asr, flip, l0_ach, linf))
        rows_rand.append((k, adv_acc_r, asr_r))

        record("evasion", dict(
            model="GraphAny", dataset="Cora", attack="feature-L0", budget=k,
            acc_clean=round(clean_acc, 4), acc_attacked=round(adv_acc, 4),
            asr=round(asr, 4), flip=round(flip, 4),
            l0_achieved=round(l0_ach, 2), linf=round(linf, 4), n_test=int(len(test))))
        record("evasion", dict(
            model="GraphAny", dataset="Cora", attack="feature-L0-random", budget=k,
            acc_clean=round(clean_acc, 4), acc_attacked=round(adv_acc_r, 4),
            asr=round(asr_r, 4), n_test=int(len(test))))

    append_notes(clean_acc, xmax, nnz_per_node, rows_atk, rows_rand)


def append_notes(clean_acc, xmax, nnz, rows_atk, rows_rand):
    L = []
    L.append("\n## L0 / sparse FEATURE attack (fairer budget) (2026-07-12)\n")
    L.append(
        "Same white-box surrogate + real-pipeline re-evaluation as the L-inf feature attack "
        "above, but the perturbation is L0-constrained: at most k feature entries per node "
        "are changed, each set to a VALID feature value (clamped to [0, X.max()]). Sparse PGD "
        "(signed step + hard top-k projection each iteration). Cora, arxiv ckpt, CPU. "
        f"Clean acc {clean_acc:.3f}. Feature max {xmax:.4f}; mean {nnz:.0f} nonzero "
        "entries/node (of 1433). Baseline = random-L0 (k random coords/node pushed to the "
        "farther valid extreme), isolating whether WHICH entries are chosen matters.\n")
    L.append("\n| L0 budget k | adv acc | ASR   | flip  | L0 achieved | Linf | random-L0 adv | random-L0 ASR |")
    L.append("\n|-------------|---------|-------|-------|-------------|------|---------------|---------------|")
    for (k, a, asr, flip, l0, linf), (_, ar, asrr) in zip(rows_atk, rows_rand):
        L.append(f"\n| {k:<11} | {a:.3f}   | {asr:.3f} | {flip:.3f} | {l0:<11.1f} | "
                 f"{linf:.3f} | {ar:.3f}         | {asrr:.3f}         |")
    L.append("\n")
    with open(NOTES, "a") as f:
        f.write("".join(L))
    print(f"\nAppended results to {NOTES}")


if __name__ == "__main__":
    main()
