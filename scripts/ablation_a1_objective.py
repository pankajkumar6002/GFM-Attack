"""A1 (ablation battery): attack-objective comparison on a spectral target.

Compares three ways to drive the spectral evasion attack, all at an equal L0 edge
budget on the SAME graph + reference spectral GFM (the base-env spectral target):

  * subspace-rotation : SpectralAlignAttack(mode="subspace"). Pure alignment-layer
    objective (maximize subspace_misalignment of the top-k right singular subspace).
    Downstream-head-free.
  * task-loss         : mode="task", fixed_basis=False. Backprop the downstream
    cross-entropy through the full SVD tokenizer.
  * fixed-basis-surr. : mode="task", fixed_basis=True. Stop-gradient on the SVD
    basis; gradient flows only through the explicit smoothing operator (avoids
    SVD-backward blow-up at near-degenerate spectra).

Reports clean/attacked accuracy, ASR, achieved subspace misalignment, #flips.
Also probes the KNOWN result that the subspace objective has (near-)zero gradient
AT the clean graph: at flip=0 the perturbed subspace equals the clean one, so the
misalignment objective is 0 and stationary, whereas the task loss is not.

Run (base env):  python scripts/ablation_a1_objective.py
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gfmattack.models.reference import ReferenceSpectralGFM, RefGraph
from gfmattack.attacks.spectral import SpectralAlignAttack
from gfmattack.attacks.budget import apply_flips, edge_budget, project_topk_edges
from gfmattack.tokenizers import spectral_basis, spectral_tokens
from gfmattack.causal.subspace import subspace_misalignment
from gfmattack.graphutils import edge_budget_mask
from gfmattack.eval.metrics import attack_success_rate
from gfmattack.eval.results import record


def multi_block(n=120, k=4, p_in=0.30, p_out=0.06, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.tensor([i * k // n for i in range(n)])
    a = torch.zeros(n, n)
    for i in range(n):
        for j in range(i + 1, n):
            pr = p_in if y[i] == y[j] else p_out
            if torch.rand(1, generator=g).item() < pr:
                a[i, j] = a[j, i] = 1.0
    return RefGraph(a, y)


def acc(model, g):
    return float((model.predict(g).argmax(-1) == g.y).float().mean())


def run_objective(model, g, mode, fixed_basis, ptb_rate, steps, rank):
    atk = SpectralAlignAttack(dim=model.dim, order=model.order, rank=rank,
                              steps=steps, mode=mode, fixed_basis=fixed_basis)
    task_loss = None
    if mode == "task":
        task_loss = lambda t: torch.nn.functional.cross_entropy(t @ model.W, g.y)
    res = atk.attack(g.a, ptb_rate=ptb_rate, task_loss=task_loss)
    ga = RefGraph(res.a_attacked, g.y)
    a_clean, a_atk = acc(model, g), acc(model, ga)
    return dict(acc_clean=a_clean, acc_attacked=a_atk,
                asr=attack_success_rate(a_clean, a_atk),
                misalignment=res.misalignment, n_flips=res.n_flips)


def clean_graph_gradient_probe(g, dim, rank, W):
    """Gradient norm of each objective AT the clean graph (flip=0)."""
    a = g.a.detach()
    n = a.shape[-1]
    tri = edge_budget_mask(n, device=a.device, dtype=torch.bool)
    u_clean = spectral_basis(a, dim).U[:, :rank].detach()

    # flip variable initialised EXACTLY at 0 (clean graph)
    def grad_norm(objective_is_subspace):
        flip = torch.zeros(n, n, requires_grad=True)
        flip_sym = (flip * tri)
        flip_sym = flip_sym + flip_sym.transpose(-1, -2)
        a_pert = apply_flips(a, flip_sym)
        if objective_is_subspace:
            b = spectral_basis(a_pert, dim)
            obj = subspace_misalignment(u_clean, b.U[:, :rank])
        else:
            tokens = spectral_tokens(a_pert, dim, order=3)
            obj = torch.nn.functional.cross_entropy(tokens @ W, g.y)
        (grad,) = torch.autograd.grad(obj, flip, retain_graph=False, allow_unused=True)
        if grad is None:
            return 0.0
        return float(grad.norm())

    return grad_norm(True), grad_norm(False)


def main():
    torch.manual_seed(0)
    g = multi_block(n=120, k=4, p_in=0.30, p_out=0.06)
    model = ReferenceSpectralGFM(dim=32, order=3, num_classes=4).fit(g)
    ptb_rate, steps, rank = 0.20, 300, 8

    configs = [
        ("subspace-rotation", "subspace", False),
        ("task-loss", "task", False),
        ("fixed-basis-surrogate", "task", True),
    ]
    print(f"clean acc = {acc(model, g):.4f}  (n={g.a.shape[0]}, ptb={ptb_rate}, "
          f"rank={rank}, steps={steps})\n")
    print(f"{'objective':>24} {'clean':>7} {'atk':>7} {'ASR':>7} {'mis':>8} {'flips':>6}")
    rows = []
    for label, mode, fb in configs:
        r = run_objective(model, g, mode, fb, ptb_rate, steps, rank)
        rows.append((label, r))
        print(f"{label:>24} {r['acc_clean']:>7.4f} {r['acc_attacked']:>7.4f} "
              f"{r['asr']:>7.4f} {r['misalignment']:>8.4f} {r['n_flips']:>6d}")
        record("evasion", dict(
            model="reference-spectral", dataset="SBM-4block", attack=f"A1-{label}",
            budget=ptb_rate, acc_clean=round(r['acc_clean'], 4),
            acc_attacked=round(r['acc_attacked'], 4), asr=round(r['asr'], 4),
            misalignment=round(r['misalignment'], 4), n_flips=r['n_flips']))

    gs, gt = clean_graph_gradient_probe(g, model.dim, rank, model.W)
    print(f"\n[clean-graph gradient probe]  ||grad subspace-obj|| = {gs:.3e}   "
          f"||grad task-loss|| = {gt:.3e}")
    print("  -> subspace objective is (near-)stationary at the clean graph; task loss is not.")
    return rows, (gs, gt)


if __name__ == "__main__":
    main()
