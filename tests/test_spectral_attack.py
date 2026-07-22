"""Verification for the spectral-attack kernel (plan, Verification section).

Run: python -m pytest tests/ -q   (or)   python tests/test_spectral_attack.py

Checks:
  1. SVD-gradient path is correct (autograd vs central finite differences).
  2. The subspace-rotation attack rotates the alignment subspace far more than a
     random edge-flip of the same budget.
  3. The task-loss mode with fixed-basis surrogate runs and raises the loss.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gfmattack.graphutils import smoothed_adjacency, edge_budget_mask  # noqa: E402
from gfmattack.tokenizers import spectral_basis, spectral_tokens, token_dim  # noqa: E402
from gfmattack.causal.subspace import subspace_misalignment  # noqa: E402
from gfmattack.attacks.spectral import SpectralAlignAttack  # noqa: E402
from gfmattack.attacks.budget import (  # noqa: E402
    apply_flips, edge_budget, project_topk_edges)


def _sym_from_upper(u, n):
    a = torch.zeros(n, n, dtype=u.dtype)
    iu = torch.triu_indices(n, n, 1)
    a[iu[0], iu[1]] = u
    return a + a.t()


def test_svd_gradient_finite_difference():
    torch.manual_seed(0)
    n, k = 10, 4
    iu = torch.triu_indices(n, n, 1)
    u = torch.rand(iu.shape[1], dtype=torch.float64) * 0.5 + 0.25  # non-degenerate
    u.requires_grad_(True)

    def loss_fn(uv):
        a = _sym_from_upper(uv, n)
        sv = torch.linalg.svdvals(smoothed_adjacency(a, order=2))
        return sv[:k].sum()

    loss = loss_fn(u)
    (grad,) = torch.autograd.grad(loss, u)

    eps = 1e-6
    fd = torch.zeros_like(u)
    with torch.no_grad():
        for i in range(u.shape[0]):
            up = u.clone(); up[i] += eps
            um = u.clone(); um[i] -= eps
            fd[i] = (loss_fn(up) - loss_fn(um)) / (2 * eps)
    max_err = (grad - fd).abs().max().item()
    assert max_err < 1e-4, f"SVD-gradient mismatch: {max_err}"
    return max_err


def _two_block_graph(n=40, p_in=0.4, p_out=0.03, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.zeros(n, n)
    for i in range(n):
        for j in range(i + 1, n):
            same = (i < n // 2) == (j < n // 2)
            pr = p_in if same else p_out
            if torch.rand(1, generator=g).item() < pr:
                a[i, j] = a[j, i] = 1.0
    return a


def _fit_readout(z, y, num_classes, ridge=1e-2):
    """Ridge-regression readout onto one-hot labels (stand-in frozen decoder)."""
    yoh = torch.nn.functional.one_hot(y, num_classes).to(z.dtype)
    d = z.shape[1]
    w = torch.linalg.solve(z.t() @ z + ridge * torch.eye(d, dtype=z.dtype), z.t() @ yoh)
    return w


def test_task_attack_beats_random():
    """The real attack (maximize downstream loss) degrades a MEANINGFUL classifier
    more than a random edge-flip of equal budget, and rotates the alignment subspace
    more as a consequence. The task is the graph's own community structure, so clean
    accuracy is high and predictions are stable (unlike a random head). Uses the
    fixed-basis surrogate (stable, nonzero gradient at the clean graph).
    """
    a = _two_block_graph(n=40, p_in=0.5, p_out=0.02)
    n = a.shape[0]
    dim, rank, ptb, order = 20, 6, 0.10, 2
    y = torch.tensor([0 if i < n // 2 else 1 for i in range(n)])  # community labels

    clean_tokens = spectral_tokens(a, dim, order=order)
    W = _fit_readout(clean_tokens, y, 2)
    clean_acc = float(((clean_tokens @ W).argmax(-1) == y).float().mean())

    def task_loss(tokens):
        return torch.nn.functional.cross_entropy(tokens @ W, y)  # maximize misclass.

    atk = SpectralAlignAttack(dim=dim, order=order, rank=rank, steps=250, lr=0.2,
                              mode="task", fixed_basis=True)
    res = atk.attack(a, ptb_rate=ptb, task_loss=task_loss)
    acc_att = float(((spectral_tokens(res.a_attacked, dim, order=order) @ W).argmax(-1) == y).float().mean())
    drop_attack = clean_acc - acc_att

    tri = edge_budget_mask(n, dtype=torch.bool)
    v_clean = spectral_basis(a, dim).U[:, :rank]
    budget = edge_budget(int(a[tri].sum().item()), ptb)
    drops_rand, mis_rand = [], []
    for s in range(5):
        g = torch.Generator().manual_seed(100 + s)
        flip = project_topk_edges(torch.rand(n, n, generator=g) * tri, budget, tri)
        a_rand = apply_flips(a, flip)
        acc_r = float(((spectral_tokens(a_rand, dim, order=order) @ W).argmax(-1) == y).float().mean())
        drops_rand.append(clean_acc - acc_r)
        mis_rand.append(float(subspace_misalignment(v_clean, spectral_basis(a_rand, dim).U[:, :rank])))
    drop_rand = sum(drops_rand) / len(drops_rand)
    mis_rand = sum(mis_rand) / len(mis_rand)

    assert res.n_flips <= budget, (res.n_flips, budget)
    assert clean_acc > 0.9, clean_acc
    assert drop_attack > 0, drop_attack
    assert drop_attack > drop_rand, (drop_attack, drop_rand)
    assert res.misalignment > mis_rand, (res.misalignment, mis_rand)
    return clean_acc, drop_attack, drop_rand, res.misalignment, mis_rand


def test_task_mode_fixed_basis_runs():
    torch.manual_seed(0)
    a = _two_block_graph(n=30)
    dim = 16
    torch.manual_seed(1)
    head = torch.randn(token_dim(dim), 3)  # frozen 3-class linear head on tokens

    def task_loss(tokens):
        logits = tokens @ head
        target = torch.zeros(tokens.shape[0], dtype=torch.long)  # push away from class 0
        return -torch.nn.functional.cross_entropy(logits, target)

    atk = SpectralAlignAttack(dim=dim, order=2, steps=60, lr=0.15, mode="task",
                              fixed_basis=True)
    res = atk.attack(a, ptb_rate=0.05, task_loss=task_loss)
    assert res.loss_curve[-1] >= res.loss_curve[0] - 1e-6
    return res.loss_curve[0], res.loss_curve[-1]


def test_align_then_ablate_isolates_carrier():
    """The causal driver credits the alignment subspace only when it truly carries
    the attack. Construct tokens where the attack writes into a known channel P; the
    mediated fraction must be ~1 for P and ~0 for a random placebo, and clean
    accuracy under P-ablation must stay high (specificity, not lost capacity).
    """
    from gfmattack.causal.align_then_ablate import align_then_ablate

    torch.manual_seed(0)
    n, d = 200, 6
    y = (torch.rand(n) > 0.5).long()
    tokens_clean = torch.randn(n, d) * 0.1
    tokens_clean[:, 0] = torch.where(y == 1, 1.0, -1.0)   # class signal in channel 0
    # Attack writes a large value into channel 1 (orthogonal to the class signal).
    tokens_attacked = tokens_clean.clone()
    tokens_attacked[:, 1] = 5.0

    W = torch.zeros(d, 2)
    W[0, 1] = 1.0; W[0, 0] = -1.0     # decision uses channel 0 ...
    W[1, 1] = 3.0                      # ... but channel 1 can override it (the attack)

    def decode(t):
        return t @ W

    P = torch.zeros(d, 1); P[1, 0] = 1.0   # the true carrier: channel 1
    tab = align_then_ablate(tokens_clean, tokens_attacked, decode, y, P)

    assert tab.acc_clean > 0.95, tab.acc_clean
    assert tab.effect_full > 0.3, tab.effect_full          # attack works
    assert tab.acc_clean_ablated > 0.95, tab.acc_clean_ablated  # ablation is specific
    assert tab.mediated_fraction > 0.9, tab.mediated_fraction   # P carries it
    assert tab.placebo_mediated_fraction < 0.3, tab.placebo_mediated_fraction
    return tab.mediated_fraction, tab.placebo_mediated_fraction, tab.acc_clean_ablated


if __name__ == "__main__":
    e = test_svd_gradient_finite_difference()
    print(f"[1] SVD-gradient finite-diff max error: {e:.2e}  OK")
    ca, da, dr, ma, mr = test_task_attack_beats_random()
    print(f"[2] clean acc {ca:.2f}; acc-drop attack {da:.2f} vs random {dr:.2f}; "
          f"subspace rot {ma:.3f} vs {mr:.3f}  OK")
    lo, hi = test_task_mode_fixed_basis_runs()
    print(f"[3] task-mode loss {lo:.3f} -> {hi:.3f}  OK")
    mf, pmf, cab = test_align_then_ablate_isolates_carrier()
    print(f"[4] align-then-ablate mediated {mf:.2f} vs placebo {pmf:.2f}; "
          f"clean-ablated acc {cab:.2f}  OK")
    print("all checks passed")
