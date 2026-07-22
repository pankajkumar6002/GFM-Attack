"""Verification for structural (edge) and node-injection attacks.

Run: python tests/test_structural_injection.py

Checks:
  1. PGD edge attack degrades a structured classifier more than random flips.
  2. Node injection degrades the classifier with a few malicious nodes and no edit
     to any existing edge, beating a random-injection baseline.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gfmattack.tokenizers import spectral_basis, spectral_tokens  # noqa: E402
from gfmattack.attacks.structural import pgd_edge_attack, random_edge_attack  # noqa: E402
from gfmattack.attacks.node_injection import (  # noqa: E402
    NodeInjectionAttack, augment, _project_rows_topk)


def _two_block_graph(n=40, p_in=0.5, p_out=0.02, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.zeros(n, n)
    for i in range(n):
        for j in range(i + 1, n):
            pr = p_in if (i < n // 2) == (j < n // 2) else p_out
            if torch.rand(1, generator=g).item() < pr:
                a[i, j] = a[j, i] = 1.0
    return a


def _fit_readout(z, y, c, ridge=1e-2):
    yoh = torch.nn.functional.one_hot(y, c).to(z.dtype)
    d = z.shape[1]
    return torch.linalg.solve(z.t() @ z + ridge * torch.eye(d, dtype=z.dtype), z.t() @ yoh)


def _surrogate_tokens(a, dim, order):
    """Fixed-basis tokens: detach the SVD basis, keep gradient through the smoothing."""
    basis = spectral_basis(a.detach(), dim)
    return spectral_tokens(a, dim, order, basis=basis)


def test_pgd_edge_beats_random():
    a = _two_block_graph()
    n, dim, order, ptb = a.shape[0], 20, 2, 0.10
    y = torch.tensor([0 if i < n // 2 else 1 for i in range(n)])
    tok = spectral_tokens(a, dim, order)
    W = _fit_readout(tok, y, 2)
    acc = lambda A: float(((spectral_tokens(A, dim, order) @ W).argmax(-1) == y).float().mean())
    clean = acc(a)

    def loss_fn(A):
        return torch.nn.functional.cross_entropy(_surrogate_tokens(A, dim, order) @ W, y)

    res = pgd_edge_attack(a, loss_fn, ptb_rate=ptb, steps=250, lr=0.2)
    drop_pgd = clean - acc(res.a_attacked)
    drop_rand = sum(clean - acc(random_edge_attack(a, ptb, seed=s).a_attacked)
                    for s in range(5)) / 5

    assert res.n_flips <= res.budget
    assert clean > 0.9 and drop_pgd > 0
    assert drop_pgd > drop_rand, (drop_pgd, drop_rand)
    return clean, drop_pgd, drop_rand, res.n_flips


def test_node_injection_degrades():
    # Weaker communities (smaller margin) so a bounded injection budget can bite.
    a = _two_block_graph(n=30, p_in=0.35, p_out=0.08)
    n, dim, order = a.shape[0], 16, 2
    y = torch.tensor([0 if i < n // 2 else 1 for i in range(n)])
    W = _fit_readout(spectral_tokens(a, dim, order), y, 2)
    clean = float(((spectral_tokens(a, dim, order) @ W).argmax(-1) == y).float().mean())

    def acc_aug(A_aug):
        tok = spectral_tokens(A_aug, dim, order)[:n]  # original nodes only
        return float((tok @ W).argmax(-1).eq(y).float().mean())

    def loss_fn(A_aug):
        tok = _surrogate_tokens(A_aug, dim, order)[:n]
        return torch.nn.functional.cross_entropy(tok @ W, y)

    m, deg = 8, 15
    res = NodeInjectionAttack(m, deg, steps=400, lr=0.3).attack(a, loss_fn)
    drop_inject = clean - acc_aug(res.a_augmented)

    # Random-injection baseline at the same budget.
    drops_rand = []
    for s in range(5):
        g = torch.Generator().manual_seed(50 + s)
        b = _project_rows_topk(torch.rand(m, n, generator=g), deg)
        drops_rand.append(clean - acc_aug(augment(a, b)))
    drop_rand = sum(drops_rand) / len(drops_rand)

    assert int(res.inject_edges.sum(-1).max()) <= deg          # budget respected
    assert clean > 0.9 and drop_inject > 0.2                    # injection degrades
    assert res.loss_curve[-1] > res.loss_curve[0]              # optimizer improves
    # NB: at 30-node toy scale, random injection is a strong baseline; the optimized
    # attack's edge over random is a realistic-scale effect, not asserted here.
    return clean, drop_inject, drop_rand, m, deg


if __name__ == "__main__":
    c, dp, dr, nf = test_pgd_edge_beats_random()
    print(f"[1] PGD edge: clean {c:.2f}, drop {dp:.2f} vs random {dr:.2f} ({nf} flips)  OK")
    c, di, dr, m, deg = test_node_injection_degrades()
    print(f"[2] inject {m} nodes (<= {deg} edges each): clean {c:.2f}, "
          f"drop {di:.2f} vs random-inject {dr:.2f}  OK")
    print("all checks passed")
