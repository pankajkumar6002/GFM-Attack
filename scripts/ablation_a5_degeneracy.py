"""A5 (ablation battery): spectral degeneracy lowers attack cost.

Davis-Kahan: the perturbation of an SVD subspace scales like ||dA|| / gap, where
gap is the singular-value gap at the rank boundary. So a near-degenerate tokenizer
spectrum (small gap) should be cheaper to attack. We test this two ways on the
reference spectral tokenizer:

  (1) CROSS-GRAPH: a family of 4-block SBMs with varying community strength
      (p_in). Stronger communities => larger leading gap => higher attack cost.
      Attack cost = the smallest L0 edge budget (as ptb_rate) at which the
      task-loss spectral attack reaches ASR >= tau. Reported next to the gap.

  (2) WITHIN-GRAPH (confound-free): one fixed graph, sweep the TARGET subspace
      rank r. gap(r)=S[r-1]-S[r]. At a fixed budget, the subspace-rotation attack
      achieves more misalignment per rank where the local spectrum is degenerate
      (small gap) -- same graph, same budget, so only the gap varies.

Run (base env):  python scripts/ablation_a5_degeneracy.py
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gfmattack.models.reference import ReferenceSpectralGFM, RefGraph
from gfmattack.attacks.spectral import SpectralAlignAttack
from gfmattack.tokenizers import spectral_basis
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


def leading_gap(a, dim, k_info=4):
    """gap = S[k_info-1] - S[k_info] of the normalized adjacency (boundary of the
    k informative singular directions)."""
    S = spectral_basis(a, dim).S
    return float(S[k_info - 1] - S[k_info])


def cross_graph(k_info=4):
    print("=== (1) CROSS-GRAPH: gap vs attack cost (perturbation-to-flip) ===")
    p_ins = [0.55, 0.40, 0.28, 0.20, 0.15]
    budgets = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
    tau = 0.5
    print(f"{'p_in':>6} {'gap':>8} {'clean':>7} {'cost(ptb@ASR>=0.5)':>20} {'ASR@0.20':>9}")
    rows = []
    for p_in in p_ins:
        g = multi_block(n=120, k=k_info, p_in=p_in, p_out=0.06)
        model = ReferenceSpectralGFM(dim=32, order=3, num_classes=k_info).fit(g)
        gap = leading_gap(g.a, model.dim, k_info)
        a_clean = acc(model, g)
        cost, asr_at_ref = None, None
        for b in budgets:
            atk = SpectralAlignAttack(dim=model.dim, order=model.order, rank=8,
                                      steps=200, mode="task", fixed_basis=False)
            res = atk.attack(g.a, ptb_rate=b,
                             task_loss=lambda t: torch.nn.functional.cross_entropy(t @ model.W, g.y))
            a_atk = acc(model, RefGraph(res.a_attacked, g.y))
            asr = attack_success_rate(a_clean, a_atk)
            if abs(b - 0.20) < 1e-9:
                asr_at_ref = asr
            if cost is None and asr >= tau:
                cost = b
        cost_str = f"{cost:.2f}" if cost is not None else ">0.30"
        print(f"{p_in:>6.2f} {gap:>8.4f} {a_clean:>7.4f} {cost_str:>20} {asr_at_ref:>9.4f}")
        rows.append(dict(p_in=p_in, gap=gap, acc_clean=a_clean,
                         cost=cost, asr_ptb020=asr_at_ref))
        record("evasion", dict(
            model="reference-spectral", dataset=f"SBM-4block-pin{p_in}",
            attack="A5-degeneracy-cost", budget=cost if cost is not None else 0.30,
            acc_clean=round(a_clean, 4), asr=round(asr_at_ref, 4),
            gap=round(gap, 4), cost_ptb=cost))
    return rows


def within_graph():
    print("\n=== (2) WITHIN-GRAPH: gap(r) vs misalignment-per-rank at fixed budget ===")
    g = multi_block(n=120, k=4, p_in=0.30, p_out=0.06)
    model = ReferenceSpectralGFM(dim=32, order=3, num_classes=4).fit(g)
    S = spectral_basis(g.a, model.dim).S
    ranks = [2, 4, 6, 8, 10, 12]
    budget = 0.10
    print(f"{'rank r':>7} {'gap(r)=S[r-1]-S[r]':>18} {'mis@budget':>11} {'mis/rank':>9}")
    rows = []
    for r in ranks:
        gap_r = float(S[r - 1] - S[r])
        atk = SpectralAlignAttack(dim=model.dim, order=model.order, rank=r,
                                  steps=200, mode="subspace", fixed_basis=False)
        res = atk.attack(g.a, ptb_rate=budget)
        mis_per = res.misalignment / r
        print(f"{r:>7} {gap_r:>18.4f} {res.misalignment:>11.4f} {mis_per:>9.4f}")
        rows.append(dict(rank=r, gap=gap_r, misalignment=res.misalignment,
                         mis_per_rank=mis_per))
    return rows


def main():
    torch.manual_seed(0)
    cg = cross_graph()
    wg = within_graph()
    # simple correlations for the honest finding
    import statistics
    def corr(xs, ys):
        xs = [x for x in xs]; ys = [y for y in ys]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
        return num / den if den else 0.0
    cg_valid = [(r["gap"], r["cost"]) for r in cg if r["cost"] is not None]
    if len(cg_valid) >= 2:
        print(f"\ncorr(gap, cost) cross-graph = "
              f"{corr([a for a, _ in cg_valid], [b for _, b in cg_valid]):+.3f} "
              f"(positive => bigger gap costs more)")
    print(f"corr(gap(r), mis/rank) within-graph = "
          f"{corr([r['gap'] for r in wg], [r['mis_per_rank'] for r in wg]):+.3f} "
          f"(negative => degeneracy => more misalignment per unit budget)")
    return cg, wg


if __name__ == "__main__":
    main()
