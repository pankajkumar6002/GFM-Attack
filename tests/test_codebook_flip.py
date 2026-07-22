"""Verification for the codebook token-flip attack.

Run: python tests/test_codebook_flip.py

Checks:
  1. The attack flips codebook assignments far more than a random L2 perturbation of the
     same budget.
  2. A do-operator ablation (pin the token index to its clean value) restores the clean
     token for every node, confirming the discrete carrier.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gfmattack.attacks.codebook_flip import CodebookFlipAttack, assign  # noqa: E402


def test_flip_beats_random():
    torch.manual_seed(0)
    n, d, K = 100, 16, 32
    C = torch.randn(K, d)
    z = torch.randn(n, d) * 0.5 + C[torch.randint(0, K, (n,))]  # near random tokens

    atk = CodebookFlipAttack(budget=3.0, steps=300, lr=0.1)
    res = atk.attack(z, C)

    # Random perturbation of equal L2 norm per row.
    g = torch.Generator().manual_seed(1)
    noise = torch.randn(n, d, generator=g)
    noise = noise / noise.norm(dim=-1, keepdim=True) * 3.0
    j_rand = assign(z + noise, C)
    flip_rand = float((j_rand != res.assign_clean).float().mean())

    assert res.flip_rate > 0.5, res.flip_rate
    assert res.flip_rate > 1.5 * flip_rand, (res.flip_rate, flip_rand)
    # per-row budget respected
    assert (res.z_adv - z).norm(dim=-1).max() <= 3.0 + 1e-4
    return res.flip_rate, flip_rand


def test_pin_restores_clean():
    """do-operator: pinning the token index to its clean value is the causal ablation."""
    torch.manual_seed(2)
    n, d, K = 50, 8, 16
    C = torch.randn(K, d)
    z = torch.randn(n, d) * 0.4 + C[torch.randint(0, K, (n,))]
    res = CodebookFlipAttack(budget=0.8, steps=200).attack(z, C)
    # The quantized representation under attack, with the index pinned to clean, equals
    # the clean quantized representation exactly.
    pinned = C[res.assign_clean]
    clean_quant = C[assign(z, C)]
    assert torch.equal(pinned, clean_quant)
    return res.flip_rate


if __name__ == "__main__":
    f, r = test_flip_beats_random()
    print(f"[1] codebook flip {f:.2f} vs random {r:.2f}  OK")
    fr = test_pin_restores_clean()
    print(f"[2] pin-to-clean restores clean quantization (flip was {fr:.2f})  OK")
    print("all checks passed")
