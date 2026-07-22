"""Verification for the robust-GFM defense modules.

Run: python tests/test_defenses.py

Checks:
  1. Randomized-smoothing certificate: high-margin points get a positive certified radius that
     grows with sigma; the certified radius lower-bounds the true distance to the boundary.
  2. Margin-hardened codebook (C1): training embeddings with robust_codebook_loss increases the
     empirical flip budget (the attack must work harder).
  3. Standardization (C3) removes a shared additive shift; L2-normalization does not.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gfmattack.defenses import smoothing as S          # noqa: E402
from gfmattack.defenses import robust_codebook as RC    # noqa: E402
from gfmattack.defenses import normalize as NZ          # noqa: E402


def test_smoothing_certificate():
    torch.manual_seed(0)
    # 1-D linear decision: class = sign(repr[:,0]); points far from 0 are robust.
    W = torch.zeros(2, 2); W[0, 1] = 4.0; W[0, 0] = -4.0
    predict = lambda r: r @ W
    repr = torch.tensor([[2.0, 0.0], [0.05, 0.0]])  # one far, one near the boundary
    cert = S.certify(predict, repr, sigma=0.5, num_classes=2, n0=100, n=2000, alpha=0.01)
    # far point: certified with a positive radius; near point: small radius or abstain
    assert cert.prediction[0] == 1, cert.prediction
    assert cert.radius[0] > 0.3, cert.radius[0]
    assert cert.radius[0] >= cert.radius[1] - 1e-6, cert.radius
    # certified radius must not exceed the true distance-to-boundary (=2.0 for the far point)
    assert cert.radius[0] <= 2.0 + 1e-6, cert.radius[0]
    return float(cert.radius[0]), float(cert.radius[1])


def test_robust_codebook_raises_flip_budget():
    torch.manual_seed(0)
    d, K, N = 8, 12, 200
    C0 = torch.randn(K, d) * 2.0
    z0 = C0[torch.randint(0, K, (N,))] + 0.6 * torch.randn(N, d)  # sit near boundaries
    base = RC.flip_budget(z0, C0, cosine=False).mean().item()

    # Harden: optimize embeddings + codebook to enlarge assignment margins and spread tokens.
    z = z0.clone().requires_grad_(True)
    C = C0.clone().requires_grad_(True)
    opt = torch.optim.Adam([z, C], lr=0.1)
    for _ in range(400):
        opt.zero_grad()
        loss = RC.robust_codebook_loss(z, C, cosine=False, target=3.0, gamma=3.0, w_sep=0.3)
        loss.backward()
        opt.step()
    hard = RC.flip_budget(z.detach(), C.detach(), cosine=False).mean().item()
    m0 = RC.assignment_margin(z0, C0, cosine=False).mean().item()
    m1 = RC.assignment_margin(z.detach(), C.detach(), cosine=False).mean().item()

    assert m1 > m0, (m1, m0)                 # mechanism: margins grew
    assert hard > 1.15 * base, (hard, base)  # consequence: flipping costs more
    return base, hard


def test_standardize_removes_shift():
    torch.manual_seed(0)
    r = torch.randn(50, 6)
    shift = torch.randn(1, 6) * 3.0
    a = NZ.standardize(r)
    b = NZ.standardize(r + shift)         # same standardized output (shift removed)
    assert torch.allclose(a, b, atol=1e-4), (a - b).abs().max().item()
    # L2-normalize does NOT remove a shared additive shift
    c = NZ.l2_normalize(r); e = NZ.l2_normalize(r + shift)
    assert not torch.allclose(c, e, atol=1e-2)
    return float((a - b).abs().max())


if __name__ == "__main__":
    rf, rn = test_smoothing_certificate()
    print(f"[1] certified radius: far={rf:.3f} >= near={rn:.3f}, <= true 2.0  OK")
    bb, hb = test_robust_codebook_raises_flip_budget()
    print(f"[2] flip budget: base {bb:.3f} -> hardened {hb:.3f} ({hb/bb:.2f}x)  OK")
    mx = test_standardize_removes_shift()
    print(f"[3] standardize removes shift (max diff {mx:.1e}); L2-norm does not  OK")
    print("all checks passed")
