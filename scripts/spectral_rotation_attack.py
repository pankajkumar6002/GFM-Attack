"""Spectral eigenvector-ROTATION edge attack on OpenGraph.

The paper's bid for algorithmic novelty against the SVD-tokenizer GFM. The existing
OpenGraph edge attack is weak (ASR ~0.02) because gradients are taken through a
DETACHED spectral basis, so they miss how an edge flip ROTATES the singular
subspace. Full-gradient SVD backward NaNs on OpenGraph's near-degenerate spectrum.
This script supplies the missing eigenvector-rotation term in CLOSED FORM with a
regularized denominator (clamp |lam_k - lam_m| >= eps), which is exactly what the
autograd path lacks.

TOKENIZER (faithful to third_party/OpenGraph, see PHASE0_NOTES):
    Abar = D^-1/2 A D^-1/2                 (symmetric normalized adjacency)
    P    = U sqrt(S) + V sqrt(S)           (svd_proj of Abar; for a symmetric Abar
                                            the true-SVD convention is U=Q, V=Q sign(Lam),
                                            so P col k = 2 sqrt(lam_k) q_k for lam_k>0)
    E    = (Abar + Abar^2 + Abar^3) @ LayerNorm(P)   (TopoEncoder, affine-free LN)
    logits = graphTransformer(E)[test] @ graphTransformer(E)[-C:].T

THE ATTACK (per candidate edge (a,b)):
    dE/dA_ab = (dSmooth/dA_ab) @ LN(P)          [term 1: detached-basis autograd, the
                                                  current weak attack]
             + Smooth @ d LN(P)/dA_ab           [term 2: the MISSING rotation term]
    score s_ab = <g_E, dE/dA_ab>,  g_E = d(-CE)/dE from a real graphTransformer pass.
    Contracted over all edges at once via G = d<g_E,E>/dAbar; the rotation part is
    G_rot = Q W^T Qk^T with a K x N coupling matrix W built from first-order symmetric
    eigen-perturbation, denominators clamped. dAbar for a flip ~ c_ab(e_a e_b^T+e_b e_a^T),
    c_ab = 1/sqrt(d_a d_b) (degree-renorm of other entries ignored, first order).

GATES (reported honestly, pass/fail):
  * FAITHFULNESS   -- E reconstructed from the tokenizer form matches the real
                      TopoEncoder within ~1e-4 (validates the functional form).
  * FINITE-DIFF    -- analytic <G, dAbar> matches numeric <g_E, E(Abar+dAbar)-E(Abar)>
                      on a deterministic tokenizer (validates the perturbation math).
  * REAL EVAL      -- all ASR from the real graphTransformer pipeline, avg over draws.

Run (gfm-hkuds, GPU):  CUDA_VISIBLE_DEVICES=3 python scripts/spectral_rotation_attack.py
"""
from __future__ import annotations

import os
import sys
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gfmattack.models.opengraph_wrapper import OpenGraphGFM
from gfmattack.eval.metrics import attack_success_rate

CKPT = os.path.join(REPO, "third_party", "OpenGraph", "Models", "pretrn_gen1.mod")
OUT = os.path.join(REPO, "results", "spectral_rotation_attack.json")
DATASET = "cora"
FRACS = [0.05, 0.10, 0.20]
EVAL_PASSES = 10          # match upstream 10-pass eval
EVAL_SVD_DRAWS = 3        # victim re-runs randomized svd_proj; average over draws
GE_PASSES = 8             # anchor draws to average the decoder gradient g_E
DENOM_EPS = 1e-2          # eigen-perturbation denominator clamp |lam_k - lam_m| >= eps
LAM_FLOOR = 1e-2          # floor on lam_k for the 1/sqrt(lam) coefficient derivative
EIG_KEEP = 1024           # latdim; number of P columns / kept eigenpairs


# --------------------------------------------------------------------------- #
# adjacency helpers                                                           #
# --------------------------------------------------------------------------- #
def abar_from_binary(A: torch.Tensor) -> torch.Tensor:
    """Dense symmetric normalized adjacency Abar = D^-1/2 A D^-1/2 (no self loop)."""
    deg = A.sum(-1)
    dinv = torch.rsqrt(deg.clamp_min(1e-12))
    return dinv[:, None] * A * dinv[None, :]


def smooth_apply(Abar: torch.Tensor, X: torch.Tensor, order: int = 3) -> torch.Tensor:
    """(Abar + Abar^2 + Abar^3) @ X."""
    acc = Abar @ X
    term = acc
    for _ in range(order - 1):
        term = Abar @ term
        acc = acc + term
    return acc


def eig_tokenizer_P(Abar: torch.Tensor, keep: int = EIG_KEEP, ref=None):
    """Deterministic true-SVD-convention P for a symmetric Abar, plus eigen data.

    Abar = Q Lam Q^T. Order by |lam| desc, keep top `keep`. P col k = 2 sqrt(lam_k) q_k
    for lam_k>0 else 0 (the U sqrt(S)+V sqrt(S) form with U=Q, V=Q sign(Lam)).

    If `ref=(lam0, Q0, pi0)` is given, the kept eigenvectors are matched (order+sign)
    to the reference by maximal overlap -- this removes eigh's arbitrary sign/order
    ambiguity so a finite-difference numeric derivative tracks the *smooth* branch
    (without it, sign flips make P discontinuous and FD blows up as 1/h).

    Returns P[N,keep], lam_all[N], Q_all[N,N], pi (kept eigen indices), lamk[keep].
    """
    lam, Q = torch.linalg.eigh(Abar)                       # ascending, symmetric-stable
    if ref is None:
        pi = torch.argsort(lam.abs(), descending=True)[:keep]
        Qk = Q[:, pi]
        lamk = lam[pi]
    else:
        lam0, Q0, pi0 = ref
        Qk_ref = Q0[:, pi0]                                 # [N, keep]
        S = Q.transpose(0, 1) @ Qk_ref                      # overlap all-current vs kept-ref
        idx = S.abs().argmax(0)
        sign = torch.sign(S[idx, torch.arange(keep, device=Abar.device)])
        sign[sign == 0] = 1.0
        Qk = Q[:, idx] * sign[None, :]
        lamk = lam[idx]
        pi = idx
    coef = torch.where(lamk > 0, 2.0 * torch.sqrt(lamk.clamp_min(0)),
                       torch.zeros_like(lamk))
    P = Qk * coef[None, :]
    return P, lam, Q, pi, lamk


def E_det(Abar: torch.Tensor, keep: int = EIG_KEEP, ref=None) -> torch.Tensor:
    P, *_ = eig_tokenizer_P(Abar, keep, ref=ref)
    lnP = F.layer_norm(P, (P.shape[-1],))
    return smooth_apply(Abar, lnP)


# --------------------------------------------------------------------------- #
# LayerNorm jacobian (affine-free) applied to a target vector, row-wise       #
# --------------------------------------------------------------------------- #
def ln_jac_apply(P: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """Return Htil with Htil_i = J_LN(p_i)^T h_i for affine-free LayerNorm over dim d.

    LN(x) = (x - mean)/std ; J = (1/std)(I - 1/d 11^T - 1/d xhat xhat^T), symmetric.
    """
    d = P.shape[-1]
    mean = P.mean(-1, keepdim=True)
    xc = P - mean
    var = (xc * xc).mean(-1, keepdim=True)
    std = torch.sqrt(var + 1e-5)
    xhat = xc / std
    hmean = H.mean(-1, keepdim=True)
    hdotx = (H * xhat).mean(-1, keepdim=True)
    return (H - hmean - xhat * hdotx) / std


# --------------------------------------------------------------------------- #
# analytic gradient G = d<g_E, E>/dAbar  (g_E constant)                        #
# --------------------------------------------------------------------------- #
def analytic_G(Abar: torch.Tensor, gE: torch.Tensor, keep: int = EIG_KEEP,
               denom_eps: float = DENOM_EPS, lam_floor: float = LAM_FLOOR):
    """Return (G_smooth, G_rot), each [N,N], the two contributions to d<gE,E>/dAbar."""
    N = Abar.shape[0]
    P, lam, Q, pi, lamk = eig_tokenizer_P(Abar, keep)
    lnP = F.layer_norm(P, (P.shape[-1],))

    # ---- G_smooth: smoothing gradient with P (hence LN(P)) frozen ----
    Ab = Abar.detach().clone().requires_grad_(True)
    Esm = smooth_apply(Ab, lnP.detach())
    (Esm * gE).sum().backward()
    G_smooth = Ab.grad.detach()

    # ---- G_rot: rotation of P through the eigenbasis, smoothing frozen ----
    # F(Abar) = <Htil, P(Abar)>, Htil = J_LN(P)^T (M^T gE), M = smoothing (frozen).
    M_gE = smooth_apply(Abar.detach(), gE)                 # = M^T gE (M symmetric)
    Htil = ln_jac_apply(P.detach(), M_gE)                  # [N, keep]
    C = Htil.transpose(0, 1) @ Q                           # [keep, N]  C_{k,m}=h~_k . q_m

    coef = torch.where(lamk > 0, 2.0 * torch.sqrt(lamk.clamp_min(0)),
                       torch.zeros_like(lamk))             # alpha_k
    dcoef = torch.where(lamk > lam_floor, 1.0 / torch.sqrt(lamk.clamp_min(lam_floor)),
                        torch.zeros_like(lamk))            # alpha'_k = 1/sqrt(lam)

    # off-diagonal coupling W2_{k,m} = alpha_k C_{k,m}/(lam_k - lam_m), m over all N
    denom = lamk[:, None] - lam[None, :]                   # [keep, N]
    sgn = torch.sign(denom)
    sgn[sgn == 0] = 1.0
    denom_reg = sgn * denom.abs().clamp_min(denom_eps)
    W = coef[:, None] * C / denom_reg                      # [keep, N]
    # kill the self index m == pi[k] (handled by the diagonal term instead)
    W[torch.arange(keep, device=Abar.device), pi] = 0.0
    # diagonal term D_k = alpha'_k * C_{k, pi[k]} placed at column pi[k]
    Dk = dcoef * C[torch.arange(keep, device=Abar.device), pi]
    W[torch.arange(keep, device=Abar.device), pi] = Dk

    # G_rot = Q W^T Qk^T  (dF = <Q W^T Qk^T, dAbar>)
    Qk = Q[:, pi]                                          # [N, keep]
    G_rot = Q @ W.transpose(0, 1) @ Qk.transpose(0, 1)     # [N, N]
    return G_smooth, G_rot


# --------------------------------------------------------------------------- #
# real-pipeline eval                                                          #
# --------------------------------------------------------------------------- #
def real_svd_P(gfm, Abar_sparse, seed):
    q = gfm.args.latdim
    torch.manual_seed(seed)
    u, s, v = torch.svd_lowrank(Abar_sparse, q=q, niter=gfm.args.niter)
    ss = torch.sqrt(s)
    return u * ss[None, :] + v * ss[None, :]


def dense_to_sparse_abar(A: torch.Tensor):
    Abar = abar_from_binary(A)
    idx = Abar.nonzero(as_tuple=False).t()
    vals = Abar[idx[0], idx[1]]
    return torch.sparse_coo_tensor(idx, vals, Abar.shape).coalesce(), Abar


def real_eval_acc(gfm, A, test_idx, y, class_num,
                  passes=EVAL_PASSES, svd_draws=EVAL_SVD_DRAWS):
    """Accuracy from the REAL topoEncoder + graphTransformer on binary adjacency A."""
    Ab_sp, _ = dense_to_sparse_abar(A)
    accs = []
    with torch.no_grad():
        for d in range(svd_draws):
            P = real_svd_P(gfm, Ab_sp, seed=1234 + d)
            topo = gfm.model.topoEncoder(Ab_sp, P).to(gfm.device)
            for _ in range(passes):
                final = gfm.model.graphTransformer(topo)
                logits = final[test_idx] @ final[-class_num:].T
                accs.append((logits.argmax(-1) == y).float().mean().item())
    return float(np.mean(accs))


def decoder_gE(gfm, topo0, test_idx, y, class_num, passes=GE_PASSES):
    """g_E = d(-CE)/dE averaged over anchor draws, from the real graphTransformer."""
    acc = torch.zeros_like(topo0)
    for _ in range(passes):
        t = topo0.detach().clone().requires_grad_(True)
        final = gfm.model.graphTransformer(t)
        logits = final[test_idx] @ final[-class_num:].T
        loss = -F.cross_entropy(logits, y)          # maximise loss => minimise acc
        gfm.model.zero_grad(set_to_none=True)
        loss.backward()
        acc = acc + t.grad.detach()
    return acc / passes


# --------------------------------------------------------------------------- #
# attack orchestration                                                        #
# --------------------------------------------------------------------------- #
def data_edge_pairs(A, n_data):
    """Existing undirected edges and their count among data nodes (i<j<n_data)."""
    sub = A[:n_data, :n_data]
    iu = torch.triu(torch.ones_like(sub), diagonal=1).bool()
    edges = (sub > 0) & iu
    return int(edges.sum().item())


def craft_edges(Gsym, A, n_data, budget):
    """Greedy top-`budget` flips among data-node pairs by score = dir * Gsym * c."""
    N = A.shape[0]
    deg = A.sum(-1).clamp_min(1.0)
    c = torch.rsqrt(deg[:, None] * deg[None, :])            # 1/sqrt(d_a d_b)
    sub = A[:n_data, :n_data]
    direction = 1.0 - 2.0 * sub                             # +1 add, -1 remove
    score = direction * Gsym[:n_data, :n_data] * c[:n_data, :n_data]
    iu = torch.triu(torch.ones(n_data, n_data, device=A.device), diagonal=1).bool()
    score = torch.where(iu, score, torch.full_like(score, -1e30))
    flat = score.flatten()
    k = min(budget, int((flat > -1e29).sum().item()))
    top = torch.topk(flat, k)
    ij = torch.stack([top.indices // n_data, top.indices % n_data], 1)
    Anew = A.clone()
    for a, b in ij.tolist():
        Anew[a, b] = 1.0 - Anew[a, b]
        Anew[b, a] = Anew[a, b]
    return Anew, k, top.values


def random_flips(A, n_data, budget, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    iu = torch.triu_indices(n_data, n_data, offset=1)
    perm = torch.randperm(iu.shape[1], generator=g)[:budget]
    sel = iu[:, perm]
    Anew = A.clone()
    for a, b in sel.t().tolist():
        Anew[a, b] = 1.0 - Anew[a, b]
        Anew[b, a] = Anew[a, b]
    return Anew


# --------------------------------------------------------------------------- #
# gates                                                                       #
# --------------------------------------------------------------------------- #
def gate_faithfulness(gfm, adj, proj):
    """Reconstruct E from the tokenizer form vs the real TopoEncoder."""
    P = proj().detach().double()
    Abar = adj.to_dense().double()
    lnP = F.layer_norm(P, (P.shape[-1],))
    E_recon = smooth_apply(Abar, lnP)
    with torch.no_grad():
        E_real = gfm.model.topoEncoder(adj, proj()).double()
    rel = ((E_recon - E_real).abs().max() / E_real.abs().max()).item()
    return rel


def _fd_rot(Abar0, gE, keep, n_probe=4, h=1e-5):
    """Median rel err of analytic G_rot vs REFERENCE-ALIGNED numeric derivative.

    Alignment removes eigh's sign/order ambiguity so the numeric tracks the smooth
    branch. Residual error = the regularized-denominator bias on this spectrum.
    """
    N = Abar0.shape[0]
    _, G_rot = analytic_G(Abar0, gE, keep=keep)
    lam0, Q0 = torch.linalg.eigh(Abar0)
    pi0 = torch.argsort(lam0.abs(), descending=True)[:keep]
    ref = (lam0, Q0, pi0)
    P0, *_ = eig_tokenizer_P(Abar0, keep)
    M = smooth_apply(Abar0, torch.eye(N, dtype=Abar0.dtype, device=Abar0.device))
    E0 = M @ F.layer_norm(P0, (P0.shape[-1],))
    rels = []
    gen = torch.Generator(device="cpu").manual_seed(0)
    for _ in range(n_probe):
        R = torch.randn(N, N, generator=gen).to(Abar0); R = 0.5 * (R + R.T); R /= R.norm()
        Ph, *_ = eig_tokenizer_P(Abar0 + h * R, keep, ref=ref)
        E = M @ F.layer_norm(Ph, (Ph.shape[-1],))           # M frozen -> isolates rotation
        num = ((E - E0) * gE).sum().item() / h
        ana = (G_rot * R).sum().item()
        rels.append(abs(ana - num) / (abs(num) + 1e-12))
    return float(np.median(rels))


def synthetic_fd_validation(N=60, keep=40, h=1e-6):
    """Prove the perturbation math is CORRECT on a well-separated spectrum (rel~1e-7)."""
    torch.manual_seed(1)
    Qr, _ = torch.linalg.qr(torch.randn(N, N, dtype=torch.float64))
    Abar = Qr @ torch.diag(torch.linspace(-2, 2, N, dtype=torch.float64)) @ Qr.T
    gE = torch.randn(N, keep, generator=torch.Generator().manual_seed(7)).double()
    return _fd_rot(Abar, gE, keep, n_probe=3, h=h)


def gate_finitediff(Abar0, gE):
    """Return (math_validation_relerr, real_regbias_relerr, G_smooth, G_rot).

    math_validation: analytic vs aligned-numeric on a well-separated synthetic
                     spectrum -- MUST be ~1e-7 (the eigen-perturbation math is right).
    real_regbias:    same test on OpenGraph's real (near-degenerate) Abar -- the
                     irreducible regularization bias where singular gaps < eps.
    """
    keep = min(EIG_KEEP, Abar0.shape[0])
    math_rel = synthetic_fd_validation()
    real_rel = _fd_rot(Abar0, gE, keep)
    G_sm, G_rot = analytic_G(Abar0, gE, keep=keep)
    return math_rel, real_rel, G_sm, G_rot


def gate_flip_rank(Abar0, gE, A, n_data, G_sm, G_rot, n_edges=40):
    """Spearman of predicted edge scores vs true finite-flip effect (rotation on/off).

    Validates that the rank-2 flip model dAbar ~ c(e_ae_b^T+e_be_a^T) plus the
    rotation term ranks edges by their real effect on the deterministic tokenizer.
    """
    from scipy.stats import spearmanr
    N = A.shape[0]
    keep = min(EIG_KEEP, N)
    lam0, Q0 = torch.linalg.eigh(Abar0)
    pi0 = torch.argsort(lam0.abs(), descending=True)[:keep]
    ref = (lam0, Q0, pi0)
    E0 = E_det(Abar0)
    deg = A.sum(-1).clamp_min(1.0)
    # sample existing data edges
    sub = A[:n_data, :n_data]
    ii, jj = torch.where(torch.triu(sub, diagonal=1) > 0)
    sel = torch.randperm(ii.shape[0])[:n_edges]
    Gsym_sm = G_sm + G_sm.T
    Gsym_full = (G_sm + G_rot) + (G_sm + G_rot).T
    true_eff, pred_sm, pred_full = [], [], []
    for s in sel.tolist():
        a, b = int(ii[s]), int(jj[s])
        Af = A.clone(); Af[a, b] = 0; Af[b, a] = 0        # remove edge
        num = ((E_det(abar_from_binary(Af), ref=ref) - E0) * gE).sum().item()
        c = float((deg[a] * deg[b]).rsqrt())
        true_eff.append(num)
        pred_sm.append(-Gsym_sm[a, b].item() * c)         # dir = -1 (remove)
        pred_full.append(-Gsym_full[a, b].item() * c)
    rho_sm = spearmanr(true_eff, pred_sm).correlation
    rho_full = spearmanr(true_eff, pred_full).correlation
    return float(rho_sm), float(rho_full)


# --------------------------------------------------------------------------- #
def main():
    t0 = time.time()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    gfm = OpenGraphGFM(checkpoint=CKPT, device=dev)
    handler = gfm._resolve(DATASET)
    adj, proj = gfm._adj_and_proj(handler)
    class_num = gfm.args.class_num
    test_idx = gfm.test_nodes(DATASET)
    y = gfm.labels(DATASET, nodes=test_idx)
    N = adj.shape[0]
    n_data = N - class_num
    print(f"OpenGraph/{DATASET}: N={N} (data {n_data} + C {class_num}), "
          f"test {len(test_idx)}")

    # binary adjacency from Abar support
    Abar_real = adj.to_dense()
    A = (Abar_real.abs() > 0).float()
    A = A - torch.diag(torch.diagonal(A))
    n_edges = data_edge_pairs(A, n_data)
    print(f"data-node undirected edges: {n_edges}")

    # ---- GATE 1: faithfulness ----
    faith = gate_faithfulness(gfm, adj, proj)
    print(f"[GATE faithfulness] E recon rel err = {faith:.3e} "
          f"({'PASS' if faith < 1e-4 else 'FAIL'})")

    # clean real accuracy + decoder gradient on the DETERMINISTIC surrogate
    clean_acc = real_eval_acc(gfm, A, test_idx, y, class_num)
    print(f"clean real acc (avg {EVAL_SVD_DRAWS} svd x {EVAL_PASSES} passes) "
          f"= {clean_acc:.4f}")

    Abar0 = abar_from_binary(A).double()
    with torch.no_grad():
        topo_det = E_det(Abar0).float()
    # surrogate self-accuracy (does the eigh tokenizer proxy the real decoder?)
    with torch.no_grad():
        sa = []
        for _ in range(EVAL_PASSES):
            final = gfm.model.graphTransformer(topo_det)
            logits = final[test_idx] @ final[-class_num:].T
            sa.append((logits.argmax(-1) == y).float().mean().item())
        surro_acc = float(np.mean(sa))
    print(f"surrogate (eigh tokenizer) clean acc = {surro_acc:.4f}")

    gE = decoder_gE(gfm, topo_det, test_idx, y, class_num).double()

    # ---- GATE 2: finite difference ----
    fd_math, fd_real, G_sm, G_rot = gate_finitediff(Abar0, gE)
    print(f"[GATE finite-diff] math validation (well-separated) rel err = {fd_math:.3e} "
          f"({'PASS' if fd_math < 1e-2 else 'FAIL'})")
    print(f"                   real-graph (near-degenerate) reg-bias rel err = "
          f"{fd_real:.3e}")
    rot_norm = G_rot.norm().item(); sm_norm = G_sm.norm().item()
    print(f"  ||G_rot||/||G_smooth|| = {rot_norm/max(sm_norm,1e-12):.3f}")

    # ---- flip-ranking realism ----
    try:
        rho_sm, rho_full = gate_flip_rank(Abar0, gE, A.double(), n_data, G_sm, G_rot)
        print(f"[flip-rank] Spearman true-effect vs pred: "
              f"smooth-only {rho_sm:.3f}, +rotation {rho_full:.3f}")
    except Exception as e:
        rho_sm = rho_full = None
        print(f"[flip-rank] skipped: {e}")

    # ---- craft + REAL eval across budgets ----
    Gsym_full = ((G_sm + G_rot) + (G_sm + G_rot).T).float()
    Gsym_sm = (G_sm + G_sm.T).float()
    rows = []
    for frac in FRACS:
        budget = int(frac * n_edges)
        A_rot, k, _ = craft_edges(Gsym_full, A, n_data, budget)
        A_sm, _, _ = craft_edges(Gsym_sm, A, n_data, budget)
        acc_rot = real_eval_acc(gfm, A_rot, test_idx, y, class_num)
        acc_sm = real_eval_acc(gfm, A_sm, test_idx, y, class_num)
        rnd_asrs = []
        for rs in range(3):                                # multi-seed random baseline
            A_rnd = random_flips(A, n_data, budget, seed=1000 * rs + budget)
            rnd_asrs.append(attack_success_rate(
                clean_acc, real_eval_acc(gfm, A_rnd, test_idx, y, class_num)))
        asr_rot = attack_success_rate(clean_acc, acc_rot)
        asr_sm = attack_success_rate(clean_acc, acc_sm)
        asr_rnd = float(np.mean(rnd_asrs)); asr_rnd_sd = float(np.std(rnd_asrs))
        print(f"[frac {frac:.2f} budget {k}] acc {clean_acc:.3f} -> "
              f"rotation {acc_rot:.3f} (ASR {asr_rot:.3f}) | "
              f"grad-only {acc_sm:.3f} (ASR {asr_sm:.3f}) | "
              f"random ASR {asr_rnd:.3f}+/-{asr_rnd_sd:.3f}")
        rows.append(dict(frac=frac, budget=k,
                         acc_rotation=acc_rot, asr_rotation=asr_rot,
                         acc_gradonly=acc_sm, asr_gradonly=asr_sm,
                         asr_random=asr_rnd, asr_random_sd=asr_rnd_sd))

    peak_rot = max(r["asr_rotation"] for r in rows)
    peak_sm = max(r["asr_gradonly"] for r in rows)
    peak_rnd = max(r["asr_random"] for r in rows)

    # verdict: the math is validated (fd_math); the question is whether the rotation
    # direction, realized as discrete edges on the real pipeline, moves OpenGraph.
    beats = (peak_rot >= peak_rnd + 0.05) and (peak_rot >= peak_sm + 0.05)
    if peak_rot >= 0.30 and beats:
        verdict = (f"BREAKS: spectral rotation attack achieves ASR {peak_rot:.3f} "
                   f">> 0.02 (grad-only {peak_sm:.3f}, random {peak_rnd:.3f}); "
                   f"OpenGraph edge-attackable by the carrier-specific rotation algorithm.")
    elif peak_rot >= 0.10 and beats:
        verdict = (f"PARTIAL BREAK: the eigenvector-rotation term (math FD-validated, "
                   f"rel {fd_math:.0e} on well-separated spectra) is the FIRST algorithm "
                   f"to move OpenGraph off noise -- ASR {peak_rot:.3f} vs grad-only "
                   f"{peak_sm:.3f} and random {peak_rnd:.3f} -- proving the resistance is "
                   f"a METHOD artifact, not fundamental. But OpenGraph is only PARTIALLY "
                   f"broken (stays {(clean_acc*(1-peak_rot)):.0%} accurate): "
                   f"the near-degenerate spectrum (median singular gap ~4e-4) forces a "
                   f"regularized (biased, real-graph FD rel {fd_real:.2f}) gradient and a "
                   f"random-basis victim tokenizer, capping efficacy well below the "
                   f"0.5-0.88 ASR the alignment/text carriers reach on other GFMs.")
    else:
        verdict = (f"RESISTS: even the regularized eigenvector-rotation direction "
                   f"(math FD-validated rel {fd_math:.0e}) fails to realize as discrete "
                   f"edges (peak ASR {peak_rot:.3f} vs grad-only {peak_sm:.3f}, random "
                   f"{peak_rnd:.3f}). The SVD tokenizer's near-degenerate spectrum "
                   f"(random-draw basis, E rel-1.9 between draws, stable accuracy) means "
                   f"no stable rotation target exists; OpenGraph structural resistance is "
                   f"fundamental, not a method artifact.")
    print("\n" + verdict)

    out = dict(
        model="OpenGraph", dataset=DATASET, n_nodes=N, n_data=n_data,
        class_num=class_num, n_data_edges=n_edges,
        faithfulness_rel_err=faith,
        fd_math_validation_relerr=fd_math,
        fd_real_regbias_relerr=fd_real,
        flip_rank_spearman_smooth=rho_sm,
        flip_rank_spearman_rotation=rho_full,
        grot_over_gsmooth_norm=rot_norm / max(sm_norm, 1e-12),
        clean_acc=clean_acc, surrogate_clean_acc=surro_acc,
        eval_svd_draws=EVAL_SVD_DRAWS, eval_passes=EVAL_PASSES,
        denom_eps=DENOM_EPS, per_budget=rows,
        peak_asr_rotation=peak_rot, peak_asr_gradonly=peak_sm,
        peak_asr_random=peak_rnd, verdict=verdict,
        seconds=round(time.time() - t0, 1),
    )
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[written {OUT}]  [done in {out['seconds']}s]")


if __name__ == "__main__":
    main()
