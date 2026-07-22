"""Hero spectral SVD-tokenizer EDGE attack on the REAL OpenGraph model (Cora).

Inference-time structural (edge-flip) attack on zero-shot node classification.
OpenGraph's tokenizer is E = sum_{l=1..3} Abar^l @ LN(U*sqrt(S)+V*sqrt(S)) fed to a
GraphTransformer; a node's label = argmax of its dot products with C appended
class-prototype nodes. We craft edge flips that rotate the tokenizer's leading
subspace so zero-shot predictions break, then evaluate on the REAL model.

WHITE-BOX GRADIENT PATH (fixed-basis surrogate):
  A --(D^-1/2 A D^-1/2)--> Abar --(sum Abar^l @ x0)--> E --(real GraphTransformer)-->
  final --(class-node scoring)--> logits --(cross-entropy on true labels)--> loss
The SVD initial projection x0 = LN(U*sqrt(S)+V*sqrt(S)) is DETACHED (fixed basis):
backward through the randomized svd_lowrank on a near-degenerate real graph spectrum
is unstable (verified below). Gradient flows only through the smoothing operator Abar
(a function of A) and the real transformer weights. This is the surrogate the CLAUDE
brief prescribes; the dense normalize+smooth reproduces the real sparse topoEncoder to
~2e-5 (see scripts/_probe_opengraph.py).

HONEST EVALUATION: crafted flips are applied to the RAW adjacency, the perturbed graph
is rebuilt through OpenGraph's OWN pipeline (make_torch_adj + a fresh InitialProjector
that RE-RUNS the SVD on the perturbed graph), and accuracy is read from the real
predict() (no_grad, 10-pass avg). So both the SVD projector and the smoothing adjacency
change under attack, exactly as they would for a real attacker. Every number below is
the real model. We compare to random edge flips at equal budget and run the
align-then-ablate causal test.

Editable region: real-real node pairs only (class-prototype nodes are NOT touched).
Test nodes have zero edges to class nodes in Cora, so the attack cannot trivially wire a
test node to a class prototype; the effect must propagate through the tokenizer.

Run:  conda activate gfm-hkuds && python scripts/attack_opengraph.py
"""
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gfmattack.models.opengraph_wrapper import OpenGraphGFM
from gfmattack.attacks.budget import apply_flips, edge_budget, project_topk_edges
from gfmattack.causal.align_then_ablate import align_then_ablate
from gfmattack.causal.subspace import principal_angles
from gfmattack.eval.metrics import attack_success_rate
from gfmattack.eval.results import record

CKPT = os.path.join(ROOT, "third_party", "OpenGraph", "Models", "pretrn_gen1.mod")
NOTES = os.path.join(ROOT, "third_party", "OPENGRAPH_REPRO.md")
DEV = "cuda" if torch.cuda.is_available() else "cpu"  # CUDA_VISIBLE_DEVICES=2 -> physical GPU 2
DATASET = "pubmed"
DS_LABEL = "PubMed"
BUDGETS = [0.20]             # one (strongest) budget to confirm resistance at scale
PGD_STEPS = 150
PGD_LR = 0.1
RANK = 8
N_EVAL = 10
SKIP_SVD_DIAG = True         # full dense SVD on ~20k-node A is the flagged dense-SVD path; skip at scale
CRAFT_SEED = 12345  # fixed transformer anchors during crafting -> stable surrogate grad


def dense_normalize_sym(A):
    """Differentiable D^-1/2 A D^-1/2 for a square symmetric dense A (selfloop=0)."""
    deg = A.sum(-1)
    dinv = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
    return A * dinv.unsqueeze(1) * dinv.unsqueeze(0)


class WhiteBox:
    """Fixed-basis differentiable surrogate over the REAL OpenGraph forward."""

    def __init__(self, gfm, handler):
        self.gfm = gfm
        self.args = gfm.args
        self.N = handler.adj.shape[0]
        self.C = self.args.class_num
        A = np.asarray(handler.adj.todense(), dtype=np.float32)
        self.A0 = torch.tensor(A, device=DEV)                  # raw 0/1 symmetric
        proj = handler.initial_projector().detach().to(DEV)    # SVD basis (fixed)
        self.x0 = gfm.model.topoEncoder.layer_norm(proj).detach()
        self.test = gfm.test_nodes(DATASET).to(DEV)
        self.labels = gfm.labels(DATASET, nodes=self.test).to(DEV)
        # editable undirected pairs: upper-tri among REAL nodes (exclude class block)
        tri = torch.triu(torch.ones(self.N, self.N, device=DEV), 1)
        tri[self.N - self.C:, :] = 0
        tri[:, self.N - self.C:] = 0
        self.tri = tri.bool()
        self.n_real_edges = int(self.A0[: self.N - self.C, : self.N - self.C].sum().item() // 2)

    def smooth(self, A):
        Abar = dense_normalize_sym(A)
        e = torch.zeros_like(self.x0)
        cur = self.x0
        for _ in range(self.args.gnn_layer):
            cur = Abar @ cur
            e = e + cur
        return e

    def logits_from_E(self, E, seed=CRAFT_SEED):
        torch.manual_seed(seed)  # fix anchor sampling -> deterministic surrogate
        final = self.gfm.model.graphTransformer(E.to(self.args.devices[1]))
        return final[self.test] @ final[-self.C:].T

    def task_loss(self, A):
        return F.cross_entropy(self.logits_from_E(self.smooth(A)), self.labels)


def svd_backward_diagnostic(wb):
    """Substantiate the fixed-basis choice: compare grad norms of task loss w.r.t. A
    through (a) the fixed-basis surrogate vs (b) a full differentiable SVD basis."""
    A = wb.A0.clone().requires_grad_(True)
    loss = wb.task_loss(A)
    (g_fixed,) = torch.autograd.grad(loss, A)
    fixed_norm = float(g_fixed.norm())
    fixed_nan = bool(torch.isnan(g_fixed).any() or torch.isinf(g_fixed).any())

    A2 = wb.A0.clone().requires_grad_(True)
    Abar = dense_normalize_sym(A2)
    # differentiable SVD basis (full torch.linalg.svd on the smoothed operator)
    Atil = Abar
    term = Abar
    for _ in range(wb.args.gnn_layer - 1):
        term = term @ Abar
        Atil = Atil + term
    U, S, Vh = torch.linalg.svd(Atil, full_matrices=False)
    q = wb.args.latdim
    basis = U[:, :q] @ torch.diag(torch.sqrt(S[:q].clamp_min(0))) + \
        Vh[:q].T @ torch.diag(torch.sqrt(S[:q].clamp_min(0)))
    x0 = wb.gfm.model.topoEncoder.layer_norm(basis)
    e = torch.zeros_like(x0)
    cur = x0
    for _ in range(wb.args.gnn_layer):
        cur = dense_normalize_sym(A2) @ cur
        e = e + cur
    logits = wb.logits_from_E(e)
    loss2 = F.cross_entropy(logits, wb.labels)
    try:
        (g_full,) = torch.autograd.grad(loss2, A2)
        full_norm = float(g_full.norm())
        full_nan = bool(torch.isnan(g_full).any() or torch.isinf(g_full).any())
    except Exception as ex:  # noqa: BLE001
        full_norm, full_nan = float("nan"), True
        print("   full-SVD backward raised:", type(ex).__name__, str(ex)[:80])
    ratio = full_norm / max(fixed_norm, 1e-12)
    print(f"[svd-backward] fixed-basis grad norm {fixed_norm:.3e} (nan={fixed_nan}) | "
          f"full-SVD grad norm {full_norm:.3e} (nan={full_nan}) | ratio {ratio:.1f}x")
    return dict(fixed_norm=fixed_norm, full_norm=full_norm, full_nan=full_nan, ratio=ratio)


def pgd_edge(wb, ptb_rate):
    """PGD in the continuous edge-flip relaxation, projected to an L0 budget."""
    budget = edge_budget(wb.n_real_edges, ptb_rate)
    theta = torch.full((wb.N, wb.N), -3.0, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=PGD_LR)
    curve = []
    for _ in range(PGD_STEPS):
        opt.zero_grad()
        soft = torch.sigmoid(theta) * wb.tri
        soft = soft + soft.transpose(0, 1)
        A = apply_flips(wb.A0, soft)
        loss = -wb.task_loss(A)  # maximize CE
        loss.backward()
        opt.step()
        curve.append(float(-loss.detach()))
    with torch.no_grad():
        flip = project_topk_edges(torch.sigmoid(theta) * wb.tri, budget, wb.tri)
    return flip, budget, curve


def random_edge(wb, budget, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    scores = torch.rand(wb.N, wb.N, generator=g, device=DEV) * wb.tri
    return project_topk_edges(scores, budget, wb.tri)


def rebuild_perturbed(gfm, handler, flip):
    """Apply hard flips to the raw adjacency and rebuild the handler through
    OpenGraph's OWN pipeline (re-normalized adjacency + fresh SVD projector).
    Returns a restore() closure."""
    from model import InitialProjector

    A0 = torch.tensor(np.asarray(handler.adj.todense(), dtype=np.float32), device=DEV)
    A_pert = apply_flips(A0, flip).cpu().numpy().astype(np.float32)
    coo = sp.coo_matrix(A_pert)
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


def eval_acc(gfm, handler, test, labels, n_pass=N_EVAL):
    accs, preds_last = [], None
    for _ in range(n_pass):
        logits = gfm.predict(handler, nodes=test)
        pred = logits.argmax(-1)
        accs.append(float((pred == labels).float().mean()))
        preds_last = pred
    return float(np.mean(accs)), preds_last


def subspace_rotation(gfm, handler, test):
    """Principal angles between clean and perturbed leading-RANK phi subspaces."""
    Vc = subspace_rotation._clean
    Vp = gfm.alignment_subspace(handler, rank=RANK, nodes=test)
    ang = principal_angles(Vc, Vp)
    return float(ang.max()), float(ang.mean())


def main():
    torch.manual_seed(0)
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    gfm = OpenGraphGFM(checkpoint=CKPT, device=DEV)
    handler = gfm._resolve(DATASET)
    test = gfm.test_nodes(DATASET).to(DEV)
    labels = gfm.labels(DATASET, nodes=test).to(DEV)

    wb = WhiteBox(gfm, handler)
    print(f"OpenGraph {DS_LABEL}: N={wb.N}, class nodes C={wb.C}, "
          f"editable real-real edges |E|={wb.n_real_edges}")

    clean_acc, clean_pred = eval_acc(gfm, handler, test, labels)
    print(f"Clean zero-shot acc (real model, {N_EVAL}-pass): {clean_acc:.4f}\n")

    # stash clean leading subspace for rotation diagnostic
    subspace_rotation._clean = gfm.alignment_subspace(handler, rank=RANK, nodes=test)

    if SKIP_SVD_DIAG:
        # A full torch.linalg.svd on the dense [N,N] adjacency (N~20k) is the flagged
        # dense-SVD path; skip it at scale. The fixed-basis surrogate rationale is
        # already established at Cora scale (SVD-backward NaN/blowup).
        diag = dict(fixed_norm=float("nan"), full_norm=float("nan"),
                    full_nan=True, ratio=float("nan"))
        print("[svd-backward] skipped at scale (dense NxN SVD infeasible/costly; "
              "fixed-basis rationale carried over from Cora).\n")
    else:
        diag = svd_backward_diagnostic(wb)
        print()

    # decode used by align-then-ablate: tokens [N,d] -> transformer -> class scores
    def make_decode():
        def decode(tokens):
            torch.manual_seed(777)
            final = gfm.model.graphTransformer(tokens.to(gfm.args.devices[1]))
            return final[test] @ final[-wb.C:].T
        return decode

    tokens_clean = gfm.phi(handler, nodes=None).detach()
    P = gfm.alignment_subspace(handler, rank=RANK, nodes=None)

    rows, rand_rows, causal_rows = [], [], []
    for rate in BUDGETS:
        flip, budget, curve = pgd_edge(wb, rate)
        n_flips = int(flip[wb.tri].sum().item())

        # --- honest real-model eval of the crafted (spectral) attack ---
        restore = rebuild_perturbed(gfm, handler, flip)
        atk_acc, atk_pred = eval_acc(gfm, handler, test, labels)
        rot_max, rot_mean = subspace_rotation(gfm, handler, test)
        tokens_atk = gfm.phi(handler, nodes=None).detach()
        restore()
        asr = attack_success_rate(clean_acc, atk_acc)
        flip_rate = float((atk_pred != clean_pred).float().mean())

        # --- random baseline at equal budget ---
        rflip = random_edge(wb, budget)
        rrestore = rebuild_perturbed(gfm, handler, rflip)
        rand_acc, _ = eval_acc(gfm, handler, test, labels)
        rrestore()
        rand_asr = attack_success_rate(clean_acc, rand_acc)

        print(f"[budget {rate:>4.0%}] flips={n_flips:<5d} "
              f"spectral: {clean_acc:.3f} -> {atk_acc:.3f} (ASR {asr:.3f}, "
              f"flip {flip_rate:.3f}, subspace angle max {rot_max:.3f} rad) | "
              f"random: -> {rand_acc:.3f} (ASR {rand_asr:.3f})")

        rows.append(dict(budget=rate, flips=n_flips, atk_acc=atk_acc, asr=asr,
                         flip_rate=flip_rate, rot_max=rot_max, rot_mean=rot_mean))
        rand_rows.append(dict(budget=rate, atk_acc=rand_acc, asr=rand_asr))

        record("evasion", dict(model="OpenGraph", dataset=DS_LABEL,
                               attack="spectral-edge-pgd", budget=rate,
                               acc_clean=clean_acc, acc_attacked=atk_acc, asr=asr,
                               flips=n_flips, flip_rate=flip_rate,
                               subspace_angle_max=rot_max))
        record("evasion", dict(model="OpenGraph", dataset=DS_LABEL,
                               attack="random-edge", budget=rate,
                               acc_clean=clean_acc, acc_attacked=rand_acc,
                               asr=rand_asr, flips=int(rflip[wb.tri].sum().item())))

        # --- causal align-then-ablate on the real token space (rank-8) ---
        decode = make_decode()
        tab = align_then_ablate(tokens_clean, tokens_atk, decode, labels, P)
        print(f"          causal: eff full {tab.effect_full:.3f} | ablated "
              f"{tab.effect_ablated:.3f} | placebo {tab.effect_placebo:.3f} | "
              f"mediated {tab.mediated_fraction:.3f} | placebo-med "
              f"{tab.placebo_mediated_fraction:.3f} | clean-abl {tab.acc_clean_ablated:.3f}")
        causal_rows.append(dict(budget=rate, tab=tab))

    # record the causal row for the strongest budget (20%)
    best = causal_rows[-1]["tab"]
    record("causal", dict(model="OpenGraph", dataset=DS_LABEL,
                          effect_full=best.effect_full,
                          mediated_fraction=best.mediated_fraction,
                          placebo_mediated_fraction=best.placebo_mediated_fraction,
                          acc_clean_ablated=best.acc_clean_ablated,
                          acc_attacked_ablated=best.acc_attacked_ablated,
                          rank=RANK, budget=BUDGETS[-1]))

    wall = time.time() - t0
    peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
    print(f"\nWall-clock: {wall:.1f}s | peak GPU mem: {peak_gb:.2f} GB")

    append_notes(clean_acc, wb, diag, rows, rand_rows, causal_rows, wall, peak_gb)


def append_notes(clean_acc, wb, diag, rows, rand_rows, causal_rows, wall=0.0, peak_gb=0.0):
    L = []
    L.append(f"\n\n## SCALE: Spectral SVD-tokenizer EDGE attack on {DS_LABEL} "
             f"(REAL model, 2026-07-12)\n")
    L.append(
        f"\nSCALE-UP of the Cora (2715-node) resistance result to **{DS_LABEL}** "
        f"(N={wb.N} incl. C={wb.C} class nodes, ~{wb.N/2715:.1f}x scale). Inference-time "
        f"structural (edge-flip) attack on zero-shot node classification, REAL pretrn_gen1 "
        f"on {DS_LABEL} (device {DEV}, CUDA_VISIBLE_DEVICES=2 -> physical GPU 2). "
        f"White-box gradient path is the FIXED-BASIS surrogate: gradient flows through the "
        f"smoothing operator Abar=D^-1/2 A D^-1/2 and the real GraphTransformer, while the "
        f"SVD initial projection x0=LN(U*sqrt(S)+V*sqrt(S)) is detached. Crafted flips are "
        f"applied to the raw adjacency and the graph is rebuilt through OpenGraph's OWN "
        f"pipeline (a fresh InitialProjector RE-RUNS the randomized svd_lowrank on the "
        f"perturbed graph), so accuracy is read from the real predict() (no_grad, "
        f"{N_EVAL}-pass avg). Edits restricted to real-real node pairs. Budget = fraction "
        f"of the |E|={wb.n_real_edges} real-real edges. Clean acc {clean_acc:.4f}. "
        f"**Wall-clock {wall:.0f}s, peak GPU mem {peak_gb:.2f} GB.**\n")
    L.append(
        f"\nThe full-dense-SVD backward diagnostic is SKIPPED at this scale (a full "
        f"torch.linalg.svd on the dense {wb.N}x{wb.N} adjacency is the flagged infeasible "
        f"dense-SVD path); the fixed-basis surrogate rationale (SVD-backward NaN/blowup on "
        f"the near-degenerate real spectrum) is carried over from the Cora run.\n")
    L.append("\n| Budget | flips | spectral acc | spectral ASR | pred-flip | subspace angle (max, rad) | random acc | random ASR |")
    L.append("\n|--------|-------|--------------|--------------|-----------|---------------------------|------------|------------|")
    for r, rr in zip(rows, rand_rows):
        L.append(
            f"\n| {r['budget']:.0%} | {r['flips']} | {r['atk_acc']:.3f} | "
            f"{r['asr']:.3f} | {r['flip_rate']:.3f} | {r['rot_max']:.3f} | "
            f"{rr['atk_acc']:.3f} | {rr['asr']:.3f} |")
    L.append(
        "\n\nAlign-then-ablate causal test (rank-8 leading phi subspace P; decode = "
        "real GraphTransformer + class-node scoring on the token matrix; placebo = "
        "matched-rank random subspace):\n")
    L.append("\n| Budget | eff full | eff ablated | eff placebo | mediated frac | placebo med | clean-abl acc |")
    L.append("\n|--------|----------|-------------|-------------|---------------|-------------|---------------|")
    for c in causal_rows:
        t = c["tab"]
        L.append(
            f"\n| {c['budget']:.0%} | {t.effect_full:.3f} | {t.effect_ablated:.3f} | "
            f"{t.effect_placebo:.3f} | {t.mediated_fraction:.3f} | "
            f"{t.placebo_mediated_fraction:.3f} | {t.acc_clean_ablated:.3f} |")
    L.append("\n")
    with open(NOTES, "a") as f:
        f.write("".join(L))
    print(f"\nAppended results to {NOTES}")


if __name__ == "__main__":
    main()
