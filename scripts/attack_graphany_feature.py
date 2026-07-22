"""High-leverage INPUT-SPACE FEATURE attack on the real GraphAny model.

The fusion-only attack (scripts/attack_graphany_fusion.py) perturbs the dist feature
(phi) directly and can only reweight fixed spectral channels -> ASR ceiling ~0.12.
This attack perturbs the NODE FEATURES X. That changes the propagated features F_c and
hence the LinearGNN channel logits Yhat_c = F_c @ pinv(F_c[ref]) @ Y_ref THEMSELVES,
not just their fusion weights. It is the higher-leverage lever.

Differentiability (see GRAPHANY_ATTACK_NOTES.md, this file's header answer to Q1):
  X --(linear propagation A)--> F_c --(pinv solve)--> Yhat_c --(dist)--> phi --(MLP)--> fused
Every step is a differentiable torch op EXCEPT `dist`, which in the real model is the
non-differentiable sklearn `_binary_search_perplexity` (graphany/data.py:27,45 AND
graphany/model.py:31-51 -- BOTH the data pipeline and model.compute_dist route through
it). We reimplement that one step (entropy-normalized conditional gaussian) in pure torch
(`torch_compute_dist`), validated to match the sklearn output to ~1e-6 mean abs err and to
reproduce clean acc 0.7940 exactly. So this is a genuine WHITE-BOX PGD attack: gradients
come from the differentiable reimplementation, and every reported number is then RE-
EVALUATED on GraphAny's ACTUAL pipeline (gelss lstsq + sklearn dist + trained MLP).

Run:  conda activate gfm-graphany && python scripts/attack_graphany_feature.py
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gfmattack.models.graphany_wrapper import GraphAnyGFM
from gfmattack.causal.align_then_ablate import align_then_ablate

CKPT = os.path.join(ROOT, "third_party", "GraphAny", "checkpoints", "graph_any_arxiv.pt")
NOTES = os.path.join(ROOT, "third_party", "GRAPHANY_ATTACK_NOTES.md")
EPS_LIST = (0.05, 0.1, 0.2)
N_STEPS = 60
RANK = 6


# ---- differentiable reimplementation of GraphAny's entropy-normalized dist ----
def torch_cond_gaussian(sqdist, target_entropy_nats, n_iter=60):
    """Per-row conditional gaussian P (diagonal excluded), matching sklearn
    _binary_search_perplexity via unrolled (differentiable) bisection on beta."""
    k = sqdist.shape[-1]
    eye = torch.eye(k, dtype=torch.bool, device=sqdist.device)
    NEG = torch.finfo(sqdist.dtype).min
    beta = torch.ones(sqdist.shape[:-1], device=sqdist.device, dtype=sqdist.dtype)
    bmin = torch.full_like(beta, -float("inf"))
    bmax = torch.full_like(beta, float("inf"))
    for _ in range(n_iter):
        logits = (-beta.unsqueeze(-1) * sqdist).masked_fill(eye, NEG)
        logP = torch.log_softmax(logits, dim=-1)
        H = -(logP.exp() * logP).masked_fill(eye, 0.0).sum(-1)  # nats
        inc = (H - target_entropy_nats) > 0  # entropy too high -> raise beta
        bmin = torch.where(inc, beta, bmin)
        bmax = torch.where(~inc, beta, bmax)
        beta_up = torch.where(torch.isinf(bmax), beta * 2.0, (beta + bmax) / 2.0)
        beta_dn = torch.where(torch.isinf(bmin), beta / 2.0, (beta + bmin) / 2.0)
        beta = torch.where(inc, beta_up, beta_dn)
    P = torch.softmax((-beta.unsqueeze(-1) * sqdist).masked_fill(eye, NEG), dim=-1)
    return P.masked_fill(eye, 0.0)


def torch_compute_dist(y_feat, entropy=1):
    tgt = float(np.log(np.exp2(entropy)))
    d = torch.cdist(y_feat, y_feat) ** 2
    P = torch_cond_gaussian(d, tgt)
    n_ch = y_feat.shape[1]
    cols = [P[:, c, cp] for c in range(n_ch) for cp in range(n_ch) if c != cp]
    return torch.stack(cols, dim=1)


class TorchPipeline:
    """Differentiable X -> fused surrogate that mirrors the real GraphAny compute."""

    def __init__(self, model, ds):
        self.m = model.model
        self.ds = ds
        g, label, feat, *_ , nc = ds.load_dataset(ds.data_init_args)
        n = g.num_nodes()
        src, dst = g.edges()
        src, dst = src.long(), dst.long()
        indeg = torch.zeros(n).index_add_(0, dst, torch.ones(len(dst)))
        vals = 1.0 / indeg[dst]
        self.A = torch.sparse_coo_tensor(torch.stack([dst, src]), vals, (n, n)).coalesce()
        self.X0 = feat.float()
        self.train_idx = ds.train_indices.long()
        self.Y = torch.nn.functional.one_hot(ds.label[self.train_idx], nc).float()
        self.nc = nc

    def propagate(self, X):
        A = self.A
        L1 = torch.sparse.mm(A, X)
        L2 = torch.sparse.mm(A, L1)
        H1 = X - torch.sparse.mm(A, X)
        H2 = H1 - torch.sparse.mm(A, H1)
        return {"X": X, "L1": L1, "L2": L2, "H1": H1, "H2": H2}

    def channel_logits(self, X):
        F = self.propagate(X)
        out = {}
        for c in ("X", "L1", "L2", "H1", "H2"):
            W = torch.linalg.pinv(F[c][self.train_idx]) @ self.Y
            out[c] = F[c] @ W
        return out

    def fused_on(self, X, nodes):
        logit = self.channel_logits(X)
        y_feat = torch.stack([logit[c][nodes] for c in self.m.feat_channels], dim=1)
        dist = torch_compute_dist(y_feat, self.m.entropy)
        att = torch.softmax(self.m.mlp(dist) / self.m.att_temperature, dim=-1)
        y_pred = torch.stack([logit[c][nodes] for c in self.m.pred_channels], dim=1)
        return (att.unsqueeze(-1) * y_pred).sum(1)


def pgd_feature_attack(pipe, test, y, eps, n_steps):
    """L-inf PGD on the test-node feature rows, maximizing test cross-entropy."""
    alpha = eps / 4.0
    delta = torch.zeros(len(test), pipe.X0.shape[1])
    for _ in range(n_steps):
        delta.requires_grad_(True)
        X = pipe.X0.clone()
        X[test] = X[test] + delta
        fused = pipe.fused_on(X, test)
        loss = torch.nn.functional.cross_entropy(fused, y)  # ascend
        (grad,) = torch.autograd.grad(loss, delta)
        with torch.no_grad():
            delta = (delta + alpha * grad.sign()).clamp_(-eps, eps)
    X = pipe.X0.clone()
    X[test] = X[test] + delta
    return X.detach(), delta.detach()


def real_eval(model, ds, pipe, X_adv, test):
    """Evaluate perturbed features through GraphAny's ACTUAL pipeline: my (validated)
    propagation -> upstream gelss channel solve -> upstream sklearn dist -> trained MLP."""
    feats = pipe.propagate(X_adv)
    feats = {c: v.detach() for c, v in feats.items()}
    logit = ds.compute_channel_logits(feats, ds.train_indices, sample=False,
                                      device=torch.device("cpu"))
    logit_test = {c: v[test] for c, v in logit.items()}
    with torch.no_grad():
        fused, _ = model.model(logit_test, dist=None)  # dist=None -> real sklearn dist
        y_feat = torch.stack([logit_test[c] for c in model.model.feat_channels], dim=1)
        dist_adv = model.model.compute_dist(y_feat)     # real sklearn phi under attack
    return fused, dist_adv


def main():
    torch.manual_seed(0)
    model = GraphAnyGFM(CKPT, dataset_lookup="CoraCiteInference")
    ds = model.load_dataset("Cora")
    pipe = TorchPipeline(model, ds)
    test = model.test_nodes(ds).long()
    y = ds.label[test]

    logit_dict_clean = {c: p[test] for c, p in ds.unmasked_pred.items()}
    dist_clean = ds.dist[test].clone()
    with torch.no_grad():
        fused_clean, _ = model.model(logit_dict_clean, dist=dist_clean)
        clean_acc = (fused_clean.argmax(-1) == y).float().mean().item()
        clean_pred = fused_clean.argmax(-1)

    fstd = pipe.X0.std().item()
    print(f"Cora clean test acc: {clean_acc:.4f}   feature std: {fstd:.4f}   "
          f"(sparse BoW, nonzero frac {(pipe.X0 != 0).float().mean():.4f})")
    print(f"Fusion-only floor (from notes): ASR up to 0.117 at eps=0.20\n")

    # decode used by align-then-ablate: fuse CLEAN pred channels with a given phi.
    # This isolates the share of the attack routed through the phi (dist) pathway.
    def decode(dist):
        fused, _ = model.model(logit_dict_clean, dist=dist)
        return fused

    rows, causal_rows = [], []
    for eps in EPS_LIST:
        X_adv, delta = pgd_feature_attack(pipe, test, y, eps, N_STEPS)
        fused_adv, dist_adv = real_eval(model, ds, pipe, X_adv, test)
        adv_acc = (fused_adv.argmax(-1) == y).float().mean().item()
        flip = (fused_adv.argmax(-1) != clean_pred).float().mean().item()
        asr = 1.0 - adv_acc / clean_acc
        l0 = (delta.abs() > 1e-6).float().mean().item()
        print(f"[feature attack] eps={eps:<5} clean {clean_acc:.3f} -> adv {adv_acc:.3f}"
              f"  (ASR {asr:.3f}, flip {flip:.3f}, delta L-inf {delta.abs().max():.3f},"
              f" frac-perturbed {l0:.2f})")
        rows.append((eps, adv_acc, asr, flip))

        P = model.alignment_subspace(ds, rank=RANK, nodes=test)
        tab = align_then_ablate(dist_clean, dist_adv.detach(), decode, y, P)
        print(f"   phi-pathway causal: effect full {tab.effect_full:.3f} | ablated "
              f"{tab.effect_ablated:.3f} | placebo {tab.effect_placebo:.3f}")
        print(f"   phi-pathway causal: mediated {tab.mediated_fraction:.3f} | placebo "
              f"{tab.placebo_mediated_fraction:.3f} | clean-abl acc "
              f"{tab.acc_clean_ablated:.3f}\n")
        causal_rows.append((eps, tab))

    append_notes(clean_acc, fstd, rows, causal_rows)


def append_notes(clean_acc, fstd, rows, causal_rows):
    lines = []
    lines.append("\n## Input-space FEATURE attack (white-box PGD) (2026-07-12)\n")
    lines.append(
        "Perturb NODE FEATURES X (L-inf, test-node rows), which changes the LinearGNN "
        "channel logits themselves via the closed-form solve -- not just the fusion "
        "weights. WHITE-BOX PGD: the dist step (sklearn `_binary_search_perplexity`, "
        "non-differentiable, used by BOTH data.py and model.compute_dist) is reimplemented "
        "in pure torch (validated: dist mean abs err ~1e-6 vs sklearn, clean acc 0.7940 "
        "reproduced). Gradients from the torch surrogate; every number below RE-EVALUATED "
        f"on GraphAny's real pipeline (gelss lstsq + sklearn dist + MLP). Cora, arxiv ckpt, "
        f"CPU. Clean acc {clean_acc:.3f}. Feature std {fstd:.4f} (sparse row-normalized BoW; "
        "eps is in raw feature units).\n")
    lines.append("\n| eps (L-inf on X) | adv acc | ASR   | flip  |")
    lines.append("\n|------------------|---------|-------|-------|")
    for eps, adv_acc, asr, flip in rows:
        lines.append(f"\n| {eps:<16} | {adv_acc:.3f}   | {asr:.3f} | {flip:.3f} |")
    lines.append("\n\nPhi-pathway align-then-ablate (rank 6, decode = fuse clean pred "
                 "channels with the given phi; isolates the share of the attack routed "
                 "through the dist/phi representation):\n")
    lines.append("\n| eps  | eff full | eff abl | eff placebo | mediated | placebo med | clean-abl acc |")
    lines.append("\n|------|----------|---------|-------------|----------|-------------|---------------|")
    for eps, t in causal_rows:
        lines.append(
            f"\n| {eps:<4} | {t.effect_full:.3f}    | {t.effect_ablated:.3f}   | "
            f"{t.effect_placebo:.3f}       | {t.mediated_fraction:.3f}    | "
            f"{t.placebo_mediated_fraction:.3f}       | {t.acc_clean_ablated:.3f}         |")
    lines.append("\n")
    with open(NOTES, "a") as f:
        f.write("".join(lines))
    print(f"Appended results to {NOTES}")


if __name__ == "__main__":
    main()
