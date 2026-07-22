"""R-GFT robust-codebook + certified-robustness analysis on exported GFT-Cora tensors.

Self-contained: needs only torch + scipy + numpy and the gfmattack package (no GFT repo,
no torch_geometric). Loads scratch_gft_cora.pt (exported by scripts/export_gft_cora.py),
reproduces GFT's predict from z, then runs:

  A) Codebook-flip attack (cosine 4-head) on vanilla vs C1-hardened embeddings, budgets {1,2,4}.
     Reports flip% and ASR, plus the empirical flip-budget (min L2 to flip any head).
  B) Certified robustness (C2, Cohen et al. randomized smoothing) on the readout over z,
     sigma in {0.1,0.25,0.5}, large n. Reports certified L2 radius + % certified + cert acc.
  C) Clean accuracy of vanilla vs hardened vs smoothed (utility cost).

Uses gfmattack.defenses.robust_codebook.robust_codebook_loss (C1) and
gfmattack.defenses.smoothing.certify (C2). Writes results JSON to --out.
"""
import argparse
import json
import os
import sys
import time

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gfmattack.defenses.robust_codebook import robust_codebook_loss, assignment_margin
from gfmattack.defenses.smoothing import certify, smoothed_predict, ABSTAIN


def l2n(x, dim=-1):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-12)


class GFTReadout:
    """Repo-free reimplementation of GFT predict from exported tensors (cosine 4-head)."""

    def __init__(self, b, device):
        self.dev = device
        self.pin_w = b["project_in_w"].to(device)
        self.pin_b = b["project_in_b"].to(device)
        self.embed = b["embed"].to(device)                 # [H,K,d]
        self.dec_w = b["decoder_w"].to(device)
        self.dec_b = b["decoder_b"].to(device)
        self.proto = b["proto_emb"].to(device)             # [C,H,d]
        self.t = b["trade_off"]
        self.H = b["num_heads"]
        self.C = b["num_classes"]
        self.proto_n = l2n(self.proto)                     # precompute

    def head_x(self, z):
        """Per-head l2-normed projected query: [H,N,d]."""
        x = torch.nn.functional.linear(z, self.pin_w, self.pin_b)   # [N,H*d]
        x = x.reshape(z.shape[0], self.H, -1).transpose(0, 1)        # [H,N,d]
        return l2n(x)

    def sims(self, z):
        """Per-head cosine sims to codebook: [H,N,K]."""
        return torch.einsum('h n d, h k d -> h n k', self.head_x(z), self.embed)

    def indices(self, z):
        with torch.no_grad():
            return self.sims(z).argmax(-1).transpose(0, 1)          # [N,H]

    def codes_from_idx(self, idx):
        # idx [N,H] -> gather embed[h, idx[:,h]] -> [N, H*d]
        parts = [self.embed[h][idx[:, h]] for h in range(self.H)]
        return torch.cat(parts, dim=-1)                             # [N,H*d]

    def lin_head(self, z):
        codes = self.codes_from_idx(self.indices(z))
        lin = torch.nn.functional.linear(codes, self.dec_w, self.dec_b)
        return lin.reshape(-1, self.H, self.C).mean(1).softmax(-1)

    def proto_head(self, z):
        zq = l2n(z)
        logit = 0
        for h in range(self.H):
            logit = logit + (2 * (zq @ self.proto_n[:, h, :].t()) - 2)
        return (logit / self.H).softmax(-1)

    def predict(self, z):
        return (1 - self.t) * self.proto_head(z) + self.t * self.lin_head(z)


def acc(logits, y, mask=None):
    p = logits.argmax(-1)
    if mask is not None:
        return (p[mask] == y[mask]).float().mean().item()
    return (p == y).float().mean().item()


# ---------------------------------------------------------------- attack
def codebook_flip_attack(ro, z, budget, steps=300, lr=0.05, margin=0.05):
    """Cosine 4-head token-flip: push z off the Voronoi boundary toward 2nd-nearest code."""
    z = z.detach()
    with torch.no_grad():
        s0 = ro.sims(z)                                    # [H,N,K]
        j_clean = s0.argmax(-1).transpose(0, 1)            # [N,H]
        tgt = s0.topk(2, dim=-1).indices[..., 1].transpose(0, 1)   # 2nd-nearest [N,H]
    delta = torch.zeros_like(z, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        s = ro.sims(z + delta).permute(1, 0, 2)            # [N,H,K]
        cur = s.gather(2, j_clean.unsqueeze(-1)).squeeze(-1)
        tg = s.gather(2, tgt.unsqueeze(-1)).squeeze(-1)
        ((cur - tg + margin).clamp(min=0).mean()).backward()
        opt.step()
        with torch.no_grad():
            nrm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            over = (nrm > budget).float()
            delta.mul_(1 - over + over * budget / nrm)
    with torch.no_grad():
        z_adv = z + delta
        j_adv = ro.indices(z_adv)
        flip = (j_adv != j_clean).float().mean().item()
    return z_adv.detach(), flip


def empirical_flip_budget(ro, z, steps=300, lr=0.05, max_budget=8.0):
    """Min L2 perturbation to flip ANY head's token (per node). Larger = more robust."""
    z = z.detach()
    with torch.no_grad():
        s0 = ro.sims(z)
        j_clean = s0.argmax(-1).transpose(0, 1)
        tgt = s0.topk(2, dim=-1).indices[..., 1].transpose(0, 1)
    out = torch.full((z.shape[0],), max_budget, device=z.device)
    delta = torch.zeros_like(z, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        s = ro.sims(z + delta).permute(1, 0, 2)
        cur = s.gather(2, j_clean.unsqueeze(-1)).squeeze(-1)
        tg = s.gather(2, tgt.unsqueeze(-1)).squeeze(-1)
        ((cur - tg + 0.1).clamp(min=0).mean()).backward()
        opt.step()
        with torch.no_grad():
            jp = ro.indices(z + delta)
            nb = delta.norm(dim=-1)
            newly = (jp != j_clean).any(-1) & (nb < out)
            out[newly] = nb[newly]
    return out


# ---------------------------------------------------------------- C1 harden
def harden_embeddings(ro, z, y, train_mask, steps=400, lr=0.03,
                      target=1.0, gamma=1.5, w_sep=0.1, w_anchor=1.0, w_task=1.0):
    """C1: finetune the carrier z to enlarge per-head assignment margins (robust_codebook_loss)
    while anchoring to the clean carrier and preserving the train-set prediction (utility)."""
    z0 = z.detach().clone()
    zp = z.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([zp], lr=lr)
    ce = torch.nn.CrossEntropyLoss()
    for _ in range(steps):
        opt.zero_grad()
        xh = ro.head_x(zp)                                 # [H,N,d] l2-normed queries
        # per-head robust_codebook_loss in the projected cosine space
        rloss = 0
        for h in range(ro.H):
            rloss = rloss + robust_codebook_loss(
                xh[h], ro.embed[h], cosine=True, target=target, gamma=gamma, w_sep=w_sep)
        rloss = rloss / ro.H
        anchor = (zp - z0).pow(2).sum(-1).mean()
        task = ce(ro.predict(zp)[train_mask].clamp_min(1e-9).log(), y[train_mask])
        (rloss + w_anchor * anchor + w_task * task).backward()
        opt.step()
    return zp.detach()


def mean_margin(ro, z):
    xh = ro.head_x(z)
    return torch.stack([assignment_margin(xh[h], ro.embed[h], cosine=True)
                        for h in range(ro.H)], 0).mean().item()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=os.path.join(REPO, "scratch_gft_cora.pt"))
    ap.add_argument("--out", default=os.path.join(REPO, "rgfm_results.json"))
    ap.add_argument("--budgets", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.1, 0.25, 0.5])
    ap.add_argument("--n_cert", type=int, default=2000)
    ap.add_argument("--n0_cert", type=int, default=200)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--harden_steps", type=int, default=400)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[env] device={dev} torch={torch.__version__} "
          f"gpu={torch.cuda.get_device_name(0) if dev=='cuda' else 'cpu'}")
    b = torch.load(args.bundle, map_location="cpu")
    ro = GFTReadout(b, dev)
    z = b["z"].to(dev)
    y = b["y"].to(dev)
    test_mask = b["test_mask"].to(dev)
    train_mask = b["train_mask"].to(dev)
    N, d = z.shape
    print(f"[data] {b['model']}/{b['dataset']} N={N} d={d} C={ro.C} heads={ro.H} "
          f"test={int(test_mask.sum())} train={int(train_mask.sum())}")

    z_test = z[test_mask]
    y_test = y[test_mask]
    res = dict(meta=dict(model=b["model"], dataset=b["dataset"], N=N, d=d,
                         num_classes=ro.C, num_heads=ro.H,
                         n_test=int(test_mask.sum()), device=dev,
                         gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"),
                         budgets=args.budgets, sigmas=args.sigmas,
                         n_cert=args.n_cert))

    # ---- clean acc + verify predict path ----
    acc_clean = acc(ro.predict(z), y, test_mask)
    print(f"[clean] vanilla test acc = {acc_clean:.4f}  (export recorded {b['acc_clean_predict']:.4f})")

    # ---- C1 harden ----
    t0 = time.time()
    z_hard = harden_embeddings(ro, z, y, train_mask, steps=args.harden_steps)
    acc_hard = acc(ro.predict(z_hard), y, test_mask)
    m_van = mean_margin(ro, z)
    m_hard = mean_margin(ro, z_hard)
    print(f"[C1] hardened test acc = {acc_hard:.4f}  | mean per-head margin "
          f"{m_van:.4f} -> {m_hard:.4f}  ({time.time()-t0:.1f}s)")

    # ---- empirical flip budgets ----
    fb_van = empirical_flip_budget(ro, z_test, steps=args.steps)
    fb_hard = empirical_flip_budget(ro, z_hard[test_mask], steps=args.steps)
    print(f"[flip-budget] median min-L2 to flip: vanilla={fb_van.median():.3f} "
          f"hardened={fb_hard.median():.3f}")

    # ---- attack sweep vanilla vs hardened ----
    res["attack"] = []
    print(f"\n{'variant':<9}{'budget':>7}{'flip%':>8}{'cleanA':>8}{'atkA':>8}{'ASR':>8}")
    for variant, zv in [("vanilla", z_test), ("hardened", z_hard[test_mask])]:
        clean_v = acc(ro.predict(zv), y, mask=None) if False else None
        clean_v = (ro.predict(zv).argmax(-1) == y_test).float().mean().item()
        for B in args.budgets:
            z_adv, flip = codebook_flip_attack(ro, zv, B, steps=args.steps)
            atk = (ro.predict(z_adv).argmax(-1) == y_test).float().mean().item()
            asr = (clean_v - atk) / clean_v if clean_v > 0 else 0.0
            print(f"{variant:<9}{B:>7.1f}{100*flip:>8.1f}{clean_v:>8.4f}{atk:>8.4f}{asr:>8.4f}")
            res["attack"].append(dict(variant=variant, budget=B, flip_rate=round(flip, 4),
                                      acc_clean=round(clean_v, 4), acc_attacked=round(atk, 4),
                                      asr=round(asr, 4)))

    # ---- C2 certified robustness ----
    res["certify"] = []
    print(f"\n[C2] certified robustness (Cohen et al.), n={args.n_cert}, "
          f"readout over z, {int(test_mask.sum())} test nodes")
    print(f"{'sigma':>6}{'%cert':>8}{'certAcc':>9}{'meanR':>8}{'medR':>8}{'p50cor':>8}")
    for sigma in args.sigmas:
        t0 = time.time()
        cert = certify(ro.predict, z_test, sigma=sigma, num_classes=ro.C,
                       n0=args.n0_cert, n=args.n_cert, alpha=0.001, batch=64)
        pred = cert.prediction.to(dev)
        rad = cert.radius.to(dev)
        certified = pred != ABSTAIN
        correct = certified & (pred == y_test)
        pct_cert = certified.float().mean().item()
        cert_acc = correct.float().mean().item()
        mean_r = rad[certified].mean().item() if certified.any() else 0.0
        med_r = rad[certified].median().item() if certified.any() else 0.0
        med_r_cor = rad[correct].median().item() if correct.any() else 0.0
        dt = time.time() - t0
        print(f"{sigma:>6.2f}{100*pct_cert:>8.1f}{cert_acc:>9.4f}{mean_r:>8.4f}"
              f"{med_r:>8.4f}{med_r_cor:>8.4f}  ({dt:.0f}s)")
        res["certify"].append(dict(sigma=sigma, pct_certified=round(pct_cert, 4),
                                   cert_acc=round(cert_acc, 4), mean_radius=round(mean_r, 4),
                                   median_radius=round(med_r, 4),
                                   median_radius_correct=round(med_r_cor, 4),
                                   n=args.n_cert, seconds=round(dt, 1)))

    # ---- smoothed clean acc (utility of smoothing) ----
    res["clean_acc"] = dict(vanilla=round(acc_clean, 4), hardened=round(acc_hard, 4),
                            mean_margin_vanilla=round(m_van, 4),
                            mean_margin_hardened=round(m_hard, 4),
                            flip_budget_median_vanilla=round(fb_van.median().item(), 4),
                            flip_budget_median_hardened=round(fb_hard.median().item(), 4))
    res["smoothed_clean_acc"] = []
    print(f"\n[C3] smoothed clean acc (utility cost of smoothing)")
    for sigma in args.sigmas:
        sp = smoothed_predict(ro.predict, z_test, sigma=sigma, num_classes=ro.C, n=200)
        sa = (sp.to(dev) == y_test).float().mean().item()
        print(f"  sigma={sigma:.2f}: smoothed clean acc = {sa:.4f} "
              f"(cost {acc_clean - sa:+.4f})")
        res["smoothed_clean_acc"].append(dict(sigma=sigma, acc=round(sa, 4),
                                              cost=round(acc_clean - sa, 4)))

    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n[done] wrote {args.out}")


if __name__ == "__main__":
    main()
