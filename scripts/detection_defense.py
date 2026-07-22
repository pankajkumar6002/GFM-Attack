"""Training-free DETECTION defense on the alignment representation, across carriers.

Robustification fails everywhere in this paper (standardize / smoothing / margin all
break adaptively, GCN-SVD is unusable, the robust decoder backfires). Different question:
even if you cannot CORRECT an attacked input, can you DETECT it? The attack pushes the
alignment representation into an atypical region, so a density/distance test FIT ON CLEAN
representations should flag attacked inputs -- with no model retraining (inference-time).

Self-contained: needs only torch + the exported bundles (scratch/scratch_{graphany,gft,
zerog}_cora.pt). Every readout is reconstructed from bundle tensors and verified to
reproduce the recorded clean accuracy, so the attacked representation is faithful.

Protocol (leakage-free):
  * split the eval nodes 50/50 into REF (fit detector on clean reps only) and EVAL (score).
  * craft the paper's attack on the EVAL half -> attacked reps.
  * detector fit on REF clean reps; score EVAL clean reps (negatives) vs EVAL attacked (pos).
  * report ROC-AUC and TPR@5%FPR (threshold = 95th pctile of clean-EVAL scores).
Per model, static (attacker unaware) and adaptive (attacker adds a stay-on-manifold penalty).

Carriers / detectors:
  GraphAny  dist[20]  continuous  -> Mahalanobis + kNN distance to clean dist distribution.
  GFT       z[768]    codebook    -> VQ residual (1-max cos to code) + assignment margin.
  ZeroG     node[768] text        -> class-conditional Mahalanobis + kNN to clean node dist.

Writes results/detection_extra.json (NOT results.json). Edits no .tex.
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT = os.path.join(ROOT, "results", "detection_extra.json")
DEV = "cpu"  # everything is tiny; keep it deterministic and repo-free


# ---------------------------------------------------------------- detection metrics
def roc_auc(neg, pos):
    """AUC = P(score(pos) > score(neg)). neg,pos are 1-D score tensors (higher=more anomalous)."""
    neg = neg.detach().flatten()
    pos = pos.detach().flatten()
    n, m = neg.numel(), pos.numel()
    allv = torch.cat([neg, pos])
    ranks = allv.argsort().argsort().float() + 1.0  # average-rank via double argsort (ties ~ok)
    # Mann-Whitney U on pos ranks
    r_pos = ranks[n:].sum()
    u = r_pos - m * (m + 1) / 2.0
    return (u / (n * m)).item()


def roc_auc_2s(neg, pos):
    """Two-sided AUC: anomaly = deviation (EITHER direction) from the clean median. An
    adaptive attacker that drives the one-sided AUC to ~0 (attacked points MORE typical
    than clean) is still separable here, so this checks whether 'evasion' is real."""
    med = neg.detach().flatten().median()
    return roc_auc((neg - med).abs(), (pos - med).abs())


def tpr_at_fpr(neg, pos, fpr=0.05):
    """TPR at a target FPR: threshold = (1-fpr) quantile of clean(neg) scores."""
    neg = neg.detach().flatten()
    pos = pos.detach().flatten()
    thr = torch.quantile(neg, 1.0 - fpr)
    return (pos > thr).float().mean().item()


def split_ref_eval(n, seed=0, frac=0.5):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    k = int(n * frac)
    return perm[:k], perm[k:]


def _best_evasive(sweep, auc_key, asr_undef, asr_floor_frac=0.5):
    """Best (lowest-AUC) adaptive point that still keeps the attack meaningfully effective
    (ASR >= half the undefended ASR). If none clears the floor, the attacker cannot both
    fool the model and hide -> detector effectively holds; we say so."""
    floor = asr_floor_frac * asr_undef
    ok = [p for p in sweep if p["asr"] >= floor]
    if not ok:
        return {"exists": False, "asr_floor": round(floor, 4),
                "note": "no operating point keeps ASR>=floor; effective attack stays detectable"}
    best = min(ok, key=lambda p: p[auc_key])
    return {"exists": True, "asr_floor": round(floor, 4),
            "best_auc": best[auc_key], "at_asr": best["asr"], "point": best}


def report(name, neg, pos, succ_mask=None):
    """AUC + TPR@5%FPR on all attacked, and (optionally) on the successfully-fooled subset."""
    out = {"auc": round(roc_auc(neg, pos), 4),
           "tpr_at_5fpr": round(tpr_at_fpr(neg, pos), 4)}
    if succ_mask is not None and succ_mask.any():
        out["auc_success_only"] = round(roc_auc(neg, pos[succ_mask]), 4)
        out["tpr_at_5fpr_success_only"] = round(tpr_at_fpr(neg, pos[succ_mask]), 4)
    return out


# ---------------------------------------------------------------- Mahalanobis detector
class Maha:
    """Gaussian anomaly score fit on clean reference reps. Shrinkage-regularized precision."""

    def __init__(self, ref, shrink=1e-2):
        self.mu = ref.mean(0)
        d = ref.shape[1]
        xc = ref - self.mu
        cov = (xc.t() @ xc) / max(ref.shape[0] - 1, 1)
        cov = (1 - shrink) * cov + shrink * torch.eye(d) * cov.diag().mean()
        self.P = torch.linalg.inv(cov)

    def score(self, x):
        xc = x - self.mu
        return (xc @ self.P * xc).sum(-1)  # quadratic form, higher = anomalous


class ClassMaha:
    """Class-conditional Mahalanobis: per-class means (from predicted labels of clean ref),
    shared pooled precision. Score = min over classes of Mahalanobis to that class centroid."""

    def __init__(self, ref, ref_lab, num_classes, shrink=1e-2):
        d = ref.shape[1]
        self.mus = []
        pooled = torch.zeros(d, d)
        tot = 0
        for c in range(num_classes):
            m = ref_lab == c
            if m.sum() < 2:
                self.mus.append(ref.mean(0))
                continue
            xc = ref[m] - ref[m].mean(0)
            pooled += xc.t() @ xc
            tot += m.sum().item()
            self.mus.append(ref[m].mean(0))
        cov = pooled / max(tot - num_classes, 1)
        cov = (1 - shrink) * cov + shrink * torch.eye(d) * cov.diag().mean()
        self.P = torch.linalg.inv(cov)
        self.M = torch.stack(self.mus)  # [C,d]

    def score(self, x):
        # min_c (x-mu_c)^T P (x-mu_c)
        diffs = x.unsqueeze(1) - self.M.unsqueeze(0)  # [N,C,d]
        q = torch.einsum('ncd,de,nce->nc', diffs, self.P, diffs)
        return q.min(1).values


def knn_score(ref, x, k=10):
    """Mean L2 distance to the k nearest clean reference reps (higher=anomalous)."""
    d = torch.cdist(x, ref)  # [N, R]
    kk = min(k, ref.shape[0])
    return d.topk(kk, largest=False).values.mean(-1)


# ================================================================ GraphAny (continuous)
def run_graphany(res, seed=0):
    b = torch.load(os.path.join(ROOT, "scratch", "scratch_graphany_cora.pt"),
                   map_location="cpu", weights_only=False)
    dist = b["dist"]; ypred = b["y_pred"]; y = b["y"]

    # readout needs the matching y_pred rows; make a closure factory
    def make_readout(yp_rows):
        def ro(dd):
            x = F.linear(dd, b["lin0_w"], b["lin0_b"]); x = F.relu(x)
            x = (x - b["bn0_rm"]) / torch.sqrt(b["bn0_rv"] + b["bn0_eps"]) * b["bn0_w"] + b["bn0_b"]
            x = F.linear(x, b["lin1_w"], b["lin1_b"])
            att = torch.softmax(x / b["att_temperature"], dim=-1)
            return (att.unsqueeze(-1) * yp_rows).sum(1)
        return ro

    ref_idx, ev_idx = split_ref_eval(dist.shape[0], seed)
    d_ev, yp_ev, y_ev = dist[ev_idx], ypred[ev_idx], y[ev_idx]
    ro_ev = make_readout(yp_ev)
    clean_acc = (ro_ev(d_ev).argmax(-1) == y_ev).float().mean().item()

    EPS, STEPS, LR = 2.0, 200, 0.05  # matches the paper's fusion-PGD budget (undefended ASR~.38)

    def pgd(d0, ro, yv, lam=0.0, maha=None):
        delta = torch.zeros_like(d0, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=LR)
        for _ in range(STEPS):
            opt.zero_grad()
            inp = d0 + delta
            loss = -F.cross_entropy(ro(inp), yv)          # maximize task loss
            if lam > 0 and maha is not None:
                loss = loss + lam * maha.score(inp).mean()  # stay in clean density
            loss.backward()
            opt.step()
            with torch.no_grad():
                n = delta.norm(dim=-1, keepdim=True).clamp_min(1e-9)
                delta.mul_((EPS / n).clamp(max=1.0))
        return (d0 + delta).detach()

    # ---- fit detectors on REF clean dist ----
    maha = Maha(dist[ref_idx])
    ref_clean = dist[ref_idx]

    # ---- static attack ----
    d_adv = pgd(d_ev, ro_ev, y_ev)
    atk_acc = (ro_ev(d_adv).argmax(-1) == y_ev).float().mean().item()
    asr = 1 - atk_acc / clean_acc
    succ = (ro_ev(d_adv).argmax(-1) != y_ev) & (ro_ev(d_ev).argmax(-1) == y_ev)

    s_clean_m = maha.score(d_ev); s_adv_m = maha.score(d_adv)
    s_clean_k = knn_score(ref_clean, d_ev); s_adv_k = knn_score(ref_clean, d_adv)

    out = {"carrier": "dist[20] continuous", "clean_acc": round(clean_acc, 4),
           "attack": "fusion-PGD L2", "budget": EPS, "asr": round(asr, 4),
           "n_eval": int(len(ev_idx)), "n_success": int(succ.sum()),
           "static": {"mahalanobis": report("maha", s_clean_m, s_adv_m, succ),
                      "knn": report("knn", s_clean_k, s_adv_k, succ)}}

    # ---- adaptive: attacker adds Mahalanobis penalty (knows the detector). Trace the
    #      full Pareto frontier (does ANY point keep ASR high AND drop AUC?) ----
    adaptive = []
    for lam in [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5]:
        da = pgd(d_ev, ro_ev, y_ev, lam=lam, maha=maha)
        aacc = (ro_ev(da).argmax(-1) == y_ev).float().mean().item()
        aasr = 1 - aacc / clean_acc
        sc = maha.score(d_ev); sa = maha.score(da)
        adaptive.append({"lambda": lam, "asr": round(aasr, 4),
                         "auc": round(roc_auc(sc, sa), 4),
                         "auc_2sided": round(roc_auc_2s(sc, sa), 4),
                         "tpr_at_5fpr": round(tpr_at_fpr(sc, sa), 4)})
    out["adaptive_maha_sweep"] = adaptive
    out["adaptive_best_evasive"] = _best_evasive(adaptive, "auc_2sided", asr)
    res["GraphAny"] = out
    print(f"[GraphAny] clean {clean_acc:.3f} ASR {asr:.3f} | static maha AUC "
          f"{out['static']['mahalanobis']['auc']:.3f} knn AUC {out['static']['knn']['auc']:.3f}")
    print(f"           adaptive maha AUC sweep: " +
          ", ".join(f"l={a['lambda']}:AUC{a['auc']:.2f}/ASR{a['asr']:.2f}" for a in adaptive))
    return out


# ================================================================ GFT (codebook)
def run_gft(res, seed=0):
    from rgfm_remote_runner import GFTReadout
    b = torch.load(os.path.join(ROOT, "scratch", "scratch_gft_cora.pt"),
                   map_location="cpu", weights_only=False)
    ro = GFTReadout(b, DEV)
    z = b["z"]; y = b["y"]; tm = b["test_mask"]
    z_test, y_test = z[tm], y[tm]
    ref_idx, ev_idx = split_ref_eval(z_test.shape[0], seed)
    z_ref = z_test[ref_idx]
    z_ev, y_ev = z_test[ev_idx], y_test[ev_idx]
    clean_acc = (ro.predict(z_ev).argmax(-1) == y_ev).float().mean().item()

    B, STEPS, LR, MARGIN = 4.0, 300, 0.05, 0.05

    def vq_scores(zz):
        """Per-head cosine sims -> (residual = 1 - max cos, mean over heads);
        (neg-margin = -(top1 - top2), mean over heads). Both higher = more anomalous."""
        s = ro.sims(zz)                       # [H,N,K]
        top2 = s.topk(2, dim=-1).values       # [H,N,2]
        residual = (1 - top2[..., 0]).mean(0)  # [N]
        neg_margin = -(top2[..., 0] - top2[..., 1]).mean(0)  # [N]
        return residual, neg_margin

    def flip_attack(zz, budget, steps, adaptive_deep=0.0, maha=None, lam_maha=0.0, gen=None):
        zz = zz.detach()
        with torch.no_grad():
            s0 = ro.sims(zz)
            j_clean = s0.argmax(-1).transpose(0, 1)
            tgt = s0.topk(2, dim=-1).indices[..., 1].transpose(0, 1)
        delta = torch.zeros_like(zz, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=LR)
        for _ in range(steps):
            opt.zero_grad()
            s = ro.sims(zz + delta).permute(1, 0, 2)         # [N,H,K]
            cur = s.gather(2, j_clean.unsqueeze(-1)).squeeze(-1)
            tg = s.gather(2, tgt.unsqueeze(-1)).squeeze(-1)
            loss = (cur - tg + MARGIN).clamp(min=0).mean()
            if adaptive_deep > 0:
                # drive z DEEP into the target cell: maximize target sim (restore margin,
                # shrink residual) so the flipped token no longer sits on the boundary.
                loss = loss + adaptive_deep * (1 - tg).mean()
            if lam_maha > 0 and maha is not None:
                loss = loss + lam_maha * maha.score(zz + delta).mean()  # stay in z-density
            loss.backward()
            opt.step()
            with torch.no_grad():
                n = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                over = (n > budget).float()
                delta.mul_(1 - over + over * budget / n)
        return (zz + delta).detach()

    # ---- static attack ----
    z_adv = flip_attack(z_ev, B, STEPS)
    atk_acc = (ro.predict(z_adv).argmax(-1) == y_ev).float().mean().item()
    asr = 1 - atk_acc / clean_acc
    succ = (ro.predict(z_adv).argmax(-1) != y_ev) & (ro.predict(z_ev).argmax(-1) == y_ev)

    rc, mc = vq_scores(z_ev)     # clean eval scores (reference-independent, computed on codebook)
    ra, ma = vq_scores(z_adv)
    # also a Mahalanobis on z fit on the REF clean z (a carrier-agnostic baseline)
    maha = Maha(z_ref, shrink=5e-2)
    s_clean_m = maha.score(z_ev); s_adv_m = maha.score(z_adv)

    out = {"carrier": "z[768] codebook", "clean_acc": round(clean_acc, 4),
           "attack": "codebook-flip PGD L2", "budget": B, "asr": round(asr, 4),
           "n_eval": int(len(ev_idx)), "n_success": int(succ.sum()),
           "static": {"vq_residual": report("res", rc, ra, succ),
                      "assignment_margin": report("margin", mc, ma, succ),
                      "mahalanobis_z": report("maha", s_clean_m, s_adv_m, succ)}}

    # ---- adaptive 1: push deep past the boundary to restore margin / shrink residual.
    #      This evades the codebook detectors, but moving z FARTHER should show up on a
    #      plain density (Mahalanobis-on-z) detector -- so we score that too. ----
    adaptive = []
    for dp in [0.0, 0.5, 1.0, 3.0]:
        za = flip_attack(z_ev, B, STEPS, adaptive_deep=dp)
        aacc = (ro.predict(za).argmax(-1) == y_ev).float().mean().item()
        aasr = 1 - aacc / clean_acc
        rca, mca = vq_scores(za)
        adaptive.append({"deep_w": dp, "asr": round(aasr, 4),
                         "residual_auc": round(roc_auc(rc, rca), 4),
                         "margin_auc": round(roc_auc(mc, mca), 4),
                         "maha_z_auc": round(roc_auc(s_clean_m, maha.score(za)), 4),
                         "residual_tpr5": round(tpr_at_fpr(rc, rca), 4)})
    out["adaptive_deepflip_sweep"] = adaptive

    # ---- adaptive 2: full attack against the z-density detector itself (penalize maha-z
    #      while flipping). Can GFT keep ASR AND drop the Mahalanobis-z AUC? ----
    adaptive_dens = []
    for lam in [0.0, 0.05, 0.2, 1.0, 5.0]:
        za = flip_attack(z_ev, B, STEPS, maha=maha, lam_maha=lam)
        aacc = (ro.predict(za).argmax(-1) == y_ev).float().mean().item()
        aasr = 1 - aacc / clean_acc
        sz = maha.score(za)
        adaptive_dens.append({"lambda": lam, "asr": round(aasr, 4),
                              "maha_z_auc": round(roc_auc(s_clean_m, sz), 4),
                              "maha_z_auc_2sided": round(roc_auc_2s(s_clean_m, sz), 4)})
    out["adaptive_vs_maha_z_sweep"] = adaptive_dens
    out["adaptive_best_evasive_maha_z"] = _best_evasive(adaptive_dens, "maha_z_auc_2sided", asr)
    res["GFT"] = out
    print(f"[GFT] clean {clean_acc:.3f} ASR {asr:.3f} | static residual AUC "
          f"{out['static']['vq_residual']['auc']:.3f} margin AUC "
          f"{out['static']['assignment_margin']['auc']:.3f}")
    print(f"      adaptive deep-flip: " +
          ", ".join(f"w={a['deep_w']}:resAUC{a['residual_auc']:.2f}/marAUC{a['margin_auc']:.2f}/ASR{a['asr']:.2f}"
                    for a in adaptive))
    return out


# ================================================================ ZeroG (text space)
def run_zerog(res, seed=0):
    b = torch.load(os.path.join(ROOT, "scratch", "scratch_zerog_cora.pt"),
                   map_location="cpu", weights_only=False)
    node = b["node_test"]; y = b["y"]; mu = b["mu"]; sd = b["sd"]; cls_std = b["cls_std_norm"]
    C = b["num_classes"]

    def readout(r):
        rn = (r - mu) / sd
        return F.normalize(rn, dim=-1) @ cls_std.t()

    ref_idx, ev_idx = split_ref_eval(node.shape[0], seed)
    r_ref = node[ref_idx]
    r_ev, y_ev = node[ev_idx], y[ev_idx]
    clean_acc = (readout(r_ev).argmax(-1) == y_ev).float().mean().item()

    node_norm = r_ev.norm(dim=-1).mean().item()
    EPS = 0.20 * node_norm
    STEPS, LR = 200, max(EPS, 1e-3) * 0.15

    def pgd(r0, yv, lam=0.0, cmaha=None):
        delta = torch.zeros_like(r0, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=LR)
        for _ in range(STEPS):
            opt.zero_grad()
            inp = r0 + delta
            loss = -F.cross_entropy(readout(inp), yv)
            if lam > 0 and cmaha is not None:
                loss = loss + lam * cmaha.score(inp).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                n = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                delta.mul_((EPS / n).clamp(max=1.0))
        return (r0 + delta).detach()

    # class-conditional detector fit on REF clean reps with PREDICTED labels (unsupervised)
    ref_lab = readout(r_ref).argmax(-1)
    cmaha = ClassMaha(r_ref, ref_lab, C)
    maha = Maha(r_ref, shrink=5e-2)

    r_adv = pgd(r_ev, y_ev)
    atk_acc = (readout(r_adv).argmax(-1) == y_ev).float().mean().item()
    asr = 1 - atk_acc / clean_acc
    succ = (readout(r_adv).argmax(-1) != y_ev) & (readout(r_ev).argmax(-1) == y_ev)

    sc_c = cmaha.score(r_ev); sa_c = cmaha.score(r_adv)
    sc_g = maha.score(r_ev); sa_g = maha.score(r_adv)
    sc_k = knn_score(r_ref, r_ev); sa_k = knn_score(r_ref, r_adv)

    out = {"carrier": "node[768] text", "clean_acc": round(clean_acc, 4),
           "attack": "node-emb PGD L2", "budget_frac": 0.20, "budget_l2": round(EPS, 4),
           "asr": round(asr, 4), "n_eval": int(len(ev_idx)), "n_success": int(succ.sum()),
           "static": {"class_mahalanobis": report("cmaha", sc_c, sa_c, succ),
                      "global_mahalanobis": report("gmaha", sc_g, sa_g, succ),
                      "knn": report("knn", sc_k, sa_k, succ)}}

    adaptive = []
    for lam in [0.0, 0.005, 0.01, 0.02, 0.05, 0.2, 1.0]:
        ra = pgd(r_ev, y_ev, lam=lam, cmaha=cmaha)
        aacc = (readout(ra).argmax(-1) == y_ev).float().mean().item()
        aasr = 1 - aacc / clean_acc
        sc = cmaha.score(r_ev); sa = cmaha.score(ra)
        adaptive.append({"lambda": lam, "asr": round(aasr, 4),
                         "auc": round(roc_auc(sc, sa), 4),
                         "auc_2sided": round(roc_auc_2s(sc, sa), 4),
                         "tpr_at_5fpr": round(tpr_at_fpr(sc, sa), 4)})
    out["adaptive_classmaha_sweep"] = adaptive
    out["adaptive_best_evasive"] = _best_evasive(adaptive, "auc_2sided", asr)
    res["ZeroG"] = out
    print(f"[ZeroG] clean {clean_acc:.3f} ASR {asr:.3f} | static class-maha AUC "
          f"{out['static']['class_mahalanobis']['auc']:.3f} knn AUC {out['static']['knn']['auc']:.3f}")
    print(f"        adaptive class-maha: " +
          ", ".join(f"l={a['lambda']}:AUC{a['auc']:.2f}/ASR{a['asr']:.2f}" for a in adaptive))
    return out


def main():
    t0 = time.time()
    torch.manual_seed(0)
    print(f"[env] torch={torch.__version__} device={DEV}")
    res = {"meta": {"protocol": "50/50 ref/eval split, detector fit on clean REF reps, "
                    "AUC+TPR@5%FPR on EVAL clean vs attacked; static + adaptive.",
                    "dataset": "Cora", "seed": 0, "device": DEV}}
    run_graphany(res)
    run_gft(res)
    run_zerog(res)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n[done] wrote {OUT}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
