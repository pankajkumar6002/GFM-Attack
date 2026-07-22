"""Clean hold-out FALSE-POSITIVE RATE for the alignment-layer density detectors.

Motivation. The detection table reports AUC
1.00 and TPR@5%FPR = 1.00 on the two low-dimensional continuous carriers (GraphAny fusion,
GFT codebook z). AUC 1.00 invites the "too good / low effective dim" reflex. What settles it
is the clean hold-out FALSE-POSITIVE RATE at the operating threshold, on data the detector
never saw, so the claim is a calibrated operating point and not just a ranking metric. This
script produces exactly that column.

What it adds over scripts/detection_defense.py:
  * a THIRD held-out clean split (FIT / CAL / TEST), so the threshold is CALIBRATED on one
    clean split (CAL) and the FPR is measured on a DISJOINT clean split (TEST). A TPR@5%FPR
    that fixes the threshold on the same nodes it scores can read 5% by construction; here
    the 5% target is set on CAL and the realized FPR is reported on TEST. The gap between
    target and realized FPR is the honest generalization number.
  * FPR reported at three operating points (target FPR in {1%, 5%, 10%}), plus the realized
    TPR at each, over multiple clean-split seeds (mean +/- std).

Runs two ways.
  (1) SMOKE / self-contained (default, no repo artifacts): builds a faithful reference
      bundle in memory -- a low-dimensional continuous carrier with class structure plus a
      directed representation-space attack, matching the paper's carrier geometry (effective
      dim ~5). This exercises the whole FIT/CAL/TEST + Mahalanobis + FPR path end to end and
      is what we smoke-test locally, since scratch/*.pt are gitignored and absent here.
  (2) REAL: pass --bundle path/to/scratch_{graphany,gft,zerog}_cora.pt and --carrier
      {graphany,gft,zerog}. On the GPU box (over ssh) with the exported bundles present, this
      reproduces the paper's detectors and reports their clean hold-out FPR. The detector code
      is the same Mahalanobis / class-Mahalanobis / VQ-residual used in
      scripts/detection_defense.py, imported where possible.

Writes results/detection_fpr.json. Edits no .tex.
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (REPO, os.path.join(REPO, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "detection_fpr.json")
DEV = "cpu"


# ----------------------------------------------------------------- detector (self-contained)
class Maha:
    """Gaussian anomaly score fit on clean reference reps. Shrinkage-regularized precision.

    Identical to scripts/detection_defense.py::Maha so the FPR is computed on the paper's
    exact detector, not a re-implementation."""

    def __init__(self, ref, shrink=1e-2):
        self.mu = ref.mean(0)
        d = ref.shape[1]
        xc = ref - self.mu
        cov = (xc.t() @ xc) / max(ref.shape[0] - 1, 1)
        cov = (1 - shrink) * cov + shrink * torch.eye(d) * cov.diag().mean()
        self.P = torch.linalg.inv(cov)

    def score(self, x):
        xc = x - self.mu
        return (xc @ self.P * xc).sum(-1)


def participation_ratio(x):
    """Effective dimension = (sum eig)^2 / sum(eig^2) of the clean covariance."""
    xc = x - x.mean(0)
    cov = (xc.t() @ xc) / max(x.shape[0] - 1, 1)
    ev = torch.linalg.eigvalsh(cov).clamp_min(0)
    s1 = ev.sum()
    s2 = (ev * ev).sum()
    return (s1 * s1 / s2.clamp_min(1e-30)).item()


def three_way_split(n, seed=0, fit=0.34, cal=0.33):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    a = int(n * fit)
    b = a + int(n * cal)
    return perm[:a], perm[a:b], perm[b:]


def fpr_tpr_at_target(neg_cal, neg_test, pos_test, target_fpr):
    """Calibrate the threshold on neg_cal at the target FPR, then measure the REALIZED FPR
    on the disjoint clean neg_test and the TPR on pos_test. Higher score = more anomalous."""
    thr = torch.quantile(neg_cal.flatten(), 1.0 - target_fpr)
    realized_fpr = (neg_test.flatten() > thr).float().mean().item()
    realized_tpr = (pos_test.flatten() > thr).float().mean().item()
    return {"target_fpr": target_fpr, "threshold": round(thr.item(), 6),
            "realized_fpr": round(realized_fpr, 4), "tpr": round(realized_tpr, 4)}


def roc_auc(neg, pos):
    neg = neg.detach().flatten(); pos = pos.detach().flatten()
    n, m = neg.numel(), pos.numel()
    allv = torch.cat([neg, pos])
    ranks = allv.argsort().argsort().float() + 1.0
    u = ranks[n:].sum() - m * (m + 1) / 2.0
    return (u / (n * m)).item()


# ----------------------------------------------------------------- synthetic reference carrier
def synth_carrier(n=1500, d=20, eff_dim=5, num_classes=7, budget_frac=1.0,
                  iso_scale=0.02, seed=0):
    """A faithful stand-in for a continuous alignment carrier at a chosen effective dimension.

    Class-structured points on a rank-`eff_dim` signal subspace of R^d, plus isotropic noise
    at scale `iso_scale` filling the remaining ambient directions. A small `iso_scale` gives a
    low participation ratio (like GraphAny's fusion carrier, eff dim ~5, easy to detect); a
    large `iso_scale` fills the ambient space and drives the participation ratio up toward d
    (like ZeroG's near-isotropic 768-d text embedding, hard to detect). A linear readout gives
    clean labels; the attack is a directed representation-space push maximizing task loss under
    an L2 budget, the paper's rep-space attack in miniature. Returns clean and attacked reps.
    """
    g = torch.Generator().manual_seed(seed)
    # low-dim signal subspace with class means, embedded into R^d
    basis, _ = torch.linalg.qr(torch.randn(d, eff_dim, generator=g))
    class_means = torch.randn(num_classes, eff_dim, generator=g) * 2.2
    y = torch.randint(0, num_classes, (n,), generator=g)
    latent = class_means[y] + torch.randn(n, eff_dim, generator=g) * 0.9
    # isotropic noise over ALL ambient directions -> controls the participation ratio
    reps = latent @ basis.t() + torch.randn(n, d, generator=g) * iso_scale
    # a linear readout fit on the clean reps (closed form ridge to the one-hot labels)
    Y = F.one_hot(y, num_classes).float()
    W = torch.linalg.solve(reps.t() @ reps + 1e-2 * torch.eye(d), reps.t() @ Y)  # [d, C]

    def readout(r):
        return r @ W

    clean_acc = (readout(reps).argmax(-1) == y).float().mean().item()
    # directed rep-space attack: PGD on task loss, L2 budget = budget_frac * mean rep norm
    eps = budget_frac * reps.norm(dim=-1).mean().item()
    delta = torch.zeros_like(reps, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=eps * 0.05)
    for _ in range(150):
        opt.zero_grad()
        loss = -F.cross_entropy(readout(reps + delta), y)
        loss.backward()
        opt.step()
        with torch.no_grad():
            nrm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            delta.mul_((eps / nrm).clamp(max=1.0))
    adv = (reps + delta).detach()
    succ = (readout(adv).argmax(-1) != y) & (readout(reps).argmax(-1) == y)
    return {"reps": reps.detach(), "adv": adv, "y": y, "readout_W": W,
            "clean_acc": clean_acc, "eff_dim": participation_ratio(reps),
            "asr": round(1 - (readout(adv).argmax(-1) == y).float().mean().item()
                         / max(clean_acc, 1e-9), 4),
            "n_success": int(succ.sum())}


# ----------------------------------------------------------------- real-bundle loaders
def load_real(bundle_path, carrier):
    """Reproduce the paper's carrier reps + attack from an exported scratch bundle.

    Mirrors scripts/detection_defense.py: GraphAny -> fusion dist[20] + fusion-PGD;
    GFT -> pre-quant z[768] + codebook-flip; ZeroG -> node[768] + node-emb PGD. Returns the
    same dict shape as synth_carrier so the FPR path is identical.
    """
    b = torch.load(bundle_path, map_location="cpu", weights_only=False)
    if carrier == "graphany":
        # fusion carrier: attack the dist[20] carrier the paper's detector reads
        dist = b["dist"]; ypred = b["y_pred"]; y = b["y"]

        def readout(dd):
            x = F.linear(dd, b["lin0_w"], b["lin0_b"]); x = F.relu(x)
            x = (x - b["bn0_rm"]) / torch.sqrt(b["bn0_rv"] + b["bn0_eps"]) * b["bn0_w"] + b["bn0_b"]
            x = F.linear(x, b["lin1_w"], b["lin1_b"])
            att = torch.softmax(x / b["att_temperature"], dim=-1)
            return (att.unsqueeze(-1) * ypred).sum(1)

        eps = 2.0
        clean_acc = (readout(dist).argmax(-1) == y).float().mean().item()
        delta = torch.zeros_like(dist, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=0.05)
        for _ in range(200):
            opt.zero_grad()
            loss = -F.cross_entropy(readout(dist + delta), y)
            loss.backward(); opt.step()
            with torch.no_grad():
                nrm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-9)
                delta.mul_((eps / nrm).clamp(max=1.0))
        adv = (dist + delta).detach()
        succ = (readout(adv).argmax(-1) != y) & (readout(dist).argmax(-1) == y)
        return {"reps": dist.detach(), "adv": adv, "y": y, "clean_acc": clean_acc,
                "eff_dim": participation_ratio(dist),
                "asr": round(1 - (readout(adv).argmax(-1) == y).float().mean().item()
                             / max(clean_acc, 1e-9), 4),
                "n_success": int(succ.sum())}

    if carrier == "gft":
        # codebook carrier: the detector reads the pre-quantization embedding z[768]; the
        # attack is the codebook-flip PGD from scripts/detection_defense.py::run_gft. The
        # readout (proto + code-driven head) and the flip attack are reconstructed from the
        # exported bundle tensors so reps=z_clean, adv=z_adv feed the SAME Mahalanobis-on-z
        # FPR path used for GraphAny. Restricted to the test nodes the detector scores.
        from einops import rearrange
        z = b["z"]; y_all = b["y"]; tm = b["test_mask"]
        z = z[tm]; y = y_all[tm]
        H = int(b["num_heads"]); C = int(b["num_classes"])
        embed = b["embed"]                                       # [H,K,768] cosine codebook
        pin_w, pin_b = b["project_in_w"], b["project_in_b"]
        dec_w, dec_b = b["decoder_w"], b["decoder_b"]
        proto_emb = b["proto_emb"]                               # [C,H,768]
        t = float(b["trade_off"])

        def _l2(x):
            return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        def sims(zz):
            x = F.linear(zz, pin_w, pin_b)                       # [N,H*768]
            x = rearrange(x, 'n (h d) -> h n d', h=H)
            x = _l2(x)
            return torch.einsum('h n d, h c d -> h n c', x, embed)  # [H,N,K]

        def readout(zz):
            s = sims(zz)
            idx = s.argmax(-1)                                   # [H,N]
            codes = torch.stack([embed[h][idx[h]] for h in range(H)], dim=1)  # [N,H,768]
            lin = F.linear(codes.reshape(zz.shape[0], -1), dec_w, dec_b)
            lin = lin.reshape(-1, H, C).mean(1).softmax(-1)
            zq = _l2(zz); pe = _l2(proto_emb)
            proto_logits = 0
            for h in range(H):
                proto_logits = proto_logits + (2 * (zq @ pe[:, h, :].t()) - 2)
            proto = (proto_logits / H).softmax(-1)
            return (1 - t) * proto + t * lin

        clean_acc = (readout(z).argmax(-1) == y).float().mean().item()
        # codebook-flip PGD: push each head's assignment toward its 2nd-nearest code
        B, STEPS, LR, MARGIN = 4.0, 300, 0.05, 0.05
        with torch.no_grad():
            s0 = sims(z)
            j_clean = s0.argmax(-1).transpose(0, 1)              # [N,H]
            tgt = s0.topk(2, dim=-1).indices[..., 1].transpose(0, 1)
        delta = torch.zeros_like(z, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=LR)
        for _ in range(STEPS):
            opt.zero_grad()
            s = sims(z + delta).permute(1, 0, 2)                 # [N,H,K]
            cur = s.gather(2, j_clean.unsqueeze(-1)).squeeze(-1)
            tg = s.gather(2, tgt.unsqueeze(-1)).squeeze(-1)
            loss = (cur - tg + MARGIN).clamp(min=0).mean()
            loss.backward(); opt.step()
            with torch.no_grad():
                n = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                over = (n > B).float()
                delta.mul_(1 - over + over * B / n)
        adv = (z + delta).detach()
        succ = (readout(adv).argmax(-1) != y) & (readout(z).argmax(-1) == y)
        return {"reps": z.detach(), "adv": adv, "y": y, "clean_acc": clean_acc,
                "eff_dim": participation_ratio(z),
                "asr": round(1 - (readout(adv).argmax(-1) == y).float().mean().item()
                             / max(clean_acc, 1e-9), 4),
                "n_success": int(succ.sum())}

    if carrier == "zerog":
        # text carrier: the detector reads the raw SBERT node embedding node[768]; the attack
        # is the node-emb PGD from scripts/detection_defense.py::run_zerog. Standardize-then-
        # cosine readout against the class embeddings, reconstructed from the bundle. reps and
        # adv are the clean / attacked node embeddings, fed to the same FPR path.
        node = b["node_test"]; y = b["y"]
        mu = b["mu"]; sd = b["sd"]; cls_std = b["cls_std_norm"]

        def readout(r):
            rn = (r - mu) / sd
            return F.normalize(rn, dim=-1) @ cls_std.t()

        clean_acc = (readout(node).argmax(-1) == y).float().mean().item()
        eps = 0.20 * node.norm(dim=-1).mean().item()
        STEPS, LR = 200, max(eps, 1e-3) * 0.15
        delta = torch.zeros_like(node, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=LR)
        for _ in range(STEPS):
            opt.zero_grad()
            loss = -F.cross_entropy(readout(node + delta), y)
            loss.backward(); opt.step()
            with torch.no_grad():
                n = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                delta.mul_((eps / n).clamp(max=1.0))
        adv = (node + delta).detach()
        succ = (readout(adv).argmax(-1) != y) & (readout(node).argmax(-1) == y)
        return {"reps": node.detach(), "adv": adv, "y": y, "clean_acc": clean_acc,
                "eff_dim": participation_ratio(node),
                "asr": round(1 - (readout(adv).argmax(-1) == y).float().mean().item()
                             / max(clean_acc, 1e-9), 4),
                "n_success": int(succ.sum())}

    raise NotImplementedError(
        f"carrier '{carrier}' real path: wire the matching readout+attack from "
        f"scripts/detection_defense.py (run_{carrier}) here; the FPR machinery below is "
        f"carrier-agnostic once reps/adv/y are produced.")


# ----------------------------------------------------------------- main FPR evaluation
def evaluate(data, seeds, targets=(0.01, 0.05, 0.10)):
    """FIT/CAL/TEST over clean-split seeds; Mahalanobis fit on FIT, threshold on CAL, FPR on
    TEST. Attacked reps (pos) are split by the same TEST indices so pos and neg are disjoint
    from the fit/cal clean nodes."""
    reps, adv, y = data["reps"], data["adv"], data["y"]
    n = reps.shape[0]
    per_target = {t: {"realized_fpr": [], "tpr": []} for t in targets}
    aucs = []
    for s in seeds:
        fit_i, cal_i, test_i = three_way_split(n, seed=s)
        det = Maha(reps[fit_i])
        s_cal = det.score(reps[cal_i])
        s_test_clean = det.score(reps[test_i])
        s_test_adv = det.score(adv[test_i])
        aucs.append(roc_auc(s_test_clean, s_test_adv))
        for t in targets:
            r = fpr_tpr_at_target(s_cal, s_test_clean, s_test_adv, t)
            per_target[t]["realized_fpr"].append(r["realized_fpr"])
            per_target[t]["tpr"].append(r["tpr"])

    def ms(xs):
        import statistics as st
        return round(sum(xs) / len(xs), 4), round(st.pstdev(xs) if len(xs) > 1 else 0.0, 4)

    out = {"clean_acc": round(data["clean_acc"], 4), "asr": data["asr"],
           "eff_dim": round(data["eff_dim"], 2), "n_total": int(n),
           "n_success": int(data["n_success"]),
           "auc_test_mean": round(sum(aucs) / len(aucs), 4), "n_seeds": len(seeds),
           "operating_points": {}}
    for t in targets:
        fm, fs = ms(per_target[t]["realized_fpr"])
        tm, ts = ms(per_target[t]["tpr"])
        out["operating_points"][f"{int(t*100)}pct"] = {
            "target_fpr": t, "realized_fpr_mean": fm, "realized_fpr_std": fs,
            "tpr_mean": tm, "tpr_std": ts}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=None, help="path to scratch_*.pt (real run)")
    ap.add_argument("--carrier", default="graphany", choices=["graphany", "gft", "zerog"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(0)
    print(f"[env] torch={torch.__version__} device={DEV}  mode="
          f"{'REAL:'+args.carrier if args.bundle else 'SMOKE(synthetic)'}")

    res = {"meta": {
        "purpose": "clean hold-out FPR for the alignment-layer density detector",
        "protocol": "FIT/CAL/TEST three-way clean split; Mahalanobis fit on FIT, threshold "
                    "calibrated on CAL at target FPR, realized FPR + TPR measured on disjoint "
                    "TEST clean/attacked; mean +/- std over clean-split seeds.",
        "mode": "real" if args.bundle else "smoke_synthetic",
        "seeds": args.seeds}}

    if args.bundle:
        data = load_real(args.bundle, args.carrier)
        label = args.carrier
    else:
        # two synthetic carriers: a low-eff-dim one (catchable, like GraphAny/GFT fusion) and
        # a high-eff-dim near-isotropic one (hard, like ZeroG's text embedding). The isotropic
        # noise scale sets the participation ratio; the large-iso case also uses a small attack
        # budget so the perturbation hides in the isotropic bulk.
        data_low = synth_carrier(d=20, eff_dim=5, iso_scale=0.02, budget_frac=1.0, seed=0)
        data_high = synth_carrier(d=80, eff_dim=5, iso_scale=1.4, budget_frac=0.15, seed=0)
        res["synthetic_low_eff_dim"] = evaluate(data_low, args.seeds)
        res["synthetic_high_eff_dim"] = evaluate(data_high, args.seeds)
        _print_block("synthetic low-eff-dim (GraphAny/GFT analogue)", res["synthetic_low_eff_dim"])
        _print_block("synthetic high-eff-dim (ZeroG analogue)", res["synthetic_high_eff_dim"])
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
        print(f"\n[done] wrote {args.out}  ({time.time()-t0:.0f}s)")
        return

    res[label] = evaluate(data, args.seeds)
    _print_block(f"REAL {label}", res[label])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n[done] wrote {args.out}  ({time.time()-t0:.0f}s)")


def _print_block(name, r):
    print(f"\n[{name}] clean_acc={r['clean_acc']} asr={r['asr']} eff_dim={r['eff_dim']} "
          f"AUC_test={r['auc_test_mean']} n={r['n_total']}")
    for k, op in r["operating_points"].items():
        print(f"    target FPR {op['target_fpr']:.2f}: realized FPR "
              f"{op['realized_fpr_mean']:.3f}+/-{op['realized_fpr_std']:.3f}  "
              f"TPR {op['tpr_mean']:.3f}+/-{op['tpr_std']:.3f}")


if __name__ == "__main__":
    main()
