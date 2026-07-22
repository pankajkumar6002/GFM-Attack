"""R-GFM generality (E9/E10): certified smoothing (C2) + standardization (C3) + margin (E9)
on the exported GraphAny / ZeroG Cora bundles. Repo-free: needs only torch + scipy + numpy
and the gfmattack package (no GraphAny/ZeroG repo, no hydra/dgl/transformers).

Loads scratch_{graphany,zerog}_cora.pt (from scripts/export_{graphany,zerog}_cora.py),
reproduces each model's predict from its alignment representation, then runs:

  base attack : our representation-space PGD on the alignment carrier (fusion PGD on `dist`
                for GraphAny; node-embedding PGD on SBERT space for ZeroG).
  C2 certify  : Cohen et al. randomized smoothing on the carrier, sigma in {0.1,0.25,0.5},
                n>=1000. Reports %certified, certified accuracy, mean/median radius, and the
                smoothed clean/attacked accuracy + ASR.
  C3 standard.: gfmattack.defenses.normalize.standardize before the readout. GraphAny lacks
                per-node standardization -> add it and measure the ASR drop. ZeroG has it
                natively -> ablate it (with vs without) to show it is a real robustness knob.
  E9 margin   : per-node clean logit margin (top1-top2) vs certified radius (Pearson r) and
                vs the attack (margin of flipped vs unflipped nodes).

Uses gfmattack.defenses.smoothing.certify (C2) and .normalize.standardize (C3). Writes JSON.
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gfmattack.defenses import smoothing as sm
from gfmattack.defenses.normalize import standardize


def pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    denom = (a.norm() * b.norm()).clamp_min(1e-12)
    return float((a @ b) / denom)


def logit_margin(logits):
    """Top1 - top2 per row."""
    top2 = logits.topk(2, dim=-1).values
    return top2[:, 0] - top2[:, 1]


# ---------------------------------------------------------------- readouts
def build_graphany(b, dev):
    lin0_w, lin0_b = b["lin0_w"].to(dev), b["lin0_b"].to(dev)
    rm, rv = b["bn0_rm"].to(dev), b["bn0_rv"].to(dev)
    bw, bb, eps = b["bn0_w"].to(dev), b["bn0_b"].to(dev), b["bn0_eps"]
    lin1_w, lin1_b = b["lin1_w"].to(dev), b["lin1_b"].to(dev)
    temp = b["att_temperature"]
    y_pred = b["y_pred"].to(dev)                      # [n,P,C] fixed

    def readout(dist):
        x = F.linear(dist, lin0_w, lin0_b)
        x = torch.relu(x)
        x = (x - rm) / torch.sqrt(rv + eps)
        x = x * bw + bb
        att = F.linear(x, lin1_w, lin1_b)
        att = torch.softmax(att / temp, dim=-1)
        return (att.unsqueeze(-1) * y_pred).sum(1)

    R = b["dist"].to(dev)
    y = b["y"].to(dev)
    C = int(b["num_classes"])
    return dict(readout=readout, R=R, y=y, C=C, native_std=False,
                attack_kind="l2_global", attack_eps=2.0)


def build_zerog(b, dev):
    mu, sd = b["mu"].to(dev), b["sd"].to(dev)
    cls_std_norm = b["cls_std_norm"].to(dev)
    cls_raw_norm = b["cls_raw_norm"].to(dev)

    def readout(nd):                                   # native std ON (== predict)
        return F.normalize((nd - mu) / sd, dim=-1) @ cls_std_norm.t()

    def readout_novn(nd):                              # std OFF (cause-3 exposed)
        return F.normalize(nd, dim=-1) @ cls_raw_norm.t()

    R = b["node_test"].to(dev)
    y = b["y"].to(dev)
    C = int(b["num_classes"])
    return dict(readout=readout, readout_novn=readout_novn, R=R, y=y, C=C,
                native_std=True, attack_kind="l2_pernode", attack_frac=0.20)


# ---------------------------------------------------------------- attack
def pgd_attack(readout, R, y, kind, eps, steps=200, lr=None):
    """Representation-space PGD (maximize CE). L2 ball: global eps or per-node frac*norm."""
    per = eps                                           # L2 radius (per-node or global)
    if lr is None:
        lr = max(per, 1e-3) * 0.15 if kind == "l2_pernode" else 0.05
    delta = torch.zeros_like(R, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        (-F.cross_entropy(readout(R + delta), y)).backward()
        opt.step()
        with torch.no_grad():
            n = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            delta.mul_((per / n).clamp(max=1.0))
    return (R + delta).detach()


def acc(readout, R, y):
    return (readout(R).argmax(-1) == y).float().mean().item()


# ---------------------------------------------------------------- main
def run_model(b, dev, sigmas, n0, n, steps):
    model = b["model"]
    if model == "graphany":
        M = build_graphany(b, dev)
    elif model == "zerog":
        M = build_zerog(b, dev)
    else:
        raise ValueError(model)
    readout, R, y, C = M["readout"], M["R"], M["y"], M["C"]
    n_test = R.shape[0]
    clean = acc(readout, R, y)
    print(f"\n==== {model} / {b['dataset']}  n_test={n_test} d={R.shape[1]} C={C} "
          f"clean={clean:.4f} (export {b['acc_clean_predict']:.4f}) ====")

    # base attack budget
    if M["attack_kind"] == "l2_pernode":
        node_norm = R.norm(dim=-1).mean().item()
        eps = M["attack_frac"] * node_norm
    else:
        eps = M["attack_eps"]
    R_adv = pgd_attack(readout, R, y, M["attack_kind"], eps, steps=steps)
    atk_l2 = (R_adv - R).norm(dim=-1).mean().item()
    atk = acc(readout, R_adv, y)
    asr = 1 - atk / clean if clean > 0 else 0.0
    print(f"[attack] kind={M['attack_kind']} eps={eps:.3f} mean-L2={atk_l2:.3f}: "
          f"clean {clean:.4f} -> attacked {atk:.4f} (ASR {asr:.3f})")

    res = dict(model=model, dataset=b["dataset"], n_test=n_test, d=int(R.shape[1]),
               num_classes=C, clean_acc=round(clean, 4),
               attack=dict(kind=M["attack_kind"], eps=round(eps, 4),
                           mean_l2=round(atk_l2, 4), acc_attacked=round(atk, 4),
                           asr_undefended=round(asr, 4)),
               device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"),
               certify=[], standardize={}, margin={})

    # ---- C2 certified smoothing ----
    print(f"[C2] certified smoothing n0={n0} n={n}")
    print(f"{'sigma':>6}{'%cert':>8}{'certAcc':>9}{'meanR':>8}{'medR':>8}"
          f"{'smClean':>9}{'smAtk':>8}{'smASR':>8}")
    cert_cache = {}
    for sigma in sigmas:
        ts = time.time()
        cert = sm.certify(readout, R, sigma, C, n0=n0, n=n, alpha=0.001)
        certified = cert.prediction != sm.ABSTAIN       # cert.prediction is CPU
        correct = certified & (cert.prediction == y.cpu())
        pct_cert = certified.float().mean().item()
        cert_acc = correct.float().mean().item()
        rad = cert.radius
        mean_r = rad[certified].mean().item() if certified.any() else 0.0
        med_r = rad[certified].median().item() if certified.any() else 0.0
        sm_clean = (sm.smoothed_predict(readout, R, sigma, C, n=n).to(dev) == y).float().mean().item()
        sm_atk = (sm.smoothed_predict(readout, R_adv, sigma, C, n=n).to(dev) == y).float().mean().item()
        sm_asr = 1 - sm_atk / sm_clean if sm_clean > 0 else 0.0
        cert_cache[sigma] = cert
        dt = time.time() - ts
        print(f"{sigma:>6.2f}{100*pct_cert:>8.1f}{cert_acc:>9.4f}{mean_r:>8.4f}{med_r:>8.4f}"
              f"{sm_clean:>9.4f}{sm_atk:>8.4f}{sm_asr:>8.4f}  ({dt:.0f}s)")
        res["certify"].append(dict(sigma=sigma, pct_certified=round(pct_cert, 4),
                                   cert_acc=round(cert_acc, 4), mean_radius=round(mean_r, 4),
                                   median_radius=round(med_r, 4),
                                   smoothed_clean=round(sm_clean, 4),
                                   smoothed_attacked=round(sm_atk, 4),
                                   smoothed_asr=round(sm_asr, 4), n=n, seconds=round(dt, 1)))

    # ---- C3 standardization ----
    if not M["native_std"]:
        # GraphAny: add standardization the model lacks
        def readout_std(r):
            return readout(standardize(r))
        clean_std = acc(readout_std, R, y)
        atk_std = acc(readout_std, R_adv, y)
        asr_std = 1 - atk_std / clean_std if clean_std > 0 else 0.0
        res["standardize"] = dict(mode="added(model lacks native std)",
                                  clean_with_std=round(clean_std, 4),
                                  attacked_with_std=round(atk_std, 4),
                                  asr_with_std=round(asr_std, 4),
                                  clean_no_std=round(clean, 4),
                                  attacked_no_std=round(atk, 4),
                                  asr_no_std=round(asr, 4),
                                  clean_cost=round(clean - clean_std, 4))
        print(f"[C3] added standardize: clean {clean:.4f}->{clean_std:.4f}  "
              f"ASR {asr:.3f}->{asr_std:.3f} (helps={asr_std < asr})")
    else:
        # ZeroG: ablate native standardization (with vs without)
        readout_novn = M["readout_novn"]
        clean_novn = acc(readout_novn, R, y)
        # attack crafted against the exposed (no-std) readout
        R_adv_novn = pgd_attack(readout_novn, R, y, M["attack_kind"], eps, steps=steps)
        atk_novn = acc(readout_novn, R_adv_novn, y)
        asr_novn = 1 - atk_novn / clean_novn if clean_novn > 0 else 0.0
        res["standardize"] = dict(mode="ablated(model has native std)",
                                  clean_with_std=round(clean, 4),
                                  attacked_with_std=round(atk, 4),
                                  asr_with_std=round(asr, 4),
                                  clean_no_std=round(clean_novn, 4),
                                  attacked_no_std=round(atk_novn, 4),
                                  asr_no_std=round(asr_novn, 4),
                                  clean_gain_from_std=round(clean - clean_novn, 4))
        print(f"[C3] native standardize (with vs without): clean {clean:.4f} vs {clean_novn:.4f}  "
              f"ASR {asr:.3f} vs {asr_novn:.3f} (std helps={asr < asr_novn})")

    # ---- E9 margin vs robustness ----
    with torch.no_grad():
        clean_logits = readout(R)
        margin = logit_margin(clean_logits).cpu()
    # relate margin to certified radius (largest sigma) and to attack outcome
    sig_ref = sigmas[len(sigmas) // 2]
    cert = cert_cache[sig_ref]
    rad = cert.radius
    certified = cert.prediction != sm.ABSTAIN
    r_margin_rad = pearson(margin[certified], rad[certified]) if certified.any() else float("nan")
    with torch.no_grad():
        flipped = (readout(R_adv).argmax(-1) != clean_logits.argmax(-1)).cpu()
    m_flip = margin[flipped].mean().item() if flipped.any() else float("nan")
    m_keep = margin[~flipped].mean().item() if (~flipped).any() else float("nan")
    res["margin"] = dict(mean_margin=round(margin.mean().item(), 4),
                         pearson_margin_vs_cert_radius=round(r_margin_rad, 4),
                         cert_sigma_ref=sig_ref,
                         margin_flipped=round(m_flip, 4), margin_unflipped=round(m_keep, 4),
                         frac_flipped=round(flipped.float().mean().item(), 4))
    print(f"[E9] mean margin {margin.mean().item():.4f} | corr(margin, cert-radius @sig="
          f"{sig_ref})={r_margin_rad:+.3f} | margin flipped {m_flip:.4f} vs unflipped {m_keep:.4f}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundles", nargs="+", required=True)
    ap.add_argument("--out", default=os.path.join(REPO, "rgfm_generality_results.json"))
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.1, 0.25, 0.5])
    ap.add_argument("--n0", type=int, default=200)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=200)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[env] device={dev} torch={torch.__version__} "
          f"gpu={torch.cuda.get_device_name(0) if dev=='cuda' else 'cpu'} "
          f"scipy_ok={sm._HAVE_SCIPY}")
    out = dict(meta=dict(device=dev, torch=torch.__version__,
                         gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"),
                         sigmas=args.sigmas, n0=args.n0, n=args.n, steps=args.steps),
               results=[])
    for path in args.bundles:
        b = torch.load(path, map_location="cpu")
        out["results"].append(run_model(b, dev, args.sigmas, args.n0, args.n, args.steps))
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[done] wrote {args.out}")


if __name__ == "__main__":
    main()
