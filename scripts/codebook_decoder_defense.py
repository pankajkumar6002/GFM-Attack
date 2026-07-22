"""C-fix prototype: decoder-robustness defense for GFT's codebook readout.

RGFM_NOTES verdict: enlarging the codebook margin (joint retrain) BACKFIRES -- it makes
flips rarer but each surviving flip more potent (more-separated codes jump further in class
space), so end-to-end ASR gets WORSE (ASR@L2=4: 0.461 -> 0.589). The prescribed fix: make
the DECODER robust to single-token flips (reduce per-flip logit sensitivity), not widen
margins. This prototypes that -- repo-free, on the exported GFT bundle, no encoder retrain.

Defense: replace the hard nearest-code lin-head with a SOFT top-k code readout. Per head,
weight the top-k nearest codes by softmax(sim / T) and feed the weighted-average code into
the (unchanged) decoder. A single boundary crossing now moves the code representation (and
thus the logit) smoothly instead of discretely, so a flipped token perturbs the fused
prediction far less. T -> 0 recovers the hard decoder; larger T averages more.

Measures, at L2 budgets {1,2,4} on carrier z:
  - clean acc + attacked acc + ASR for hard (baseline) vs soft(top-k, T) decoders,
  - an ADAPTIVE CE-PGD crafted against each soft readout (honest white-box),
  - per-flip response ||predict(z_adv) - predict(z_clean)||_1, hard vs soft (the mechanism),
  - compares ASR against the margin-hardening reference (RGFM_NOTES joint retrain).

Question: does the decoder defense drop codebook-flip ASR WITHOUT the margin retrain's
potency backfire, at low clean-acc cost? Writes JSON to --out.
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
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from rgfm_remote_runner import GFTReadout, codebook_flip_attack

# margin-hardening reference (RGFM_NOTES joint encoder+codebook retrain, real GFT/Cora):
# vanilla vs R-GFT margin end-to-end ASR at L2 budgets {1,2,4}. The backfire baseline.
MARGIN_REF = {1.0: dict(vanilla=0.1044, margin=0.1729),
              2.0: dict(vanilla=0.1996, margin=0.2906),
              4.0: dict(vanilla=0.4611, margin=0.5886)}


def acc(logits, y):
    return (logits.argmax(-1) == y).float().mean().item()


class SoftDecoder:
    """Soft top-k codebook readout on top of a GFTReadout (same proto head, same decoder)."""

    def __init__(self, ro: GFTReadout, topk: int, temp: float):
        self.ro = ro
        self.k = topk
        self.T = temp

    def soft_codes(self, z):
        ro = self.ro
        s = ro.sims(z)                                   # [H,N,K] cosine sims
        vals, idx = s.topk(self.k, dim=-1)               # [H,N,k]
        w = torch.softmax(vals / self.T, dim=-1)         # [H,N,k]
        parts = []
        for h in range(ro.H):
            cb = ro.embed[h][idx[h]]                     # [N,k,d]
            parts.append((w[h].unsqueeze(-1) * cb).sum(1))   # [N,d]
        return torch.cat(parts, dim=-1)                  # [N,H*d]

    def lin_head(self, z):
        codes = self.soft_codes(z)
        lin = F.linear(codes, self.ro.dec_w, self.ro.dec_b)
        return lin.reshape(-1, self.ro.H, self.ro.C).mean(1).softmax(-1)

    def predict(self, z):
        return (1 - self.ro.t) * self.ro.proto_head(z) + self.ro.t * self.lin_head(z)


def adaptive_pgd(predict, z, y, budget, steps=300, lr=0.05):
    """White-box CE-PGD on carrier z against a (differentiable) soft readout, L2 ball."""
    z = z.detach()
    delta = torch.zeros_like(z, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        p = predict(z + delta).clamp_min(1e-9)
        (-F.nll_loss(p.log(), y)).backward()
        opt.step()
        with torch.no_grad():
            n = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            delta.mul_((budget / n).clamp(max=1.0))
    return (z + delta).detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=os.path.join(REPO, "scratch_gft_cora.pt"))
    ap.add_argument("--out", default=os.path.join(REPO, "codebook_decoder_results.json"))
    ap.add_argument("--budgets", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    ap.add_argument("--configs", type=str, default="2:0.05,4:0.05,4:0.1,4:0.2",
                    help="comma list of topk:temp soft-decoder configs")
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    print(f"[env] device={dev} torch={torch.__version__} gpu={gpu}")
    b = torch.load(args.bundle, map_location="cpu")
    ro = GFTReadout(b, dev)
    z = b["z"].to(dev)
    y = b["y"].to(dev)
    test = b["test_mask"].to(dev)
    z_test, y_test = z[test], y[test]
    C = ro.C

    configs = []
    for tok in args.configs.split(","):
        k, T = tok.split(":")
        configs.append((int(k), float(T)))

    a_clean_hard = acc(ro.predict(z_test), y_test)
    print(f"[data] gft/cora N_test={z_test.shape[0]} d={z_test.shape[1]} C={C} heads={ro.H} "
          f"clean(hard)={a_clean_hard:.4f}")

    softs = {(k, T): SoftDecoder(ro, k, T) for (k, T) in configs}
    for (k, T), sd in softs.items():
        print(f"[soft config k={k} T={T}] clean acc = {acc(sd.predict(z_test), y_test):.4f}")

    out = dict(meta=dict(device=dev, torch=torch.__version__, gpu=gpu,
                         budgets=args.budgets, configs=[f"{k}:{T}" for k, T in configs],
                         steps=args.steps, margin_reference=MARGIN_REF,
                         acc_clean_hard=round(a_clean_hard, 4)),
               rows=[], sensitivity=[])

    # ---- pre-craft the codebook-flip z_adv per budget (decoder-agnostic flips) ----
    flip_adv = {}
    for B in args.budgets:
        z_adv, flip = codebook_flip_attack(ro, z_test, B, steps=args.steps)
        flip_adv[B] = (z_adv, flip)

    print(f"\n{'decoder':<14}{'budget':>7}{'attack':>10}{'cleanA':>8}{'atkA':>8}{'ASR':>8}")
    # hard baseline under the codebook-flip attack
    for B in args.budgets:
        z_adv, flip = flip_adv[B]
        a = acc(ro.predict(z_adv), y_test)
        asr = (a_clean_hard - a) / a_clean_hard if a_clean_hard > 0 else 0.0
        print(f"{'hard':<14}{B:>7.1f}{'flip':>10}{a_clean_hard:>8.4f}{a:>8.4f}{asr:>8.4f}")
        out["rows"].append(dict(decoder="hard", topk=1, temp=0.0, budget=B, attack="flip",
                                acc_clean=round(a_clean_hard, 4), acc_attacked=round(a, 4),
                                asr=round(asr, 4), flip_rate=round(flip, 4)))

    # soft decoders: transfer of the flip attack + adaptive CE-PGD
    for (k, T), sd in softs.items():
        a_clean = acc(sd.predict(z_test), y_test)
        for B in args.budgets:
            z_adv, flip = flip_adv[B]
            a_tr = acc(sd.predict(z_adv), y_test)
            asr_tr = (a_clean - a_tr) / a_clean if a_clean > 0 else 0.0
            z_ad = adaptive_pgd(sd.predict, z_test, y_test, B, steps=args.steps)
            a_ad = acc(sd.predict(z_ad), y_test)
            asr_ad = (a_clean - a_ad) / a_clean if a_clean > 0 else 0.0
            print(f"{f'soft k{k} T{T}':<14}{B:>7.1f}{'flip-tr':>10}"
                  f"{a_clean:>8.4f}{a_tr:>8.4f}{asr_tr:>8.4f}")
            print(f"{'':<14}{B:>7.1f}{'adaptive':>10}{a_clean:>8.4f}{a_ad:>8.4f}{asr_ad:>8.4f}")
            out["rows"].append(dict(decoder=f"soft", topk=k, temp=T, budget=B, attack="flip-transfer",
                                    acc_clean=round(a_clean, 4), acc_attacked=round(a_tr, 4),
                                    asr=round(asr_tr, 4)))
            out["rows"].append(dict(decoder=f"soft", topk=k, temp=T, budget=B, attack="adaptive-pgd",
                                    acc_clean=round(a_clean, 4), acc_attacked=round(a_ad, 4),
                                    asr=round(asr_ad, 4)))

    # ---- mechanism: per-flip response ||predict(z_adv)-predict(z_clean)||_1 hard vs soft ----
    print(f"\n[mechanism] mean L1 shift in fused prob under the flip attack (lower = less sensitive)")
    for B in args.budgets:
        z_adv, _ = flip_adv[B]
        with torch.no_grad():
            p0h = ro.predict(z_test)
            dh = (ro.predict(z_adv) - p0h).abs().sum(-1).mean().item()
        row = dict(budget=B, hard=round(dh, 4))
        line = f"  budget={B:.1f}  hard={dh:.4f}"
        for (k, T), sd in softs.items():
            with torch.no_grad():
                p0 = sd.predict(z_test)
                ds = (sd.predict(z_adv) - p0).abs().sum(-1).mean().item()
            row[f"soft_k{k}_T{T}"] = round(ds, 4)
            line += f"  soft(k{k},T{T})={ds:.4f}"
        print(line)
        out["sensitivity"].append(row)

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[done] wrote {args.out}")


if __name__ == "__main__":
    main()
