"""Token-flip-insensitive decoder PoC for GFT's codebook.

The paper says a codebook GFM needs "a decoder that is insensitive to a single token flip"
but never builds one. This is the constructive proof of concept. We keep GFT's encoder, its
codebook, and the SAME codebook-flip attack; we change ONLY the decoder, and ask whether ASR
drops versus the vanilla single-argmax decoder at matched L2 budget, and at what clean cost.

Candidate decoders (each wraps the exported GFT readout; encoder/codebook untouched):
  hard          vanilla GFT fused readout (1-t) proto(z) + t decoder(argmax-code(z)).  baseline.
  soft(k,T)     per head, softmax(sim/T) over the top-k nearest codes, feed the weighted-mean
                code into the (unchanged) decoder. A boundary crossing moves the code smoothly,
                so a flip perturbs the logit less (design (i)).
  downweight(t) reduce the trade-off t toward 0, down-weighting the flippable code head so the
                token-independent proto head dominates (design (iii): down-weight the flipped
                contribution). t=0 = proto-only.

Threat model note: "a single token flip" is the low-budget regime. GFT has 4 heads; median flip
budget ~1.38, so at L2=1 typically <=1 head flips (single-flip regime), at L2>=2 most heads flip
(the decoder cannot be asked to survive flipping ALL its tokens). We report all of {1,2,4} and
read the single-flip claim at B=1.

For each decoder x budget we report:
  - transfer: the SAME vanilla-hard codebook-flip z_adv, scored by the new decoder (honest, the
    attacker did not know the decoder changed),
  - adaptive: white-box CE-PGD crafted against the new decoder (differentiable),
  - clean acc and clean cost vs hard.
3 seeds (seeded PGD init), mean +/- std. Self-contained on scratch/scratch_gft_cora.pt.
Writes results/defense_extra.json (NEVER results/results.json).

Run:  python scripts/robust_decoder_poc.py
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from rgfm_remote_runner import GFTReadout, codebook_flip_attack

BUNDLE = os.path.join(ROOT, "scratch", "scratch_gft_cora.pt")
OUT = os.path.join(ROOT, "results", "defense_extra.json")
BUDGETS = [1.0, 2.0, 4.0]
STEPS = 200
SEEDS = [0, 1, 2]
# decoder configs: ("soft", k, T) or ("downweight", t)
SOFT_CFGS = [("soft", 4, 0.1), ("soft", 8, 0.2)]
DOWN_CFGS = [("downweight", 0.05), ("downweight", 0.0)]


def acc(pred, y):
    return (pred == y).float().mean().item()


class SoftDecoder:
    """Soft top-k codebook readout on a GFTReadout (same proto head, same decoder weights)."""

    def __init__(self, ro, topk, temp):
        self.ro, self.k, self.T = ro, topk, temp

    def soft_codes(self, z):
        ro = self.ro
        s = ro.sims(z)                                   # [H,N,K]
        vals, idx = s.topk(self.k, dim=-1)               # [H,N,k]
        w = torch.softmax(vals / self.T, dim=-1)
        parts = []
        for h in range(ro.H):
            cb = ro.embed[h][idx[h]]                     # [N,k,d]
            parts.append((w[h].unsqueeze(-1) * cb).sum(1))
        return torch.cat(parts, dim=-1)                  # [N,H*d]

    def lin_head(self, z):
        codes = self.soft_codes(z)
        lin = F.linear(codes, self.ro.dec_w, self.ro.dec_b)
        return lin.reshape(-1, self.ro.H, self.ro.C).mean(1).softmax(-1)

    def predict(self, z):
        return (1 - self.ro.t) * self.ro.proto_head(z) + self.ro.t * self.lin_head(z)


class DownweightDecoder:
    """Reduce the trade-off t (weight of the flippable code head). t=0 -> proto-only."""

    def __init__(self, ro, t):
        self.ro, self.t = ro, t

    def predict(self, z):
        if self.t == 0.0:
            return self.ro.proto_head(z)
        return (1 - self.t) * self.ro.proto_head(z) + self.t * self.ro.lin_head(z)


def adaptive_pgd(predict, z, y, budget, steps, gen, lr=0.05):
    """White-box CE-PGD on z against a (differentiable) readout, L2 ball, seeded init."""
    z = z.detach()
    delta = 1e-3 * torch.randn(z.shape, generator=gen, device=z.device)
    delta.requires_grad_(True)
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


def ms(a):
    t = torch.tensor(a)
    return round(t.mean().item(), 4), round(t.std(unbiased=False).item(), 4)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    print(f"[env] device={dev} torch={torch.__version__} gpu={gpu}")
    b = torch.load(BUNDLE, map_location="cpu")
    ro = GFTReadout(b, dev)
    z = b["z"].to(dev)
    y = b["y"].to(dev)
    test = b["test_mask"].to(dev)
    z_test, y_test = z[test], y[test]

    # decoder registry: name -> predict fn
    decoders = {"hard": ro.predict}
    for tag, k, T in SOFT_CFGS:
        decoders[f"soft(k={k},T={T})"] = SoftDecoder(ro, k, T).predict
    for tag, t in DOWN_CFGS:
        decoders[f"downweight(t={t})"] = DownweightDecoder(ro, t).predict

    clean = {name: acc(fn(z_test).argmax(-1), y_test) for name, fn in decoders.items()}
    hard_clean = clean["hard"]
    print(f"[data] N_test={z_test.shape[0]} C={ro.C} heads={ro.H}")
    for name, ca in clean.items():
        print(f"  clean acc [{name:<18}] = {ca:.4f}  (cost {hard_clean-ca:+.4f})")

    # per (decoder, budget) accumulate acc across seeds
    acc_tr = {(n, B): [] for n in decoders for B in BUDGETS}
    acc_ad = {(n, B): [] for n in decoders for B in BUDGETS}

    for seed in SEEDS:
        t0 = time.time()
        gen = torch.Generator(device=dev).manual_seed(seed)
        torch.manual_seed(seed)
        # vanilla-hard codebook-flip z_adv per budget (decoder-agnostic flips, for transfer)
        flip_adv = {}
        for B in BUDGETS:
            z_adv, _ = codebook_flip_attack(ro, z_test, B, steps=STEPS)
            flip_adv[B] = z_adv
        for name, fn in decoders.items():
            for B in BUDGETS:
                a_tr = acc(fn(flip_adv[B]).argmax(-1), y_test)
                acc_tr[(name, B)].append(a_tr)
                z_ad = adaptive_pgd(fn, z_test, y_test, B, steps=STEPS, gen=gen)
                a_ad = acc(fn(z_ad).argmax(-1), y_test)
                acc_ad[(name, B)].append(a_ad)
        print(f"[seed {seed}] done ({time.time()-t0:.0f}s)")

    # build result rows: ASR vs each decoder's OWN clean, matched-budget vs hard
    rows = []
    for name in decoders:
        ca = clean[name]
        for B in BUDGETS:
            tr_acc_m, tr_acc_s = ms(acc_tr[(name, B)])
            ad_acc_m, ad_acc_s = ms(acc_ad[(name, B)])
            asr_tr = ms([1 - a / ca for a in acc_tr[(name, B)]]) if ca > 0 else (0, 0)
            asr_ad = ms([1 - a / ca for a in acc_ad[(name, B)]]) if ca > 0 else (0, 0)
            rows.append(dict(decoder=name, budget=B, clean_acc=round(ca, 4),
                             clean_cost=round(hard_clean - ca, 4),
                             asr_transfer=list(asr_tr), asr_adaptive=list(asr_ad),
                             atk_acc_transfer=[tr_acc_m, tr_acc_s],
                             atk_acc_adaptive=[ad_acc_m, ad_acc_s]))

    result = dict(meta=dict(model="GFT", dataset="Cora", attack="codebook-flip PGD",
                            budgets=BUDGETS, steps=STEPS, seeds=SEEDS, device=dev, gpu=gpu,
                            hard_clean_acc=round(hard_clean, 4)),
                  rows=rows)
    write_extra("gft_robust_decoder_poc", result)

    # print a compact table at each budget
    print("\n=== Robust-decoder PoC: ASR (mean over 3 seeds), vanilla-hard baseline ===")
    for B in BUDGETS:
        print(f"\n-- budget L2={B} --")
        print(f"{'decoder':<18}{'clean':>8}{'cost':>8}{'ASR_transfer':>16}{'ASR_adaptive':>16}")
        for name in decoders:
            r = next(x for x in rows if x["decoder"] == name and x["budget"] == B)
            print(f"{name:<18}{r['clean_acc']:>8.3f}{r['clean_cost']:>+8.3f}"
                  f"{r['asr_transfer'][0]:>11.3f}+/-{r['asr_transfer'][1]:.2f}"
                  f"{r['asr_adaptive'][0]:>11.3f}+/-{r['asr_adaptive'][1]:.2f}")
    print(f"\n[done] appended to {OUT}")


def write_extra(key, obj):
    data = {}
    if os.path.exists(OUT):
        try:
            with open(OUT) as f:
                data = json.load(f)
        except Exception:
            data = {}
    data[key] = obj
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(data, f, indent=2)


if __name__ == "__main__":
    main()
