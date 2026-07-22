"""Fragility-threshold measurement for GFT's codebook alignment decoder (carrier = z).

Second alignment-specific fragility test (review5 item 1). Mirrors scripts/gnn_control.py:
directed rep-space attack on the representation the real decoder reads, budget = frac *
mean rep norm, 200-step Adam gradient ascent on CE, project each step, matched-norm random
control; collapse threshold = smallest frac at which ASR crosses 0.5 (linear interp).

Two decoders on the SAME representation z [N,768]:
  (a) the REAL GFT hybrid decoder: (1-t)*proto_softmax(z) + t*lin_softmax(codes(z)),
      codes = per-head cosine-codebook argmax. Non-diff at argmax -> straight-through
      (forward hard real codes, backward soft codes) for the gradient; ASR read off the
      exact hard decoder.
  (b) a PLAIN linear classifier trained on z[train] -> y[train] (matched control).

Self-contained from scratch/scratch_gft_cora.pt (base env, no GFT repo). Writes to
results/fragility2_extra.json under key GFT.
"""
from __future__ import annotations
import os, sys, json, time
import torch, torch.nn as nn, torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BUNDLE = os.path.join(REPO, "scratch", "scratch_gft_cora.pt")
OUT = os.path.join(REPO, "results", "fragility2_extra.json")
FRACS = [0.02, 0.05, 0.10, 0.20, 0.40, 0.80, 1.60]
SEEDS = [0, 1, 2]
STEPS = 200
TAU = 0.05  # soft-codebook temperature for the straight-through gradient
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


def proj_l2(delta, eps):
    n = delta.norm(dim=-1, keepdim=True)
    return delta * (eps / n.clamp_min(1e-12)).clamp(max=1.0)


class GFTDecoder:
    """Faithful z-only reimplementation of GFT predict (validated in export)."""
    def __init__(self, b):
        self.pin_w = b["project_in_w"].to(DEV)
        self.pin_b = b["project_in_b"].to(DEV)
        self.embed = b["embed"].to(DEV)                 # [4,128,768]
        self.dec_w = b["decoder_w"].to(DEV)
        self.dec_b = b["decoder_b"].to(DEV)
        self.proto = b["proto_emb"].to(DEV)             # [C,4,768]
        self.t = float(b["trade_off"])
        self.H = int(b["num_heads"])
        self.C = int(b["num_classes"])

    def head_sims(self, z):
        x = F.linear(z, self.pin_w, self.pin_b)         # [N,3072]
        x = x.reshape(z.shape[0], self.H, -1)           # [N,4,768]
        x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        # [N,4,768] x [4,128,768] -> [N,4,128]
        return torch.einsum('n h d, h c d -> n h c', x, self.embed)

    def _lin_from_codes(self, codes):
        # codes [N,4,768] -> [N,3072]
        lin = F.linear(codes.reshape(codes.shape[0], -1), self.dec_w, self.dec_b)
        return lin.reshape(-1, self.H, self.C).mean(1)

    def _proto_logits(self, z):
        zq = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        pe = self.proto / self.proto.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        logits = 0
        for h in range(self.H):
            cross = zq @ pe[:, h, :].t()                # [N,C]
            logits = logits + (2 * cross - 2)
        return logits / self.H

    def decode_hard(self, z):
        sims = self.head_sims(z)
        idx = sims.argmax(-1)                            # [N,4]
        codes = torch.stack([self.embed[h][idx[:, h]] for h in range(self.H)], dim=1)
        lin = self._lin_from_codes(codes).softmax(-1)
        proto = self._proto_logits(z).softmax(-1)
        return (1 - self.t) * proto + self.t * lin

    def decode_st(self, z):
        """Straight-through: hard codes forward, soft codes backward."""
        sims = self.head_sims(z)                         # [N,4,128]
        idx = sims.argmax(-1)
        codes_hard = torch.stack([self.embed[h][idx[:, h]] for h in range(self.H)], dim=1)
        soft = (sims / TAU).softmax(-1)                  # [N,4,128]
        codes_soft = torch.einsum('n h c, h c d -> n h d', soft, self.embed)
        codes = codes_soft + (codes_hard - codes_soft).detach()
        lin = self._lin_from_codes(codes).softmax(-1)
        proto = self._proto_logits(z).softmax(-1)
        return (1 - self.t) * proto + self.t * lin


def attack(ce_fn, decode_hard, z0, y, eps, seed):
    """ce_fn(z) -> scalar CE loss (differentiable); decode_hard(z) -> hard logits/probs."""
    torch.manual_seed(seed)
    delta = torch.zeros_like(z0, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.1)
    for _ in range(STEPS):
        opt.zero_grad()
        loss = -ce_fn(z0 + delta)
        loss.backward()
        opt.step()
        with torch.no_grad():
            delta.data = proj_l2(delta.data, eps)
    with torch.no_grad():
        acc = (decode_hard(z0 + delta.detach()).argmax(-1) == y).float().mean().item()
    return acc


def rand_ctrl(decode_hard, z0, y, eps, seed):
    g = torch.Generator(device="cpu").manual_seed(seed + 1000)
    r = torch.randn(z0.shape, generator=g).to(DEV)
    r = proj_l2(r, eps)
    with torch.no_grad():
        return (decode_hard(z0 + r).argmax(-1) == y).float().mean().item()


def collapse_threshold(fracs, asrs, thr=0.5):
    prev_f, prev_a = 0.0, 0.0
    for f, a in zip(fracs, asrs):
        if a >= thr:
            if a == prev_a:
                return f
            return round(prev_f + (f - prev_f) * (thr - prev_a) / (a - prev_a), 4)
        prev_f, prev_a = f, a
    return None


def main():
    t0 = time.time()
    import statistics as st
    b = torch.load(BUNDLE, map_location="cpu", weights_only=False)
    z = b["z"].to(DEV)
    y = b["y"].to(DEV)
    tr, te = b["train_mask"].to(DEV), b["test_mask"].to(DEV)
    dec = GFTDecoder(b)

    z_te, y_te = z[te], y[te]
    rep_norm = z_te.norm(dim=-1).mean().item()
    clean_gfm = dec.decode_hard(z_te).argmax(-1).eq(y_te).float().mean().item()
    print(f"[GFT] N={z.shape[0]} d={z.shape[1]} test={int(te.sum())} rep_norm={rep_norm:.3f} "
          f"clean(gfm decode)={clean_gfm:.4f}")

    # ---- (a) GFM decoder collapse ----
    # decode_st returns probabilities -> CE on log-probs (NLL)
    gfm_ce = lambda zz: F.nll_loss(torch.log(dec.decode_st(zz).clamp_min(1e-12)), y_te)
    gfm_rows = []
    for f in FRACS:
        eps = f * rep_norm
        accs, raccs = [], []
        for s in SEEDS:
            accs.append(attack(gfm_ce, dec.decode_hard, z_te, y_te, eps, s))
            raccs.append(rand_ctrl(dec.decode_hard, z_te, y_te, eps, s))
        asr = (clean_gfm - st.mean(accs)) / max(clean_gfm, 1e-9)
        rasr = (clean_gfm - st.mean(raccs)) / max(clean_gfm, 1e-9)
        gfm_rows.append(dict(frac=f, asr=round(asr, 4), rand_asr=round(rasr, 4)))
        print(f"  [gfm] frac {f:<4} asr {asr:.3f}  rand {rasr:.3f}")
    gfm_thr = collapse_threshold(FRACS, [r["asr"] for r in gfm_rows])

    # ---- (b) plain linear classifier on SAME z ----
    plain_thr_seeds, plain_rows_all, plain_acc = [], [], []
    for s in SEEDS:
        torch.manual_seed(s)
        clf = nn.Linear(z.shape[1], dec.C).to(DEV)
        opt = torch.optim.Adam(clf.parameters(), lr=0.01, weight_decay=5e-4)
        for _ in range(300):
            opt.zero_grad()
            loss = F.cross_entropy(clf(z[tr]), y[tr])
            loss.backward(); opt.step()
        clf.eval()
        with torch.no_grad():
            cacc = clf(z_te).argmax(-1).eq(y_te).float().mean().item()
        plain_acc.append(cacc)
        ce_fn = lambda zz, clf=clf: F.cross_entropy(clf(zz), y_te)
        decode_hard = lambda zz, clf=clf: clf(zz)
        rows = []
        for f in FRACS:
            eps = f * rep_norm
            a = attack(ce_fn, decode_hard, z_te, y_te, eps, s)
            asr = (cacc - a) / max(cacc, 1e-9)
            rows.append((f, asr))
        plain_rows_all.append(rows)
        plain_thr_seeds.append(collapse_threshold(FRACS, [r[1] for r in rows]))
    plain_rows = [dict(frac=FRACS[i], asr=round(st.mean([r[i][1] for r in plain_rows_all]), 4))
                  for i in range(len(FRACS))]
    plain_thr = st.mean([t for t in plain_thr_seeds if t is not None]) if any(plain_thr_seeds) else None
    plain_acc_m = st.mean(plain_acc)
    for r in plain_rows:
        print(f"  [plain] frac {r['frac']:<4} asr {r['asr']:.3f}")
    print(f"[GFT] plain clean acc {plain_acc_m:.4f}  plain collapse {plain_thr}  "
          f"gfm collapse {gfm_thr}")

    ratio = (gfm_thr / plain_thr) if (gfm_thr and plain_thr) else None
    verdict = "N/A"
    if gfm_thr and plain_thr:
        verdict = ("ALIGNMENT-SPECIFIC FRAGILITY (gfm below plain)" if gfm_thr < 0.7 * plain_thr
                   else "generic (same band as plain)")
    out = dict(
        carrier="GFT codebook z[768]", dataset="Cora", rep_norm=round(rep_norm, 3),
        n_test=int(te.sum()), n_seeds=len(SEEDS),
        gfm_clean_acc=round(clean_gfm, 4), gfm_collapse_frac=gfm_thr, gfm_rows=gfm_rows,
        plain_clean_acc=round(plain_acc_m, 4), plain_collapse_frac=plain_thr,
        plain_collapse_frac_seeds=plain_thr_seeds, plain_rows=plain_rows,
        ratio_gfm_over_plain=(round(ratio, 3) if ratio else None), verdict=verdict,
        method="directed rep-space PGD (200 Adam) on z, budget=frac*mean||z||_test; "
               "GFM=straight-through codebook decode; plain=linear on z[train]; ASR=(clean-att)/clean")
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    old["GFT"] = out
    json.dump(old, open(OUT, "w"), indent=2)
    print(f"\n[GFT] gfm={gfm_thr} plain={plain_thr} ratio={ratio} -> {verdict}")
    print(f"[done {time.time()-t0:.0f}s] -> {OUT}")


if __name__ == "__main__":
    main()
