"""R-GFM defenses (E7/E8) on the REAL GFT model, Cora (GPU, env gfm-gft).

Representation = GFT's continuous carrier `phi = z` [n_test, 768] (pre-quantization SAGE
embedding). Readout = the standard-setting fusion decode(z) = (1-t)*softmax(proto(z)) +
t*softmax(decoder(codes(z))), reproduced bit-for-bit from the wrapper (validated == predict).
Attack = our codebook-flip (representation-space token-flip PGD, L2 budget B=4.0 on z),
the strongest GFT attack (ASR ~0.50 undefended).

Defenses (training-free, on the representation before the readout):
  C2 randomized smoothing (gfmattack.defenses.smoothing): Gaussian noise on z, majority vote
     + Cohen et al. certified L2 radius (representation space) -- the first certified-robust
     GFM number (E8).
  C3 standardization (gfmattack.defenses.normalize.standardize): per-feature standardize z
     across nodes before the readout.

Run:  conda activate gfm-gft && python scripts/defense_rgfm_gft.py
"""
import os
import sys
import time

import torch
from einops import rearrange

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gfmattack.models.gft_wrapper import GFTGFM
from gfmattack.defenses import smoothing as sm
from gfmattack.defenses.normalize import standardize
from gfmattack.eval.results import record

NOTES = os.path.join(ROOT, "third_party", "RGFM_NOTES.md")
DATASET = "Cora"
ATTACK_B = 4.0            # strongest codebook-flip L2 budget on z (ASR ~0.50 undefended)
STEPS, LR, MARGIN = 300, 0.05, 0.05
SIGMAS = [0.1, 0.25, 0.5]
N0, N = 100, 1000
SEED = 0


def main():
    torch.manual_seed(SEED)
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gfm = GFTGFM(device=dev)
    test_acc, tm = gfm.finetune("cora", split_idx=0)
    data, split = gfm._last_data, gfm._last_split
    vq = tm.vq
    from model.vq import l2norm

    y = data.y.to(dev)
    train_mask, test_mask = split["train"], split["test"]
    num_classes = tm.num_classes
    num_heads, _, code_dim = vq.codebook.shape
    embed = vq._codebook.embed

    def head_sims(zz):
        x = zz.unsqueeze(1)
        x = vq.project_in(x)
        x = rearrange(x, 'b n (h d) -> h b n d', h=num_heads)
        x = l2norm(x)
        return torch.einsum('h b n d, h c d -> h b n c', x, embed).squeeze(2)

    def indices_from_z(zz):
        with torch.no_grad():
            return head_sims(zz).argmax(-1).transpose(0, 1)

    def codes_from_indices(idx):
        return vq.get_codes_from_indices(idx)

    z_clean = gfm.phi(data).detach()
    code_full, _ = tm.get_codes(z_clean, use_orig_codes=True)
    proto_emb = tm.get_class_prototypes(code_full[train_mask], y[train_mask], num_classes).detach()

    def lin_logits(codes):
        return tm.decoder(codes).reshape(-1, num_heads, num_classes).mean(1).softmax(-1)

    def decode(zt):
        """readout z -> logits [N, C] (hard codes; == wrapper.predict at clean input)."""
        proto = tm.get_proto_logits(zt, proto_emb).softmax(-1)
        lin = lin_logits(codes_from_indices(indices_from_z(zt)))
        return (1 - tm.trade_off) * proto + tm.trade_off * lin

    def acc(logits, mask=None):
        yy = y[test_mask] if mask is None else y[mask]
        return (logits.argmax(-1) == yy).float().mean().item()

    # ---- validate decode == predict ----
    pred_full = gfm.predict(data)
    acc_predict = (pred_full.argmax(-1)[test_mask] == y[test_mask]).float().mean().item()
    zt = z_clean[test_mask].detach()
    clean_acc = acc(decode(zt))
    assert abs(acc_predict - clean_acc) < 1e-4, f"{acc_predict} vs {clean_acc}"
    znorm = zt.norm(dim=-1).mean().item()
    print(f"[clean] decode={clean_acc:.4f} predict={acc_predict:.4f} (match)  "
          f"n_test={int(test_mask.sum())} C={num_classes} mean|z|={znorm:.3f} t={tm.trade_off}")

    # ---- our attack: codebook token-flip PGD, L2 budget B on z ----
    j_clean = indices_from_z(zt)
    sims0 = head_sims(zt).detach()
    tgt = sims0.topk(2, dim=-1).indices[..., 1].transpose(0, 1)
    delta = torch.zeros_like(zt, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=LR)
    for _ in range(STEPS):
        opt.zero_grad()
        s = head_sims(zt + delta).permute(1, 0, 2)
        cur = s.gather(2, j_clean.unsqueeze(-1)).squeeze(-1)
        tg = s.gather(2, tgt.unsqueeze(-1)).squeeze(-1)
        ((cur - tg + MARGIN).clamp(min=0).mean()).backward()
        opt.step()
        with torch.no_grad():
            nrm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            over = (nrm > ATTACK_B).float()
            delta.mul_(1 - over + over * ATTACK_B / nrm)
    z_adv = (zt + delta).detach()
    flip = (indices_from_z(z_adv) != j_clean).float().mean().item()
    atk_l2 = (z_adv - zt).norm(dim=-1).mean().item()
    atk_vanilla = acc(decode(z_adv))
    asr_vanilla = 1 - atk_vanilla / clean_acc if clean_acc > 0 else 0.0
    print(f"[attack] L2 B={ATTACK_B} (mean L2 {atk_l2:.3f}, token flip {flip:.3f}): clean "
          f"{clean_acc:.4f} -> attacked {atk_vanilla:.4f} (ASR {asr_vanilla:.3f})\n")

    rows = []
    # ---- C2 randomized smoothing on z ----
    for sigma in SIGMAS:
        ts = time.time()
        cs = (sm.smoothed_predict(decode, zt, sigma, num_classes, n=N)
              == y[test_mask]).float().mean().item()
        as_ = (sm.smoothed_predict(decode, z_adv, sigma, num_classes, n=N)
               == y[test_mask]).float().mean().item()
        cert = sm.certify(decode, zt, sigma, num_classes, n0=N0, n=N, alpha=0.001)
        certified = cert.prediction != sm.ABSTAIN
        pct_cert = certified.float().mean().item()
        rad_mean = cert.radius[certified].mean().item() if certified.any() else 0.0
        asr_s = 1 - as_ / cs if cs > 0 else 0.0
        cost = clean_acc - cs
        name = f"smoothing(sigma={sigma})"
        rows.append((name, cs, as_, asr_s, cost, rad_mean, pct_cert))
        print(f"[C2 {name}] clean {cs:.4f} atk {as_:.4f} ASR {asr_s:.3f} cost {cost:+.4f} | "
              f"cert-rad {rad_mean:.3f} pct-cert {pct_cert:.3f} ({time.time()-ts:.0f}s)")
        record("defense", dict(
            model="GFT", dataset=DATASET, defense=name, attack=name,
            clean_acc=round(cs, 4), asr_defended=round(asr_s, 4),
            asr_undefended=round(asr_vanilla, 4), clean_cost=round(cost, 4),
            certified_radius_mean=round(rad_mean, 4), pct_certified=round(pct_cert, 4),
            attack_l2=round(atk_l2, 4), n0=N0, n=N))

    # ---- C3 standardization on z ----
    cs3 = acc(decode(standardize(zt)))
    as3 = acc(decode(standardize(z_adv)))
    asr3 = 1 - as3 / cs3 if cs3 > 0 else 0.0
    cost3 = clean_acc - cs3
    rows.append(("standardize", cs3, as3, asr3, cost3, None, None))
    print(f"\n[C3 standardize] clean {cs3:.4f} atk {as3:.4f} ASR {asr3:.3f} cost {cost3:+.4f}")
    record("defense", dict(
        model="GFT", dataset=DATASET, defense="standardize", attack="standardize",
        clean_acc=round(cs3, 4), asr_defended=round(asr3, 4),
        asr_undefended=round(asr_vanilla, 4), clean_cost=round(cost3, 4)))

    append_notes(clean_acc, atk_vanilla, asr_vanilla, atk_l2, flip, znorm, rows)
    print(f"\nTotal {time.time()-t0:.0f}s")


def append_notes(clean, atk, asr_v, atk_l2, flip, znorm, rows):
    L = []
    L.append(f"\n## GFT -- codebook-flip PGD on carrier z (L2 B={ATTACK_B}, mean L2 {atk_l2:.3f}, "
             f"token flip {flip:.3f})\n")
    L.append(f"\nRepresentation phi = continuous carrier z [n_test, 768] (mean |z|={znorm:.2f}). "
             f"Readout = standard-setting fusion decode(z) (matches predict to <1e-4). Undefended: "
             f"clean {clean:.3f} -> attacked {atk:.3f} (ASR {asr_v:.3f}).\n")
    L.append("\n| defense | clean acc | attacked acc | ASR (defended) | ASR (undefended) | "
             "clean-acc cost | cert radius (mean) | % certified |")
    L.append("\n|---------|-----------|--------------|----------------|------------------|"
             "----------------|--------------------|-------------|")
    for name, ca, aa, asr, cost, rad, pct in rows:
        rads = f"{rad:.3f}" if rad is not None else "--"
        pcts = f"{pct:.3f}" if pct is not None else "--"
        L.append(f"\n| {name} | {ca:.3f} | {aa:.3f} | {asr:.3f} | {asr_v:.3f} | {cost:+.3f} | "
                 f"{rads} | {pcts} |")
    L.append("\n")
    with open(NOTES, "a") as f:
        f.write("".join(L))
    print(f"Appended results to {NOTES}")


if __name__ == "__main__":
    main()
