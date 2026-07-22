"""E6 defense stress-test: inference-time defenses vs the GFT codebook-flip attack.

Takes the strongest GFT attack (representation-space token-flip, L2 budget B=4.0 on the
continuous carrier z, ASR ~0.50, flip ~1.0) and asks whether simple training-free defenses
on the discrete codebook step recover accuracy. Mirrors scripts/attack_gft_codebook.py
exactly for the clean/attack machinery (decode() validated == gfm.predict).

GFT prediction: pred = (1-t)*softmax(proto(z)) + t*softmax(decoder(codes(z))). The proto head
reads the CONTINUOUS z; only the linear head is code-driven, so a codebook defense only touches
the t-weighted linear head. Defenses (no retraining):
  - soft(temp)   : soft codebook assignment -- replace argmax nearest-code with a
                   softmax(cos/temp)-weighted combination of codes (smooths the flip).
  - reject(thr)  : reject low-margin nodes -- if the per-node min over heads of (top1 - top2
                   cosine) < thr, drop the linear head and predict from the proto head only.
  - smooth-z(s,T): randomized smoothing on the carrier -- add N(0,s) to z, average predictions
                   over T draws (hard codes).

Run in env gfm-gft:  python scripts/defense_gft.py
"""
import os
import sys

import torch
from einops import rearrange

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gfmattack.models.gft_wrapper import GFTGFM
from gfmattack.eval.results import record

torch.manual_seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
ATTACK_B = 4.0            # strongest codebook-flip budget (ASR ~0.50 undefended)
STEPS, LR, MARGIN = 300, 0.05, 0.05
SOFT_TEMPS = [0.05, 0.1]
REJECT_THRS = [0.02, 0.05]
SMOOTH_S, SMOOTH_T = 0.2, 8
NOTES = os.path.join(REPO, "third_party", "DEFENSES_NOTES.md")


def main():
    gfm = GFTGFM(device=DEV)
    test_acc, tm = gfm.finetune("cora", split_idx=0)
    data, split = gfm._last_data, gfm._last_split
    vq = tm.vq
    from model.vq import l2norm

    y = data.y.to(DEV)
    train_mask, test_mask = split["train"], split["test"]
    num_classes = tm.num_classes
    num_heads, _, code_dim = vq.codebook.shape
    embed = vq._codebook.embed  # [H,128,768]

    def head_sims(zz):
        x = zz.unsqueeze(1)
        x = vq.project_in(x)
        x = rearrange(x, 'b n (h d) -> h b n d', h=num_heads)
        x = l2norm(x)
        return torch.einsum('h b n d, h c d -> h b n c', x, embed).squeeze(2)  # [H,N,128]

    def indices_from_z(zz):
        with torch.no_grad():
            return head_sims(zz).argmax(-1).transpose(0, 1)  # [N,H]

    def codes_from_indices(idx):
        return vq.get_codes_from_indices(idx)  # [N, H*768] (h d)

    def soft_codes(zz, temp):
        w = torch.softmax(head_sims(zz) / temp, dim=-1)        # [H,N,128]
        sc = torch.einsum('h n c, h c d -> h n d', w, embed)   # [H,N,768]
        return rearrange(sc, 'h n d -> n (h d)')               # [N, H*768]

    z_clean = gfm.phi(data).detach()
    code_full, _ = tm.get_codes(z_clean, use_orig_codes=True)
    proto_emb = tm.get_class_prototypes(code_full[train_mask], y[train_mask], num_classes).detach()

    def lin_logits(codes):
        return tm.decoder(codes).reshape(-1, num_heads, num_classes).mean(1).softmax(-1)

    def decode(zt, mode="hard", temp=0.1, thr=0.0):
        proto = tm.get_proto_logits(zt, proto_emb).softmax(-1)
        if mode == "soft":
            lin = lin_logits(soft_codes(zt, temp))
        else:
            lin = lin_logits(codes_from_indices(indices_from_z(zt)))
        pred = (1 - tm.trade_off) * proto + tm.trade_off * lin
        if mode == "reject":
            s = head_sims(zt)                                  # [H,N,128]
            top2 = s.topk(2, dim=-1).values
            margin = (top2[..., 0] - top2[..., 1]).min(0).values  # per-node min over heads
            low = (margin < thr).unsqueeze(-1)
            pred = torch.where(low, proto, pred)               # low-margin -> proto only
        return pred

    def acc(logits, mask=test_mask):
        return (logits.argmax(-1) == y[mask]).float().mean().item()

    def decode_smooth(zt, s, T, seed=0):
        g = torch.Generator(device=zt.device).manual_seed(seed)
        probs = 0
        for _ in range(T):
            probs = probs + decode(zt + s * torch.randn(zt.shape, generator=g, device=zt.device))
        return probs

    # ---- validate decode() == predict ----
    pred_full = gfm.predict(data)
    acc_predict = (pred_full.argmax(-1)[test_mask] == y[test_mask]).float().mean().item()
    zt = z_clean[test_mask].detach()
    acc_decode = acc(decode(zt))
    assert abs(acc_predict - acc_decode) < 1e-4, f"{acc_predict} vs {acc_decode}"
    print(f"[clean] predict={acc_predict:.4f} decode={acc_decode:.4f} (match)  t={tm.trade_off}")

    # ---- rebuild the strongest attack (token-flip, B=4.0) ----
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

    clean_nodef = acc(decode(zt))
    atk_nodef = acc(decode(z_adv))
    print(f"[attack B={ATTACK_B}] flip {flip:.3f} | clean {clean_nodef:.4f} -> attacked "
          f"{atk_nodef:.4f} (ASR {1-atk_nodef/clean_nodef:.3f})\n")

    # ---- defenses ----
    defs = [("none", lambda z: decode(z))]
    for tp in SOFT_TEMPS:
        defs.append((f"soft(temp={tp})", (lambda z, tp=tp: decode(z, mode="soft", temp=tp))))
    for th in REJECT_THRS:
        defs.append((f"reject(thr={th})", (lambda z, th=th: decode(z, mode="reject", thr=th))))
    defs.append((f"smooth-z(s={SMOOTH_S},T={SMOOTH_T})",
                 lambda z: decode_smooth(z, SMOOTH_S, SMOOTH_T)))

    rows = []
    print(f"{'defense':<24} {'clean acc':>10} {'atk acc':>9} {'ASR':>7} {'clean cost':>11}")
    for name, fn in defs:
        ca, aa = acc(fn(zt)), acc(fn(z_adv))
        asr = 1 - aa / ca if ca > 0 else 0.0
        cost = clean_nodef - ca
        rows.append((name, ca, aa, asr, cost))
        print(f"{name:<24} {ca:>10.4f} {aa:>9.4f} {asr:>7.3f} {cost:>+11.4f}")
        record("evasion", dict(
            model="GFT", dataset="Cora", attack=f"codebook-flip+defense-{name}",
            budget=ATTACK_B, acc_clean=round(ca, 4), acc_attacked=round(aa, 4),
            asr=round(asr, 4), clean_cost=round(cost, 4), n_test=int(test_mask.sum())))

    append_notes(clean_nodef, atk_nodef, flip, rows)


def append_notes(clean_nodef, atk_nodef, flip, rows):
    L = ["\n## GFT -- codebook-flip (L2 B=%.1f on carrier z)\n" % ATTACK_B]
    L.append(f"\nUndefended: clean {clean_nodef:.3f} -> attacked {atk_nodef:.3f} "
             f"(ASR {1-atk_nodef/clean_nodef:.3f}, token flip rate {flip:.3f}). Defenses touch "
             "only the t-weighted linear (code-driven) head; the proto head reads continuous z.\n")
    L.append("\n| defense | clean acc | attacked acc | ASR (w/ def) | clean-acc cost |")
    L.append("\n|---------|-----------|--------------|--------------|----------------|")
    for name, ca, aa, asr, cost in rows:
        L.append(f"\n| {name} | {ca:.3f} | {aa:.3f} | {asr:.3f} | {cost:+.3f} |")
    L.append("\n")
    with open(NOTES, "a") as f:
        f.write("".join(L))
    print(f"\nAppended results to {NOTES}")


if __name__ == "__main__":
    main()
