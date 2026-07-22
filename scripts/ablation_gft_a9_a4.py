"""A9 + A4 (ablation battery) on the REAL GFT model (Cora, Seed=1 checkpoint).

A9  Targeted vs untargeted codebook token-flip (per-instance).
    - untargeted: push each head's assignment to its 2nd-nearest code (easiest flip).
    - targeted  : push each head toward a FIXED adversary-preferred code (the head's
      2nd-most-frequent clean token) -- a controlled redirection, a harder objective.
    Compare, at matched L2 budget on z: flip% (assignment changed), hit% (reached the
    chosen target, targeted only), and ASR. (The universal-vs-per-instance axis of A9
    is on the text class-embedding attack; see ABLATIONS_NOTES.md A9, cross-referenced.)

A4  Ablation method: projection-based subspace ablation vs a matched-rank random
    subspace placebo on GFT's continuous carrier z. align_then_ablate reports both
    (mediated_fraction = projection, placebo_mediated_fraction = random). LEACE/INLP
    are NOT implemented; queued as future work (arXiv 2306.03819, 2004.07667).
    Also a rank dose-response on z (reinforces A3).

Run in env gfm-gft:  conda activate gfm-gft && python scripts/ablation_gft_a9_a4.py
"""
import os
import sys

import torch
from einops import rearrange

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gfmattack.models.gft_wrapper import GFTGFM
from gfmattack.causal.align_then_ablate import align_then_ablate, dose_response
from gfmattack.eval.results import record

torch.manual_seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
BUDGETS = [2.0, 4.0]
STEPS, LR, MARGIN = 300, 0.05, 0.05
DOSE_RANKS = [1, 2, 3, 4, 6, 8, 12]


def main():
    gfm = GFTGFM(device=DEV)
    test_acc, tm = gfm.finetune("cora", split_idx=0)
    data, split = gfm._last_data, gfm._last_split
    vq = tm.vq
    from model.vq import l2norm

    y = data.y.to(DEV)
    train_mask, test_mask = split["train"], split["test"]
    num_classes = tm.num_classes
    num_heads, codebook_size, code_dim = vq.codebook.shape

    def head_sims(zz):
        x = zz.unsqueeze(1)
        x = vq.project_in(x)
        x = rearrange(x, 'b n (h d) -> h b n d', h=num_heads)
        x = l2norm(x)
        embed = vq._codebook.embed
        return torch.einsum('h b n d, h c d -> h b n c', x, embed).squeeze(2)  # [H,N,K]

    def indices_from_z(zz):
        with torch.no_grad():
            return head_sims(zz).argmax(-1).transpose(0, 1)  # [N,H]

    def codes_from_indices(idx):
        return vq.get_codes_from_indices(idx)

    z_clean = gfm.phi(data).detach()
    code_full, _ = tm.get_codes(z_clean, use_orig_codes=True)
    proto_emb = tm.get_class_prototypes(code_full[train_mask], y[train_mask], num_classes).detach()

    def decode_logits(zt, override_idx=None):
        pred_proto = tm.get_proto_logits(zt, proto_emb).softmax(-1)
        idx = indices_from_z(zt) if override_idx is None else override_idx
        codes = codes_from_indices(idx)
        lin = tm.decoder(codes).reshape(-1, num_heads, num_classes).mean(1).softmax(-1)
        return (1 - tm.trade_off) * pred_proto + tm.trade_off * lin

    def acc(logits, mask):
        return (logits.argmax(-1) == y[mask]).float().mean().item()

    zt = z_clean[test_mask].detach()
    j_clean = indices_from_z(zt)                        # [Nt,H]
    acc_clean = acc(decode_logits(zt), test_mask)
    print(f"[clean] GFT Cora test acc = {acc_clean:.4f}  (finetune best {test_acc:.4f}, "
          f"trade_off {tm.trade_off}, heads {num_heads}, K {codebook_size})")

    sims0 = head_sims(zt).detach()                      # [H,Nt,K]
    # untargeted target = 2nd-nearest per head
    tgt_untargeted = sims0.topk(2, dim=-1).indices[..., 1].transpose(0, 1)  # [Nt,H]
    # targeted target = per-head 2nd-most-frequent CLEAN code (fixed, adversary-preferred)
    fixed_tgt = torch.zeros(num_heads, dtype=torch.long, device=DEV)
    for h in range(num_heads):
        counts = torch.bincount(j_clean[:, h], minlength=codebook_size)
        fixed_tgt[h] = counts.topk(2).indices[1]
    tgt_targeted = fixed_tgt.unsqueeze(0).expand(zt.shape[0], -1).clone()   # [Nt,H]

    def run_flip(tgt, mode, B):
        delta = torch.zeros_like(zt, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=LR)
        for _ in range(STEPS):
            opt.zero_grad()
            s = head_sims(zt + delta).permute(1, 0, 2)  # [Nt,H,K]
            cur = s.gather(2, j_clean.unsqueeze(-1)).squeeze(-1)
            tg = s.gather(2, tgt.unsqueeze(-1)).squeeze(-1)
            loss = (cur - tg + MARGIN).clamp(min=0).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                nrm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                over = (nrm > B).float()
                delta.mul_(1 - over + over * B / nrm)
        with torch.no_grad():
            z_adv = zt + delta
            j_adv = indices_from_z(z_adv)
            flip = (j_adv != j_clean).float().mean().item()
            hit = (j_adv == tgt).float().mean().item()
            a_atk = acc(decode_logits(z_adv), test_mask)
            asr = (acc_clean - a_atk) / acc_clean if acc_clean > 0 else 0.0
        return dict(flip=flip, hit=hit, acc_attacked=a_atk, asr=asr, z_adv=z_adv.detach())

    print("\n[A9 targeted vs untargeted codebook token-flip]")
    print(f"{'mode':>11} {'budget':>7} {'flip%':>7} {'hit%':>7} {'atk':>7} {'ASR':>7}")
    a9_rows, best = [], None
    for mode, tgt in [("untargeted", tgt_untargeted), ("targeted", tgt_targeted)]:
        for B in BUDGETS:
            r = run_flip(tgt, mode, B)
            print(f"{mode:>11} {B:>7.2f} {100*r['flip']:>6.1f} {100*r['hit']:>6.1f} "
                  f"{r['acc_attacked']:>7.4f} {r['asr']:>7.4f}")
            a9_rows.append((mode, B, r))
            record("evasion", dict(
                model="GFT", dataset="Cora", attack=f"A9-codebook-{mode}", budget=B,
                acc_clean=round(acc_clean, 4), acc_attacked=round(r['acc_attacked'], 4),
                asr=round(r['asr'], 4), flip_rate=round(r['flip'], 4),
                hit_rate=round(r['hit'], 4)))
            if mode == "untargeted" and B == max(BUDGETS):
                best = r

    # ---- A4: projection vs random-subspace placebo on z, + dose-response ----
    z_adv = best["z_adv"]
    P = gfm.alignment_subspace(data, rank=12).to(DEV)
    tab = align_then_ablate(zt, z_adv, lambda z: decode_logits(z), y[test_mask], P, seed=0)
    d = tab.as_dict()
    print(f"\n[A4 ablation method on z, rank-12]  projection mediated = "
          f"{d['mediated_fraction']:.4f}   random placebo mediated = "
          f"{d['placebo_mediated_fraction']:.4f}   clean-abl acc = {d['acc_clean_ablated']:.4f}")
    print("  (LEACE/INLP not implemented -> queued as future work: arXiv 2306.03819, 2004.07667)")

    dose = dose_response(zt, z_adv, lambda z: decode_logits(z), y[test_mask], P, DOSE_RANKS)
    print("\n[A3-reinforce] GFT z rank dose-response:")
    print(f"{'rank':>5} {'mediated':>10}")
    for r, mf in dose:
        print(f"{r:>5} {mf:>10.4f}")

    record("causal", dict(
        model="GFT", dataset="Cora", attack="A4-codebook-untargeted-z", budget=max(BUDGETS),
        rank=12, dose_response=[[r, round(mf, 4)] for r, mf in dose],
        **{k: round(v, 4) for k, v in d.items()}))
    return a9_rows, d, dose


if __name__ == "__main__":
    main()
