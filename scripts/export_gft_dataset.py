"""Export GFT-on-Cora to a repo-free tensor bundle for remote R-GFT analysis.

Runs in env gfm-gft. Loads the real GFT (Seed=1 checkpoint), finetunes a TaskModel on
Cora split 0 via the wrapper, then dumps every tensor a *self-contained* decode(z) needs
so the remote box (no GFT repo, no torch_geometric) can reproduce gfm.predict from z alone:

  z            [N,768]   continuous carrier (pre-quantization encoder output)
  y            [N]       labels
  train/test/val masks
  project_in_{w,b}       VQ Linear 768->3072 (per-head projection)
  embed        [4,128,768]  cosine codebook C (raw, as used by the real VQ)
  decoder_{w,b}          Linear 3072 -> 4*num_classes (the code-driven linear head)
  proto_emb    [C,4,768] fixed class prototypes (clean train codes, l2normed+scatter_mean)
  trade_off, num_heads, num_classes

decode(z) reimplements task/node.py:eval_node (standard, use_z_in_predict=True):
  pred = (1-t)*softmax(proto(z, proto_emb)) + t*softmax(decoder(codes(z))).mean_heads
It is validated bit-for-bit against gfm.predict (<1e-3) before writing.
"""
import os
import sys

import torch
from einops import rearrange

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gfmattack.models.gft_wrapper import GFTGFM

DEV = "cuda" if torch.cuda.is_available() else "cpu"
import argparse
_ap = argparse.ArgumentParser(); _ap.add_argument("--dataset", default="cora"); _ap.add_argument("--split", type=int, default=0); _A, _ = _ap.parse_known_args()
DATASET = _A.dataset
OUT = os.path.join(REPO, f"scratch_gft_{DATASET}.pt")


def main():
    torch.manual_seed(0)
    gfm = GFTGFM(device=DEV)
    best_test, tm = gfm.finetune(DATASET, split_idx=_A.split)
    data, split = gfm._last_data, gfm._last_split
    vq = tm.vq
    from model.vq import l2norm

    y = data.y.to(DEV)
    train_mask, test_mask, val_mask = split["train"], split["test"], split.get("valid", split.get("val"))
    num_classes = tm.num_classes
    num_heads = vq.codebook.shape[0]
    embed = vq._codebook.embed.detach()            # [4,128,768] raw cosine codebook

    # ---- self-contained decode pieces (must mirror the wrapper exactly) ----
    def head_sims(zz):
        x = zz.unsqueeze(1)                          # [N,1,768]
        x = vq.project_in(x)                         # [N,1,3072]
        x = rearrange(x, 'b n (h d) -> h b n d', h=num_heads)
        x = l2norm(x)
        return torch.einsum('h b n d, h c d -> h b n c', x, embed).squeeze(2)  # [4,N,128]

    def indices_from_z(zz):
        with torch.no_grad():
            return head_sims(zz).argmax(-1).transpose(0, 1)     # [N,4]

    z_clean = gfm.phi(data).detach()
    code_full, _ = tm.get_codes(z_clean, use_orig_codes=True)   # [N,4,768]
    proto_emb = tm.get_class_prototypes(
        code_full[train_mask], y[train_mask], num_classes).detach()   # [C,4,768]

    # ---- validate gfm.predict == self-contained decode over exported tensors ----
    pin_w = vq.project_in.weight.detach()
    pin_b = vq.project_in.bias.detach()
    dec_w = tm.decoder.weight.detach()
    dec_b = tm.decoder.bias.detach()
    trade_off = float(tm.trade_off)

    def decode_selfcontained(zz):
        # per-head cosine sims via exported Linear + embed
        x = torch.nn.functional.linear(zz, pin_w, pin_b)          # [N,3072]
        x = rearrange(x, 'n (h d) -> h n d', h=num_heads)
        x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        sims = torch.einsum('h n d, h c d -> h n c', x, embed)    # [4,N,128]
        idx = sims.argmax(-1)                                     # [4,N]
        # codes gather: embed[h, idx[h]] -> [4,N,768] -> [N,4*768]
        codes = torch.stack([embed[h][idx[h]] for h in range(num_heads)], dim=1)  # [N,4,768]
        codes = codes.reshape(zz.shape[0], -1)                    # [N,3072]
        lin = torch.nn.functional.linear(codes, dec_w, dec_b)
        lin = lin.reshape(-1, num_heads, num_classes).mean(1).softmax(-1)
        # proto head: cosine distance z vs proto_emb, summed over 4 heads /4
        zq = l2norm(zz)                                           # [N,768]
        pe = l2norm(proto_emb)                                    # [C,4,768]
        proto_logits = 0
        for h in range(num_heads):
            cross = zq @ pe[:, h, :].t()                          # [N,C]
            proto_logits = proto_logits + (2 * cross - 2)         # -(2-2cos)
        proto_logits = proto_logits / num_heads
        proto = proto_logits.softmax(-1)
        return (1 - trade_off) * proto + trade_off * lin

    pred_full = gfm.predict(data)
    ap = pred_full.argmax(-1)
    dc = decode_selfcontained(z_clean)
    max_prob_diff = (pred_full - dc).abs().max().item()
    argmax_agree = (ap == dc.argmax(-1)).float().mean().item()
    acc_predict = (ap[test_mask] == y[test_mask]).float().mean().item()
    acc_decode = (dc.argmax(-1)[test_mask] == y[test_mask]).float().mean().item()
    print(f"[verify] best_test(finetune)={best_test:.4f}")
    print(f"[verify] max |predict - decode| prob = {max_prob_diff:.3e}  argmax agree = {argmax_agree:.4f}")
    print(f"[verify] test acc: predict={acc_predict:.4f} decode={acc_decode:.4f}")
    assert max_prob_diff < 1e-3, f"decode mismatch {max_prob_diff}"

    bundle = dict(
        z=z_clean.cpu(), y=y.cpu(),
        train_mask=train_mask.cpu(), test_mask=test_mask.cpu(),
        val_mask=(val_mask.cpu() if val_mask is not None else None),
        project_in_w=pin_w.cpu(), project_in_b=pin_b.cpu(),
        embed=embed.cpu(),
        decoder_w=dec_w.cpu(), decoder_b=dec_b.cpu(),
        proto_emb=proto_emb.cpu(),
        trade_off=trade_off, num_heads=int(num_heads), num_classes=int(num_classes),
        dataset=DATASET, model="gft", best_test=float(best_test),
        acc_clean_predict=float(acc_predict),
    )
    torch.save(bundle, OUT)
    print(f"[export] wrote {OUT}  (N={z_clean.shape[0]}, d={z_clean.shape[1]}, "
          f"C={num_classes}, heads={num_heads})")
    print(f"[export] test nodes = {int(test_mask.sum())}, train = {int(train_mask.sum())}")


if __name__ == "__main__":
    main()
