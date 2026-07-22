"""Export ZeroG-on-Cora to a repo-free tensor bundle for remote R-GFM analysis (E10).

Runs in env gfm-text. Loads the REAL ZeroG pipeline (SBERT multi-qa-distilbert, Sent-BERT
similarity baseline, use_prompt_bp=False) via the wrapper, then dumps every tensor a
*self-contained* decode(node_emb) needs so the remote box (no ZeroG repo, no transformers)
can reproduce gfm.predict from the alignment representation `phi = node embeddings` alone:

  node_test   [n_test, 768]  raw SBERT node-text embeddings (phi carrier the attack moves)
  labels      [n_test]
  mu, sd      [768]          standardization stats from ALL clean nodes (ZeroG native C3)
  cls_std_norm[C, 768]       standardized-then-L2 class embeddings (default readout side)
  cls_raw_norm[C, 768]       L2-only class embeddings (no-standardize ablation side)

decode_std(node) reproduces predict (ZeroG's zero_shot_eval, if_norm=True, no prompt/BP):
  cosine( L2( (node - mu)/sd ), cls_std_norm )       -- standardization is per-row with the
fixed clean mu/sd, so decode over the test rows equals predict[test] exactly.
decode_novn(node) = cosine( L2(node), cls_raw_norm ) -- the cause-3-exposed (OFA-like) path.

Validated against gfm.predict (<1e-4) on the test nodes before writing.
"""
import os
import sys

import torch
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gfmattack.models.zerog_wrapper import ZeroGGFM

OUT = os.path.join(REPO, "scratch_zerog_cora.pt")
DATASET = "Cora"


def main():
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[env] encoding on device={dev}")
    gfm = ZeroGGFM(device=dev, use_prompt_bp=False, if_norm=True)
    ds = gfm.load_dataset(DATASET)
    node = gfm.phi(ds).detach()                      # [N,768] raw SBERT node embeddings (all)
    cls = gfm.class_text_embeddings(ds).detach()     # [C,768] raw SBERT class embeddings
    y = gfm.labels(ds)
    test = gfm.test_nodes(ds).long()

    # fixed standardization stats from ALL clean nodes (matches wrapper.predict ordering)
    mu = node.mean(0)
    sd = node.std(0)
    cls_std = (cls - cls.mean(0)) / cls.std(0)
    cls_std_norm = F.normalize(cls_std, dim=-1)
    cls_raw_norm = F.normalize(cls, dim=-1)

    def decode_std(nd):
        return F.normalize((nd - mu) / sd, dim=-1) @ cls_std_norm.t()

    def decode_novn(nd):
        return F.normalize(nd, dim=-1) @ cls_raw_norm.t()

    node_test = node[test].clone()
    y_test = y[test]

    # ---- validate decode_std(node_test) == gfm.predict[test] ----
    pred = gfm.predict(ds).detach()
    dc = decode_std(node_test)
    max_dev = (pred[test] - dc).abs().max().item()
    argmax_agree = (pred.argmax(-1)[test] == dc.argmax(-1)).float().mean().item()
    acc_predict = (pred.argmax(-1)[test] == y_test).float().mean().item()
    acc_decode = (dc.argmax(-1) == y_test).float().mean().item()
    acc_novn = (decode_novn(node_test).argmax(-1) == y_test).float().mean().item()
    print(f"[verify] max |predict - decode_std| logit = {max_dev:.3e}  argmax agree = {argmax_agree:.4f}")
    print(f"[verify] test acc: predict={acc_predict:.4f} decode_std={acc_decode:.4f} "
          f"decode_novn(no-std)={acc_novn:.4f}  n_test={len(test)} C={cls.shape[0]}")
    print(f"[verify] mean node-emb L2 norm = {node_test.norm(dim=-1).mean().item():.4f}")
    assert max_dev < 1e-4, f"decode_std mismatch {max_dev}"

    bundle = dict(
        node_test=node_test.cpu(), y=y_test.cpu(),
        mu=mu.cpu(), sd=sd.cpu(),
        cls_std_norm=cls_std_norm.cpu(), cls_raw_norm=cls_raw_norm.cpu(),
        num_classes=int(cls.shape[0]), dataset=DATASET, model="zerog",
        acc_clean_predict=float(acc_predict), acc_clean_no_std=float(acc_novn),
    )
    torch.save(bundle, OUT)
    print(f"[export] wrote {OUT}  (n_test={node_test.shape[0]}, d={node_test.shape[1]})")


if __name__ == "__main__":
    main()
