"""Export GraphAny-on-Cora to a repo-free tensor bundle for remote R-GFM analysis (E10).

Runs in env gfm-graphany. Loads the REAL GraphAny (arxiv checkpoint, CoraCiteInference
pipeline) via the wrapper, then dumps every tensor a *self-contained* decode(dist) needs so
the remote box (no GraphAny repo, no hydra/dgl) can reproduce gfm.predict from the alignment
representation `phi = dist` alone:

  dist        [n_test, 20]   entropy-normalized channel-distance features (phi carrier)
  y_pred      [n_test, P, C] per-channel LinearGNN logits for the P PRED channels (fixed)
  labels      [n_test]
  mlp params  lin0 (20->H), bn0 (BatchNorm1d, eval buffers), lin1 (H->P)
  att_temperature, feat/pred channel names

decode(dist) reimplements graphany/model.py:GraphAny.forward (eval):
  att = softmax(mlp(dist) / att_temperature); fused = sum_p att[:,p] * y_pred[:,p,:]
where mlp = lin1(bn0_eval(relu(lin0(dist)))) (dropout is identity in eval).

Validated bit-for-bit against gfm.predict (<1e-4) on the test nodes before writing.
"""
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gfmattack.models.graphany_wrapper import GraphAnyGFM

CKPT = os.path.join(REPO, "third_party", "GraphAny", "checkpoints", "graph_any_arxiv.pt")
import argparse
_ap=argparse.ArgumentParser();_ap.add_argument("--dataset",default="Cora");_ap.add_argument("--lookup",default="CoraCiteInference");_A,_=_ap.parse_known_args()
DATASET=_A.dataset
OUT = os.path.join(REPO, f"scratch_graphany_{DATASET.lower()}.pt")



def main():
    torch.manual_seed(0)
    gfm = GraphAnyGFM(CKPT, dataset_lookup=_A.lookup)
    ds = gfm.load_dataset(DATASET)
    test = gfm.test_nodes(ds).long()
    y = gfm.labels(ds, test)

    model = gfm.model
    feat_channels = list(model.feat_channels)
    pred_channels = list(model.pred_channels)
    dist_test = ds.dist[test].detach().clone()                      # [n,20] phi
    # per-channel logits for the PRED channels only (fixed under a dist perturbation)
    y_pred = torch.stack([ds.unmasked_pred[c][test] for c in pred_channels], dim=1)  # [n,P,C]

    # ---- pull the MLP pieces (2-layer: lin0 -> bn0(eval) -> relu -> lin1) ----
    mlp = model.mlp
    lins = list(mlp.lins)
    bns = list(mlp.bns)
    assert len(lins) == 2, f"expected 2-layer MLP, got {len(lins)}"
    lin0, lin1 = lins[0], lins[1]
    bn0 = bns[0]
    temp = float(model.att_temperature)

    def decode(dist):
        x = torch.nn.functional.linear(dist, lin0.weight, lin0.bias)   # [n,H]
        x = torch.relu(x)
        # BatchNorm1d in eval mode: fixed running stats
        x = (x - bn0.running_mean) / torch.sqrt(bn0.running_var + bn0.eps)
        x = x * bn0.weight + bn0.bias
        att = torch.nn.functional.linear(x, lin1.weight, lin1.bias)    # [n,P]
        att = torch.softmax(att / temp, dim=-1)
        fused = (att.unsqueeze(-1) * y_pred).sum(1)                    # [n,C]
        return fused

    # ---- validate decode(dist) == gfm.predict on test nodes ----
    pred = gfm.predict(ds, nodes=test).detach()
    dc = decode(dist_test)
    max_dev = (pred - dc).abs().max().item()
    argmax_agree = (pred.argmax(-1) == dc.argmax(-1)).float().mean().item()
    acc_predict = (pred.argmax(-1) == y).float().mean().item()
    acc_decode = (dc.argmax(-1) == y).float().mean().item()
    print(f"[verify] max |predict - decode| logit = {max_dev:.3e}  argmax agree = {argmax_agree:.4f}")
    print(f"[verify] test acc: predict={acc_predict:.4f} decode={acc_decode:.4f}  "
          f"n_test={len(test)} C={y_pred.shape[-1]} P={len(pred_channels)}")
    print(f"[verify] mean dist(phi) L2 norm = {dist_test.norm(dim=-1).mean().item():.4f}")
    assert max_dev < 1e-4, f"decode mismatch {max_dev}"

    bundle = dict(
        dist=dist_test.cpu(), y_pred=y_pred.cpu(), y=y.cpu(),
        lin0_w=lin0.weight.detach().cpu(), lin0_b=lin0.bias.detach().cpu(),
        bn0_rm=bn0.running_mean.detach().cpu(), bn0_rv=bn0.running_var.detach().cpu(),
        bn0_w=bn0.weight.detach().cpu(), bn0_b=bn0.bias.detach().cpu(),
        bn0_eps=float(bn0.eps),
        lin1_w=lin1.weight.detach().cpu(), lin1_b=lin1.bias.detach().cpu(),
        att_temperature=temp, feat_channels=feat_channels, pred_channels=pred_channels,
        num_classes=int(y_pred.shape[-1]), dataset=DATASET, model="graphany",
        acc_clean_predict=float(acc_predict),
    )
    torch.save(bundle, OUT)
    print(f"[export] wrote {OUT}  (n_test={dist_test.shape[0]}, d={dist_test.shape[1]})")


if __name__ == "__main__":
    main()
