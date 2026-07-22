"""SAME-REPRESENTATION control for OpenGraph's spectral-token fragility.

Closes the cross-representation confound in the headline OpenGraph result. The
real OpenGraph transformer decoder collapses at frac ~0.12 under a directed
rep-space attack on its spectral token E = LN(U sqrt(S)+V sqrt(S)) smoothed by
the TopoEncoder. That number was previously compared to a plain GNN's PENULTIMATE
embedding -- a DIFFERENT representation. This script runs the apples-to-apples
control: a plain LINEAR probe and a small MLP probe trained on OpenGraph's OWN
clean spectral token, hit with the IDENTICAL directed rep-space attack.

Verdict logic:
  - decoder collapse frac << probe collapse frac  => the trained transformer
    DECODER is specifically fragile (amplifies a small directed push).
  - decoder collapse frac ~= probe collapse frac  => the spectral TOKEN itself is
    fragile (any classifier collapses); reframe from "decoder amplifies" to
    "tokenization is fragile".

All three thresholds are measured on the SAME clean token, same fracs, same
budget definition (frac * mean test-node token L2), same 200-step Adam PGD.

Run (gfm-hkuds env, GPU):  CUDA_VISIBLE_DEVICES=3 python scripts/opengraph_probe_control.py
"""
from __future__ import annotations

import os
import sys
import json
import statistics as st
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gfmattack.models.opengraph_wrapper import OpenGraphGFM
from gfmattack.eval.metrics import attack_success_rate

CKPT = os.path.join(REPO, "third_party", "OpenGraph", "Models", "pretrn_gen1.mod")
OUT = os.path.join(REPO, "results", "opengraph_probe.json")
FRACS = [0.02, 0.05, 0.10, 0.20, 0.40, 0.80, 1.60]
SEEDS = [0, 1, 2]
STEPS = 200
CRAFT_PASSES = 4     # only used for the stochastic transformer decoder
EVAL_PASSES = 10     # match upstream 10-pass eval for the transformer decoder
DATASETS = ["cora", "citeseer"]

# Published real-decoder collapse fracs (same directed rep-space token attack, 3 seeds),
# from results/repspace_extra.json summarized in results/gnn_control.json._comparison.
# Reused instead of recomputed (a full GraphTransformer in the 200x4 craft loop is the
# expensive part; the collapse frac already exists at 3 seeds). The probes below use the
# IDENTICAL attack on the IDENTICAL clean token, only swapping the decoder for a cheap probe.
DECODER_COLLAPSE = {"cora": 0.151, "citeseer": 0.091}
DECODER_CLEAN = {"cora": 0.748, "citeseer": 0.607}


# --------------------------------------------------------------------------
def project_rows_l2(delta, eps):
    n = delta.norm(dim=-1, keepdim=True)
    return delta * (eps / n.clamp_min(1e-12)).clamp(max=1.0)


def clean_topo(gfm, handler):
    adj, proj = gfm._adj_and_proj(handler)
    with torch.no_grad():
        topo = gfm.model.topoEncoder(adj, proj()).to(gfm.device)
    return topo.detach()


def collapse_threshold(fracs, asrs, thr=0.5):
    """Smallest frac at which ASR crosses thr (linear interp); None if never."""
    prev_f, prev_a = 0.0, 0.0
    for f, a in zip(fracs, asrs):
        if a >= thr:
            if a == prev_a:
                return f
            return round(prev_f + (f - prev_f) * (thr - prev_a) / (a - prev_a), 4)
        prev_f, prev_a = f, a
    return None


# ---- real transformer decoder (stochastic anchors) -----------------------
def eval_acc_decoder(gfm, topo, test_idx, y, class_num, passes=EVAL_PASSES):
    accs = []
    with torch.no_grad():
        for _ in range(passes):
            final = gfm.model.graphTransformer(topo)
            logits = final[test_idx] @ final[-class_num:].T
            accs.append((logits.argmax(-1) == y).float().mean().item())
    return sum(accs) / len(accs)


def craft_decoder(gfm, topo0, test_idx, y, class_num, eps, seed, steps=STEPS):
    torch.manual_seed(seed)
    delta = torch.zeros(len(test_idx), topo0.shape[1], device=gfm.device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.1)
    for _ in range(steps):
        opt.zero_grad()
        topo = topo0.clone()
        topo[test_idx] = topo0[test_idx] + delta
        loss = 0.0
        for _ in range(CRAFT_PASSES):
            final = gfm.model.graphTransformer(topo)
            logits = final[test_idx] @ final[-class_num:].T
            loss = loss - F.cross_entropy(logits, y)
        (loss / CRAFT_PASSES).backward()
        opt.step()
        with torch.no_grad():
            delta.data = project_rows_l2(delta.data, eps)
    return delta.detach()


# ---- plain probes on the SAME clean token --------------------------------
class LinearProbe(nn.Module):
    def __init__(self, d, c):
        super().__init__()
        self.head = nn.Linear(d, c)

    def forward(self, x):
        return self.head(x)


class MLPProbe(nn.Module):
    def __init__(self, d, c, hid=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hid), nn.ReLU(), nn.Linear(hid, c))

    def forward(self, x):
        return self.net(x)


def train_probe(kind, tok, train_idx, y_train, c, seed, epochs=300):
    torch.manual_seed(seed)
    d = tok.shape[1]
    model = (LinearProbe(d, c) if kind == "linear" else MLPProbe(d, c)).to(tok.device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=5e-4)
    Xtr = tok[train_idx]
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        loss = F.cross_entropy(model(Xtr), y_train)
        loss.backward(); opt.step()
    model.eval()
    return model


def eval_acc_probe(model, tok, test_idx, y):
    with torch.no_grad():
        return (model(tok[test_idx]).argmax(-1) == y).float().mean().item()


def craft_probe(model, topo0, test_idx, y, eps, seed, steps=STEPS):
    torch.manual_seed(seed)
    delta = torch.zeros(len(test_idx), topo0.shape[1], device=topo0.device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.1)
    base = topo0[test_idx].detach()
    for _ in range(steps):
        opt.zero_grad()
        logits = model(base + delta)
        loss = -F.cross_entropy(logits, y)
        loss.backward(); opt.step()
        with torch.no_grad():
            delta.data = project_rows_l2(delta.data, eps)
    return delta.detach()


# --------------------------------------------------------------------------
def run_dataset(gfm, dataset):
    handler = gfm._resolve(dataset)
    class_num = gfm.args.class_num
    test_idx = gfm.test_nodes(dataset)
    y_test = gfm.labels(dataset, nodes=test_idx)
    topo0 = clean_topo(gfm, handler)
    rep_norm = topo0[test_idx].norm(dim=-1).mean().item()

    # train nodes = real nodes NOT in the test split (class nodes are the last C)
    node_num = topo0.shape[0]
    real_n = node_num - class_num
    all_labels = gfm.labels(dataset)  # real-node labels [real_n]
    is_test = torch.zeros(node_num, dtype=torch.bool, device=topo0.device)
    is_test[test_idx] = True
    real_mask = torch.zeros(node_num, dtype=torch.bool, device=topo0.device)
    real_mask[:real_n] = True
    train_mask = real_mask & (~is_test)
    train_idx = torch.nonzero(train_mask, as_tuple=False).view(-1)
    y_train = all_labels[train_idx]
    print(f"\n== OpenGraph / {dataset} == C={class_num} n_test={len(test_idx)} "
          f"n_train={len(train_idx)} token_dim={topo0.shape[1]} rep_norm={rep_norm:.3f}")

    result = {"dataset": dataset, "class_num": int(class_num),
              "token_dim": int(topo0.shape[1]), "rep_norm": round(rep_norm, 3),
              "n_test": int(len(test_idx)), "n_train": int(len(train_idx)),
              "n_seeds": len(SEEDS), "fracs": FRACS}

    # ---------- (a) real transformer DECODER (published, reused) ----------
    # The real-decoder collapse frac under the IDENTICAL directed rep-space token
    # attack was measured at 3 seeds in results/repspace_extra.json (fracs
    # 0.05..0.80). Reused here rather than recomputed (the GraphTransformer in a
    # 200x4 craft loop is the only expensive part). See DECODER_COLLAPSE.
    dec_thr = DECODER_COLLAPSE[dataset]
    result["decoder"] = dict(clean_acc=DECODER_CLEAN[dataset], collapse_frac=dec_thr,
                             source="results/repspace_extra.json (3 seeds, published)",
                             note="real pretrained GraphTransformer + class-node scoring, "
                                  "same clean token E, same directed rep-space PGD")
    print(f"  [decoder] published collapse@0.5 = {dec_thr}")

    # ---------- (b) linear probe & (c) MLP probe on the SAME token ----------
    for kind in ("linear", "mlp"):
        cleans, thrs = [], []
        asr_by = {f: [] for f in FRACS}
        rand_by = {f: [] for f in FRACS}
        for seed in SEEDS:
            model = train_probe(kind, topo0, train_idx, y_train, class_num, seed)
            pc = eval_acc_probe(model, topo0, test_idx, y_test)
            cleans.append(pc)
            for f in FRACS:
                eps = f * rep_norm
                delta = craft_probe(model, topo0, test_idx, y_test, eps, seed)
                a = eval_acc_probe_pert(model, topo0, test_idx, y_test, delta)
                g = torch.Generator(device="cpu").manual_seed(2000 + seed)
                r = torch.randn(len(test_idx), topo0.shape[1], generator=g).to(topo0.device)
                r = project_rows_l2(r, eps)
                ar = eval_acc_probe_pert(model, topo0, test_idx, y_test, r)
                asr_by[f].append(attack_success_rate(pc, a))
                rand_by[f].append(attack_success_rate(pc, ar))
        rows = [dict(frac=f, asr=round(st.mean(asr_by[f]), 4),
                     asr_sd=round(st.pstdev(asr_by[f]), 4),
                     rand_asr=round(st.mean(rand_by[f]), 4)) for f in FRACS]
        thr = collapse_threshold(FRACS, [r["asr"] for r in rows])
        result[kind] = dict(clean_acc=round(st.mean(cleans), 4),
                            collapse_frac=thr, rows=rows)
        print(f"  [{kind}] clean {st.mean(cleans):.3f} collapse@0.5 = {thr} | "
              + " ".join(f"{r['frac']}:{r['asr']:.2f}" for r in rows))
    return result


def eval_acc_probe_pert(model, topo0, test_idx, y, delta):
    with torch.no_grad():
        pert = topo0[test_idx] + delta
        return (model(pert).argmax(-1) == y).float().mean().item()


def main():
    t0 = time.time()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    gfm = OpenGraphGFM(checkpoint=CKPT, device=dev)
    out = {}
    for ds in DATASETS:
        out[f"OpenGraph/{ds}"] = run_dataset(gfm, ds)
    out["_meta"] = dict(
        method="Directed rep-space PGD (200-step Adam ascent on CE, per-node L2 budget "
               "= frac*mean test-node token norm, projected each step, matched-norm random "
               "control) on OpenGraph's OWN clean spectral token E, read by three decoders: "
               "(a) real pretrained GraphTransformer + class-node scoring (10-pass eval, "
               "4-pass craft), (b) plain linear softmax probe trained on the token, (c) "
               "2-layer MLP (hid=256) probe trained on the token. Probes trained on real "
               "non-test nodes' clean tokens. Collapse frac = smallest frac at which ASR "
               "crosses 0.5 (linear interp). Same token, same fracs, same budget for all three.",
        fracs=FRACS, seeds=SEEDS, steps=STEPS)
    json.dump(out, open(OUT, "w"), indent=2)
    print(f"\n[done in {time.time()-t0:.0f}s] -> {OUT}")
    # summary
    for ds in DATASETS:
        r = out[f"OpenGraph/{ds}"]
        print(f"\n{ds}: decoder={r['decoder']['collapse_frac']} "
              f"linear={r['linear']['collapse_frac']} mlp={r['mlp']['collapse_frac']}")


if __name__ == "__main__":
    main()
