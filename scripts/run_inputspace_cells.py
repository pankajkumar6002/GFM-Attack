"""Run the REALIZABLE input-space class-text HotFlip attack across the OFA/ZeroG
cells that currently report only a representation-space number in the main table.

This does NOT touch results/results.json. Every new row is appended to
results/inputspace_extra.json via a private writer. It reuses the exact attack
functions already in the repo (attack_classtext_hotflip_full.hotflip_full and
attack_text_classemb.{ZeroGText,OFAText,class_attack}), only parametrizing the
dataset (the originals hardcode Cora).

Usage:  conda run -n gfm-text python scripts/run_inputspace_cells.py MODEL DATASET
        MODEL in {zerog, ofa};  DATASET e.g. Citeseer Pubmed instagram reddit
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import scripts.attack_text_classemb as ace
import scripts.attack_classtext_hotflip_full as full
from gfmattack.eval.metrics import attack_success_rate

OUT = os.path.join(ROOT, "results", "inputspace_extra.json")

# Reuse the batched, disk-cached SBERT embeddings that attack_sweep/transfer_e2
# already produced (SAME encoders; these are exactly the embeddings the paper's
# matrix uses). Only the node encoding is cached; the HotFlip attack still
# re-encodes the (short) class texts live through the real SBERT.
EMB_CACHE = os.environ.get("E2_CACHE", os.path.join(ROOT, ".cache"))
os.makedirs(EMB_CACHE, exist_ok=True)


def _install_fast_propagate(cls):
    """Replace ZeroG's _propagate with a mathematically-identical but O(nnz*d)
    version. The wrapper forms the normalized adjacency via
    ``sparse.mm(dm, sparse.mm(adj, dm))`` (sparse@sparse) then multiplies R times;
    at N~2e4-3e4 that sparse-sparse product densifies and dominates runtime. We
    instead keep the adjacency (with self-loops + the virtual all-connected node)
    as a sparse matrix and apply symmetric normalization per step with the degree
    VECTOR:  x <- d^-1/2 (+) ( A @ ( d^-1/2 (+) x ) ), a sparse@dense matvec.
    Same operator D^-1/2 A D^-1/2, same result to fp tolerance."""
    def fast_propagate(self, node_embeds_with_virtual, ds):
        ne = node_embeds_with_virtual
        N = ds.y.shape[0]
        M = N + 1
        vi = N
        ar = torch.arange(N)
        virt = torch.stack([
            torch.cat([ar, torch.full((N,), vi)]),
            torch.cat([torch.full((N,), vi), ar]),
        ])
        sl = torch.arange(M).unsqueeze(0).repeat(2, 1)
        E = torch.cat([ds.edge_index.to(ne.device), virt.to(ne.device),
                       sl.to(ne.device)], dim=1)
        A = torch.sparse_coo_tensor(E, torch.ones(E.shape[1], device=ne.device),
                                    (M, M)).coalesce()
        deg = torch.sparse.sum(A, 1).to_dense()
        dinv = deg.pow(-0.5)
        dinv[torch.isinf(dinv)] = 0.0
        dinv = dinv.unsqueeze(1)
        x = ne
        for _ in range(self.R):
            x = torch.sparse.mm(A, dinv * x)
            x = dinv * x
        return x[:-1, :]
    cls._propagate = fast_propagate


def _install_emb_cache(cls, tag):
    orig = cls._embeddings

    def wrapped(self, graph):
        ds = self._resolve(graph)
        key = id(ds)
        if key not in self._emb_cache:
            p = os.path.join(EMB_CACHE, f"emb_{tag}_{ds.name.lower()}.pt")
            if os.path.exists(p):
                print(f"[cache] loading node/class embeddings from {p}")
                self._emb_cache[key] = torch.load(p)
                return self._emb_cache[key]
        return orig(self, graph)

    cls._embeddings = wrapped


def _write(row):
    data = []
    if os.path.exists(OUT):
        with open(OUT) as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = []
    data.append(row)
    with open(OUT, "w") as f:
        json.dump(data, f, indent=2)
    print(f"wrote row to {OUT}  (now {len(data)} rows)")


def run_cell(model_key, dataset):
    # point BOTH modules' hardcoded Cora at the target dataset
    ace.DATASET = dataset
    full.DATASET = dataset
    torch.manual_seed(full.SEED)

    from gfmattack.models.zerog_wrapper import ZeroGGFM
    from gfmattack.models.ofa_wrapper import OFAGFM
    _install_emb_cache(ZeroGGFM, "zerog")
    _install_emb_cache(OFAGFM, "ofa")
    _install_fast_propagate(ZeroGGFM)

    if model_key == "zerog":
        m = ace.ZeroGText()
    elif model_key == "ofa":
        # OFA's Pubmed categories.csv is one full description per line, which the
        # wrapper's 2-column pandas parser cannot handle. Reuse the repo's
        # gen_data.py-faithful loader (transfer_e2.load_ofa_dataset) so the class
        # texts match OFA's own construction.
        from scripts.transfer_e2 import load_ofa_dataset
        from gfmattack.models.ofa_wrapper import OFAGFM
        _orig = OFAGFM.load_dataset
        OFAGFM.load_dataset = lambda self, name: load_ofa_dataset(self, name)
        try:
            m = ace.OFAText()
        finally:
            OFAGFM.load_dataset = _orig
    else:
        raise ValueError(model_key)

    print(f"\n===== {m.name} on {dataset}: input-space class-text HotFlip =====")
    cls_norm = m.cls_raw.norm(dim=-1).mean().item()
    t0 = time.time()
    info = full.hotflip_full(m)
    dt = time.time() - t0

    base, atk = info["base_acc"], info["attacked_acc"]
    asr = attack_success_rate(base, atk)
    print(f"INPUT-SPACE: clean {base:.4f} -> attacked {atk:.4f} (ASR {asr:.3f}) "
          f"in {dt:.0f}s, {info['total_edits']} edits, mean SBERT sim {info['mean_sim']:.3f}")

    # faithfulness against the REAL predict() with edited class texts injected
    real_acc, dec_acc, maxdev = full.verify_real_predict(m, info["final_texts"])
    print(f"REAL predict() with edited class texts: {real_acc:.4f} "
          f"(decode {dec_acc:.4f}, max|dlogit| {maxdev:.2e})")

    # matched-budget representation-space class-emb attack (the realism-gap upper bound)
    mean_l2 = sum(info["l2_shift"]) / info["C"]
    cls_adv = ace.class_attack(m, mean_l2)
    rep_acc = ace.acc_of(m.decode_class(cls_adv), m.y, m.test)
    rep_asr = attack_success_rate(base, rep_acc)
    print(f"matched-L2 rep-space class-emb ASR {rep_asr:.3f} (L2 {mean_l2:.3f}, "
          f"frac {mean_l2/cls_norm:.3f})  -> realism gap {rep_asr-asr:.3f}")

    row = dict(
        model=m.name, dataset=dataset, attack="classtext-hotflip-full",
        space="input", realizable=True,
        acc_clean=round(base, 4), acc_attacked=round(atk, 4), asr=round(asr, 4),
        total_edits=info["total_edits"], edits_per_class=info["edits"],
        mean_sim=round(info["mean_sim"], 4), sim_tau=full.SIM_TAU,
        real_acc=round(real_acc, 4), n_classes=info["C"],
        matched_rep_l2=round(mean_l2, 4), matched_rep_asr=round(rep_asr, 4),
        realism_gap=round(rep_asr - asr, 4), runtime_s=round(dt, 1),
    )
    _write(row)
    return row


if __name__ == "__main__":
    mk = sys.argv[1]
    ds = sys.argv[2]
    run_cell(mk, ds)
