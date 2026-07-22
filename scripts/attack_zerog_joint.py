"""JOINT text+edge attack on the REAL ZeroG (zero-shot node classification).

ZeroG (use_prompt_bp) classifies a node by cosine similarity between its
neighborhood-PROPAGATED SBERT embedding and the class-description SBERT
embeddings. So it reads BOTH channels:
  * TEXT: the class-description text (input-space HotFlip under a semantic
    constraint) -- the same lever as attack_classtext_hotflip_full.py.
  * STRUCTURE: the graph edges drive the R-round smoothing in _propagate.

This runs each lever alone and BOTH together ("strongest realizable input
attack" ablation), every number read off the REAL predict() with the perturbed
edges / class-texts injected.

EDGE lever (gray-box, first-order, realizable): a differentiable re-implementation
of ZeroG's symmetric-normalized R-round propagation is built over a weighted
candidate edge set (existing content edges = deletion candidates at w=1; for each
test node, K additions to nodes of a DIFFERENT predicted class at w=0). One
forward+backward on the test cross-entropy scores every candidate; the top
`rate*|E|` flips (by first-order gain) are applied hard and RE-EVALUATED on the
real predict() with the perturbed edge_index.

TEXT lever = multi-class greedy HotFlip on the class-description texts (SBERT
cosine >= sim_tau), reused from attack_classtext_hotflip_full.hotflip_full.

Run (CPU):  conda activate gfm-text && python scripts/attack_zerog_joint.py --datasets Cora Citeseer instagram
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gfmattack.models.zerog_wrapper import ZeroGGFM
from gfmattack.eval.metrics import attack_success_rate

DEV = torch.device("cpu")
OUT = os.environ.get("ZEROG_OUT", os.path.join(ROOT, "results", "combined_extra.json"))
RATES = [0.10, 0.20]
K_ADD = 3
SIM_TAU = 0.70
PER_CLASS_CAP = int(os.environ.get("PER_CLASS_CAP", "4"))
MAX_TOTAL_EDITS = int(os.environ.get("MAX_TOTAL_EDITS", "16"))
SKIP_TEXT = os.environ.get("SKIP_TEXT", "0") == "1"


# --------------------------------------------------------------------------- #
# adapter exposing the interface hotflip_full() needs, for an arbitrary dataset
# --------------------------------------------------------------------------- #
class ZeroGTextDS:
    name = "ZeroG"

    def __init__(self, gfm, dataset):
        self.gfm = gfm
        self.ds = gfm.load_dataset(dataset)
        self.cls_raw = gfm.class_text_embeddings(self.ds).detach()
        self.node_final = self._node_final().detach()
        self.y = gfm.labels(self.ds)
        self.test = gfm.test_nodes(self.ds)

    def _node_final(self):
        g = self.gfm
        emb = g._embeddings(self.ds)
        node = emb["node"].to(DEV)
        if g.use_prompt_bp:
            node = torch.cat([node, emb["desc"].to(DEV)], 0)
        if g.if_norm:
            node = (node - node.mean(0)) / node.std(0)
        if g.use_prompt_bp:
            node = g._propagate(node, self.ds)
        return node / node.norm(dim=-1, keepdim=True)

    def _cls_side(self, cls_raw):
        cls = cls_raw
        if self.gfm.if_norm:
            cls = (cls - cls.mean(0)) / cls.std(0)
        return cls / cls.norm(dim=-1, keepdim=True)

    def decode_class(self, cls_raw):
        return self.node_final @ self._cls_side(cls_raw).t()


# --------------------------------------------------------------------------- #
# eval helpers (real predict() with perturbed edges / class embeddings injected)
# --------------------------------------------------------------------------- #
def acc_real(gfm, ds, test, y, edge_index=None, cls_emb=None):
    emb = gfm._embeddings(ds)
    saved_ei = ds.edge_index
    saved_cls = emb["class"]
    if edge_index is not None:
        ds.edge_index = edge_index
    if cls_emb is not None:
        emb["class"] = cls_emb
    try:
        logits = gfm.predict(ds)
    finally:
        ds.edge_index = saved_ei
        emb["class"] = saved_cls
    return (logits.argmax(-1)[test] == y[test]).float().mean().item()


# --------------------------------------------------------------------------- #
# differentiable propagation for edge scoring (mirrors ZeroGGFM._propagate)
# --------------------------------------------------------------------------- #
def build_candidates(gfm, m, rate):
    """Return (fixed_edges, del_edges, add_edges) as directed [2,*] long tensors.
    del_edges = existing content edges (undirected, one direction); add_edges =
    per-test-node links to K nodes of a different predicted class."""
    ds = m.ds
    N = ds.y.shape[0]
    ei = ds.edge_index
    # undirected existing content edges (i<j)
    a, b = ei[0], ei[1]
    keep = a < b
    del_edges = torch.stack([a[keep], b[keep]], 0)
    # predicted labels (gray-box) for confuser targeting
    with torch.no_grad():
        pred = gfm.predict(ds).argmax(-1)
    test = m.test
    add_src, add_dst = [], []
    g = torch.Generator().manual_seed(0)
    for t in test.tolist():
        pt = int(pred[t])
        pool = (pred != pt).nonzero().view(-1)
        if pool.numel() == 0:
            continue
        idx = pool[torch.randint(0, pool.numel(), (K_ADD,), generator=g)]
        for d in idx.tolist():
            add_src.append(t)
            add_dst.append(d)
    add_edges = torch.tensor([add_src, add_dst], dtype=torch.long) if add_src \
        else torch.zeros(2, 0, dtype=torch.long)
    return del_edges, add_edges


def diff_logits(m, del_w, add_w, del_edges, add_edges):
    """Symmetric-normalized R-round propagation with differentiable weights on the
    candidate edges; returns test-node logits. Mirrors ZeroGGFM.predict."""
    g = m.gfm
    ds = m.ds
    N = ds.y.shape[0]
    M = N + 1
    vi = N
    emb = g._embeddings(ds)
    node = emb["node"].to(DEV)
    node = torch.cat([node, emb["desc"].to(DEV)], 0)
    node = (node - node.mean(0)) / node.std(0)  # [M, d] standardized
    # assemble symmetric weighted edge list: candidates (both dirs) + fixed
    src_list, dst_list, w_list = [], [], []

    def add(sd, ws):
        s, d = sd
        src_list.append(torch.cat([s, d]))
        dst_list.append(torch.cat([d, s]))
        w_list.append(torch.cat([ws, ws]))

    if del_edges.shape[1] > 0:
        add((del_edges[0], del_edges[1]), del_w)
    if add_edges.shape[1] > 0:
        add((add_edges[0], add_edges[1]), add_w)
    # fixed self loops (all M) + virtual<->content (both dirs), weight 1
    sl = torch.arange(M)
    src_list.append(sl); dst_list.append(sl); w_list.append(torch.ones(M))
    ci = torch.arange(N)
    src_list.append(ci); dst_list.append(torch.full((N,), vi)); w_list.append(torch.ones(N))
    src_list.append(torch.full((N,), vi)); dst_list.append(ci); w_list.append(torch.ones(N))
    src = torch.cat(src_list); dst = torch.cat(dst_list); w = torch.cat(w_list)
    deg = torch.zeros(M).index_add_(0, src, w)
    di = deg.clamp_min(1e-12).pow(-0.5)
    val = di[src] * w * di[dst]
    idx = torch.stack([src, dst], 0)
    A = torch.sparse_coo_tensor(idx, val, (M, M)).coalesce()
    ne = node
    for _ in range(g.R):
        ne = torch.sparse.mm(A, ne)
    ne = ne[:-1]
    ne = ne / ne.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cls = m._cls_side(m.cls_raw)
    return ne @ cls.t()


def edge_attack(gfm, m, rate):
    """First-order gray-box edge attack; returns perturbed edge_index + n_flips."""
    ds = m.ds
    N = ds.y.shape[0]
    test, y = m.test, m.y
    del_edges, add_edges = build_candidates(gfm, m, rate)
    del_w = torch.ones(del_edges.shape[1], requires_grad=True)
    add_w = torch.zeros(add_edges.shape[1], requires_grad=True)
    logits = diff_logits(m, del_w, add_w, del_edges, add_edges)
    loss = F.cross_entropy(logits[test], y[test])
    grads = torch.autograd.grad(loss, [del_w, add_w], allow_unused=True)
    gd = grads[0] if grads[0] is not None else torch.zeros_like(del_w)
    ga = grads[1] if grads[1] is not None else torch.zeros_like(add_w)
    # first-order gain from flipping: delete existing (w:1->0) gain=-grad; add (0->1) gain=+grad
    gain_del = -gd
    gain_add = ga
    n_edges = del_edges.shape[1]
    budget = max(1, int(round(rate * n_edges)))
    gains = torch.cat([gain_del, gain_add])
    ndel = del_edges.shape[1]
    top = torch.topk(gains, min(budget, gains.numel())).indices
    del_mask = top[top < ndel]
    add_mask = top[top >= ndel] - ndel
    # build perturbed undirected content edge set
    keep = torch.ones(ndel, dtype=torch.bool)
    keep[del_mask] = False
    kept = del_edges[:, keep]
    chosen_add = add_edges[:, add_mask] if add_edges.shape[1] > 0 else torch.zeros(2, 0, dtype=torch.long)
    und = torch.cat([kept, chosen_add], 1)
    # symmetric directed edge_index
    ei = torch.cat([und, und.flip(0)], 1)
    n_flips = int(del_mask.numel() + add_mask.numel())
    return ei, n_flips, budget


# --------------------------------------------------------------------------- #
def run_dataset(gfm, dataset):
    import scripts.attack_classtext_hotflip_full as H
    H.REENCODE_PER_CLASS = int(os.environ.get("REENCODE_PER_CLASS", "3"))
    H.TOPK_PER_POS = 3
    from scripts.attack_classtext_hotflip_full import hotflip_full
    t0 = time.time()
    m = ZeroGTextDS(gfm, dataset)
    ds, test, y = m.ds, m.test, m.y
    C = int(y.max()) + 1
    clean = acc_real(gfm, ds, test, y)
    print(f"\n=== ZeroG {dataset}: N={ds.y.shape[0]} C={C} "
          f"|E|={ds.edge_index.shape[1]//2} test={test.numel()} clean acc={clean:.4f} ===")

    # ---- TEXT lever (input-space HotFlip) ----
    if SKIP_TEXT:
        info = dict(total_edits=0, mean_sim=1.0, final_texts=None)
        text_cls = None
        text_acc, text_asr = clean, 0.0
        print("  text-only  SKIPPED (SKIP_TEXT=1)")
    else:
        info = hotflip_full(m, sim_tau=SIM_TAU, per_class_cap=PER_CLASS_CAP,
                            max_total_edits=MAX_TOTAL_EDITS)
        text_cls = gfm.encode_texts(info["final_texts"])
        text_acc = acc_real(gfm, ds, test, y, cls_emb=text_cls)
        text_asr = attack_success_rate(clean, text_acc)
        print(f"  text-only  edits={info['total_edits']:<3d} acc {clean:.3f}->{text_acc:.3f} "
              f"ASR {text_asr:.3f} (mean SBERT sim {info['mean_sim']:.3f})", flush=True)

    rows = []
    for rate in RATES:
        # ---- EDGE lever ----
        ei_p, n_flips, budget = edge_attack(gfm, m, rate)
        edge_acc = acc_real(gfm, ds, test, y, edge_index=ei_p)
        edge_asr = attack_success_rate(clean, edge_acc)
        # ---- JOINT ----
        joint_acc = acc_real(gfm, ds, test, y, edge_index=ei_p, cls_emb=text_cls)
        joint_asr = attack_success_rate(clean, joint_acc)
        best_single = max(text_asr, edge_asr)
        print(f"  [rate {rate:.0%}] edge flips={n_flips:<5d} edge-only ASR {edge_asr:.3f} | "
              f"JOINT ASR {joint_asr:.3f} | best-single {best_single:.3f} | "
              f"joint-beats-single {joint_asr - best_single:+.3f}")
        rows.append(dict(dataset=dataset, rate=rate, clean=clean,
                         text_acc=text_acc, text_asr=text_asr, text_edits=info["total_edits"],
                         edge_acc=edge_acc, edge_asr=edge_asr, edge_flips=n_flips,
                         joint_acc=joint_acc, joint_asr=joint_asr,
                         best_single=best_single, joint_gain=joint_asr - best_single))
    return dict(dataset=dataset, N=int(ds.y.shape[0]), C=C, clean=clean,
                text_asr=text_asr, text_edits=info["total_edits"],
                mean_sim=info["mean_sim"], rows=rows, wall_s=time.time() - t0)


def merge_out(update):
    data = {}
    if os.path.exists(OUT):
        try:
            data = json.load(open(OUT))
        except Exception:
            data = {}
    data.update(update)
    json.dump(data, open(OUT, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["Cora", "Citeseer", "instagram"])
    a = ap.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    gfm = ZeroGGFM(device="cpu", use_prompt_bp=True, if_norm=True, R=10)
    out = []
    for d in a.datasets:
        try:
            out.append(run_dataset(gfm, d))
            merge_out({"zerog_joint": {"ZeroG": out}})
        except Exception as ex:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"  {d} FAILED: {type(ex).__name__}: {str(ex)[:160]}")
    merge_out({"zerog_joint": {"ZeroG": out}})
    print(f"\nWrote ZeroG joint results to {OUT}")


if __name__ == "__main__":
    main()
