"""Classical GNN structure-attack BASELINES transferred to a GFM.

The comparison the paper needs: classical structure attacks (Metattack, PGD topology
attack, DeepRobust global_attack) are crafted against a SURROGATE 2-layer GCN. A GFM is
a different model (a spectral SVD tokenizer + graph transformer). We craft the perturbed
adjacency against the GCN surrogate on the GFM's OWN graph (so there is no node-alignment
confound), then feed that SAME perturbed adjacency into the GFM and read its zero-shot
accuracy drop. If the classical attack does not specifically reach the GFM's tokenizer, its
transferred ASR should sit below our alignment-targeted (spectral-edge) attack at the same
edge budget, and above random.

Editable region matches our spectral-edge attack: real-real node pairs only. The C
class-prototype nodes and all real<->class edges are left untouched, so the surrogate and
the GFM see the same clean class wiring; only the citation subgraph is perturbed.

Honest eval: crafted edge set is embedded into the GFM's full adjacency, the graph is
rebuilt through OpenGraph's OWN pipeline (re-normalized adjacency + a fresh InitialProjector
that RE-RUNS the SVD on the perturbed graph), and accuracy is the real predict() averaged
over N_EVAL passes -- identical protocol to scripts/attack_opengraph.py.

Run:  conda activate gfm-hkuds
      python scripts/attack_baselines.py --dataset cora --attacks metattack pgd random \
             --budgets 0.05 0.10 0.20 --device cuda:2
"""
import argparse
import io
import os
import pickle
import sys
import time
import types
import warnings
import zipfile

import numpy as np
import scipy.sparse as sp
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# --- shim optional DeepRobust deps we do not use (PRBCD / node2vec paths) ---
sys.modules.setdefault("warnings", warnings)
if "torch_sparse" not in sys.modules:
    _ts = types.ModuleType("torch_sparse")

    class _SparseTensor:  # noqa: D401 - placeholder, never instantiated here
        pass

    def _ts_getattr(name):
        if name == "SparseTensor":
            return _SparseTensor
        return lambda *a, **k: None

    _ts.__getattr__ = _ts_getattr
    sys.modules["torch_sparse"] = _ts

from deeprobust.graph.defense.gcn import GCN  # noqa: E402
from deeprobust.graph.global_attack import Metattack, PGDAttack  # noqa: E402

from gfmattack.models.opengraph_wrapper import OpenGraphGFM  # noqa: E402
from gfmattack.eval.metrics import attack_success_rate  # noqa: E402
from gfmattack.eval.results import record  # noqa: E402

CKPT = os.path.join(ROOT, "third_party", "OpenGraph", "Models", "pretrn_gen1.mod")
NOTES = os.path.join(ROOT, "third_party", "BASELINES_NOTES.md")
N_EVAL = 10
SURR_HID = 16
SURR_ITERS = 200
META_TRAIN_ITERS = 100


# --------------------------------------------------------------------------- data
def load_feats(gfm, name):
    """OpenGraph node features for `name` (cora ships .pkl, citeseer .pkl.zip)."""
    d = os.path.join(gfm.args.data_dir, name)
    p = os.path.join(d, "feats.pkl")
    if os.path.exists(p):
        with open(p, "rb") as f:
            feats = pickle.load(f)
    else:
        with zipfile.ZipFile(p + ".zip") as z:
            feats = pickle.load(io.BytesIO(z.read("feats.pkl")))
    if sp.issparse(feats):
        feats = feats.toarray()
    return np.asarray(feats, dtype=np.float32)


def real_block(handler, C):
    """Clean symmetric 0/1 real-real adjacency block (csr), Nr x Nr."""
    A = sp.csr_matrix(handler.adj)
    Nr = A.shape[0] - C
    real = A[:Nr, :Nr].copy()
    real.data[:] = 1.0
    real.setdiag(0)
    real.eliminate_zeros()
    return real, Nr


# ------------------------------------------------------------------ GFM eval seam
def rebuild_and_eval(gfm, handler, full_clean_csr, modified_block, Nr, test, labels):
    """Embed `modified_block` (Nr x Nr 0/1) into the full adjacency, rebuild through
    OpenGraph's pipeline, and return the real-model zero-shot accuracy (N_EVAL-pass avg).
    """
    from model import InitialProjector  # OpenGraph node_classification/model.py

    N = full_clean_csr.shape[0]
    A = full_clean_csr.tolil(copy=True)
    A[:Nr, :Nr] = 0                       # clear old citation subgraph
    A = A.tocsr()
    mb = sp.csr_matrix(modified_block)
    full = sp.bmat([[mb, full_clean_csr[:Nr, Nr:]],
                    [full_clean_csr[Nr:, :Nr], full_clean_csr[Nr:, Nr:]]],
                   format="coo").astype(np.float32)
    torch_adj, asym_adj = handler.make_torch_adj(full)
    asym_adj = asym_adj.to(gfm.device)
    new_proj = InitialProjector(asym_adj)

    saved = (handler.torch_adj, handler.asym_adj, handler.initial_projector)
    handler.torch_adj = torch_adj.to(gfm.device)
    handler.asym_adj = asym_adj
    handler.initial_projector = new_proj
    try:
        accs = []
        for _ in range(N_EVAL):
            pred = gfm.predict(handler, nodes=test).argmax(-1)
            accs.append(float((pred == labels).float().mean()))
        acc = float(np.mean(accs))
    finally:
        handler.torch_adj, handler.asym_adj, handler.initial_projector = saved
    return acc


def n_flips(clean_block, modified_block):
    diff = (sp.csr_matrix(modified_block) != sp.csr_matrix(clean_block))
    return int(diff.nnz // 2)


# ----------------------------------------------------------------------- attacks
def run_metattack(feats, clean_csr, labels_np, idx_train, idx_unlabeled, n_pert, device):
    # DeepRobust's dense meta-gradient path needs a dense adjacency (to_tensor keeps
    # a dense array dense; a scipy matrix would become a sparse CUDA tensor and break
    # torch.ones_like/eye ops inside the attack).
    dense = np.asarray(clean_csr.todense(), dtype=np.float32)
    nfeat, nclass = feats.shape[1], int(labels_np.max()) + 1
    surrogate = GCN(nfeat=nfeat, nhid=SURR_HID, nclass=nclass, dropout=0.0,
                    with_relu=False, with_bias=False, device=device).to(device)
    surrogate.fit(feats, dense, labels_np, idx_train, train_iters=SURR_ITERS)
    atk = Metattack(model=surrogate, nnodes=dense.shape[0],
                    feature_shape=feats.shape, attack_structure=True,
                    attack_features=False, device=device, lambda_=0.0,
                    train_iters=META_TRAIN_ITERS).to(device)
    atk.attack(feats, dense, labels_np, idx_train, idx_unlabeled, n_pert,
               ll_constraint=False)
    return atk.modified_adj.detach().cpu().numpy()


def run_pgd(feats, clean_csr, labels_np, idx_train, idx_target, n_pert, device):
    dense = np.asarray(clean_csr.todense(), dtype=np.float32)
    nfeat, nclass = feats.shape[1], int(labels_np.max()) + 1
    victim = GCN(nfeat=nfeat, nhid=SURR_HID, nclass=nclass, dropout=0.5,
                 with_relu=True, with_bias=True, device=device).to(device)
    victim.fit(feats, dense, labels_np, idx_train, train_iters=SURR_ITERS)
    atk = PGDAttack(model=victim, nnodes=dense.shape[0], loss_type="CE",
                    device=device).to(device)
    # PGD maximizes loss on the nodes passed as idx_train; target the GFM's test set.
    atk.attack(feats, dense, labels_np, idx_target, n_pert, epochs=200)
    return atk.modified_adj.detach().cpu().numpy()


def run_random(clean_csr, Nr, n_pert, seed):
    rng = np.random.default_rng(seed)
    A = sp.lil_matrix(clean_csr, copy=True)
    tri = np.triu_indices(Nr, 1)
    picks = rng.choice(tri[0].shape[0], size=n_pert, replace=False)
    for k in picks:
        i, j = int(tri[0][k]), int(tri[1][k])
        v = 1.0 - A[i, j]
        A[i, j] = v
        A[j, i] = v
    return A.tocsr()


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    choices=["cora", "citeseer", "pubmed"])
    ap.add_argument("--attacks", nargs="+", default=["metattack", "pgd", "random"])
    ap.add_argument("--budgets", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    ap.add_argument("--device", default="cuda:2")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    dev = args.device
    gfm = OpenGraphGFM(checkpoint=CKPT, device=dev)
    handler = gfm._resolve(args.dataset)
    C = gfm.args.class_num
    full_clean = sp.csr_matrix(handler.adj).astype(np.float32)
    clean_block, Nr = real_block(handler, C)
    n_edges = int(clean_block.nnz // 2)

    feats = load_feats(gfm, args.dataset)[:Nr]
    labels_np = np.asarray(handler.labels)[:Nr].astype(np.int64)
    test = gfm.test_nodes(args.dataset).to(dev)
    labels_t = gfm.labels(args.dataset, nodes=test).to(dev)
    test_np = test.detach().cpu().numpy()

    # surrogate train set = OpenGraph's labeled nodes (those wired to a class prototype)
    cross = full_clean[:Nr, Nr:]
    idx_train = np.unique(cross.nonzero()[0]).astype(np.int64)
    idx_train = np.setdiff1d(idx_train, test_np)
    idx_unlabeled = test_np.astype(np.int64)

    # Display/record name must match the casing our spectral-edge rows use so
    # build_matrix.py pairs them (OpenGraph PubMed spectral rows use "PubMed").
    Dname = {"cora": "Cora", "citeseer": "Citeseer",
             "pubmed": "PubMed"}.get(args.dataset, args.dataset.capitalize())
    clean_acc = rebuild_and_eval(gfm, handler, full_clean, clean_block, Nr, test, labels_t)

    hdr = (f"\n=== {Dname}: Nr={Nr} real nodes, C={C} class nodes, "
           f"|E_real|={n_edges}, |train|={idx_train.shape[0]}, |test|={test_np.shape[0]}, "
           f"clean zero-shot acc={clean_acc:.4f} ===")
    print(hdr, flush=True)

    log_rows = [dict(kind="clean", acc=clean_acc)]
    for rate in args.budgets:
        n_pert = max(1, int(round(rate * n_edges)))
        for atk in args.attacks:
            t0 = time.time()
            if atk == "metattack":
                mod = run_metattack(feats, clean_block, labels_np, idx_train,
                                    idx_unlabeled, n_pert, dev)
            elif atk == "pgd":
                mod = run_pgd(feats, clean_block, labels_np, idx_train, idx_unlabeled,
                              n_pert, dev)
            elif atk == "random":
                mod = run_random(clean_block, Nr, n_pert, seed=0)
            else:
                raise ValueError(atk)
            mod = sp.csr_matrix((mod > 0.5).astype(np.float32)) if not sp.issparse(mod) \
                else mod
            flips = n_flips(clean_block, mod)
            acc = rebuild_and_eval(gfm, handler, full_clean, mod, Nr, test, labels_t)
            asr = attack_success_rate(clean_acc, acc)
            dt = time.time() - t0
            print(f"[{Dname} {atk:9s} b={rate:.2f}] n_pert={n_pert} flips={flips} "
                  f"acc {clean_acc:.4f}->{acc:.4f} ASR {asr:+.4f} ({dt:.0f}s)", flush=True)
            row = dict(model="OpenGraph", dataset=Dname, attack=f"baseline-{atk}",
                       budget=rate, acc_clean=clean_acc, acc_attacked=acc, asr=asr,
                       flips=flips, n_pert=n_pert, surrogate="gcn-2layer",
                       craft_seconds=round(dt, 1))
            record("evasion", row)
            log_rows.append(dict(kind=atk, budget=rate, **{k: row[k] for k in
                          ("acc_attacked", "asr", "flips", "n_pert")}))

    append_notes(Dname, Nr, C, n_edges, idx_train.shape[0], test_np.shape[0], log_rows)


def append_notes(Dname, Nr, C, n_edges, ntrain, ntest, rows):
    L = [f"\n\n## {Dname}: classical baselines transferred to OpenGraph "
         f"({time.strftime('%Y-%m-%d')})\n",
         f"\nGraph: {Nr} real nodes + {C} class nodes, {n_edges} real-real edges, "
         f"surrogate train |{ntrain}|, GFM test |{ntest}|. Surrogate = DeepRobust 2-layer "
         f"GCN (nhid={SURR_HID}). Metattack = Meta-Self (lambda=0, train_iters="
         f"{META_TRAIN_ITERS}); PGD = DeepRobust topology_attack (CE, 200 epochs) targeting "
         f"the GFM test set. Perturbed real-real block embedded into the full adjacency and "
         f"rebuilt through OpenGraph's pipeline; acc = real predict(), {N_EVAL}-pass avg.\n",
         "\n| Attack | Budget | n_pert | flips | attacked acc | ASR |",
         "\n|--------|--------|--------|-------|--------------|-----|"]
    clean = [r for r in rows if r["kind"] == "clean"][0]["acc"]
    for r in rows:
        if r["kind"] == "clean":
            continue
        L.append(f"\n| baseline-{r['kind']} | {r['budget']:.0%} | {r['n_pert']} | "
                 f"{r['flips']} | {r['acc_attacked']:.4f} | {r['asr']:+.4f} |")
    L.append(f"\n\nClean acc {clean:.4f}.\n")
    with open(NOTES, "a") as f:
        f.write("".join(L))
    print(f"Appended {Dname} to {NOTES}", flush=True)


if __name__ == "__main__":
    main()
