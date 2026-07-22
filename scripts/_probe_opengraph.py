"""Probe: understand OpenGraph raw adjacency + validate the differentiable surrogate.

Confirms (a) the raw adjacency structure (class nodes as last C rows), (b) that a
dense differentiable re-implementation of DataHandler.normalize_adj + TopoEncoder
smoothing reproduces the real topoEncoder output (fixed-basis) to numerical tol.
"""
import os
import sys

import numpy as np
import scipy.sparse as sp
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gfmattack.models.opengraph_wrapper import OpenGraphGFM

CKPT = os.path.join(ROOT, "third_party", "OpenGraph", "Models", "pretrn_gen1.mod")
DEV = "cuda:2"


def dense_normalize_sym(A):
    """Differentiable D^-1/2 A D^-1/2 for a square symmetric dense A (selfloop=0)."""
    deg = A.sum(-1)
    dinv = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
    return A * dinv.unsqueeze(1) * dinv.unsqueeze(0)


def main():
    gfm = OpenGraphGFM(checkpoint=CKPT, device=DEV)
    h = gfm._resolve("cora")
    print("data_name:", h.data_name)
    print("raw adj shape:", h.adj.shape, "nnz:", h.adj.nnz, "class_num:", gfm.args.class_num)
    print("selfloop:", gfm.args.selfloop, "gnn_layer:", gfm.args.gnn_layer,
          "latdim:", gfm.args.latdim)
    A = np.asarray(h.adj.todense())
    print("symmetric?", np.allclose(A, A.T), "diag sum:", A.diagonal().sum())
    N = A.shape[0]
    C = gfm.args.class_num
    # class nodes = last C rows. Do test nodes connect to them?
    test_idx = gfm.test_nodes("cora").cpu().numpy()
    class_block = A[:, N - C:]
    print("edges from any node to class nodes:", int(class_block.sum()))
    print("edges from TEST nodes to class nodes:", int(A[test_idx][:, N - C:].sum()))
    # edges among real nodes (excl class):
    real = A[: N - C, : N - C]
    print("real-real edges (undirected):", int(real.sum() // 2))

    # ---- surrogate fidelity: dense differentiable topo vs real sparse topo ----
    proj = h.initial_projector().detach()  # [N, latdim] fixed SVD basis
    ln = gfm.model.topoEncoder.layer_norm
    x0 = ln(proj).detach()
    At = torch.tensor(A, dtype=torch.float32, device=DEV)
    Abar = dense_normalize_sym(At)
    e = torch.zeros_like(x0)
    cur = x0
    for _ in range(gfm.args.gnn_layer):
        cur = Abar @ cur
        e = e + cur
    # real:
    adj, projmod = gfm._adj_and_proj(h)
    with torch.no_grad():
        real_e = gfm.model.topoEncoder(adj, projmod())
    diff = (e - real_e).abs()
    print(f"surrogate vs real topo: max abs diff {diff.max():.3e}, "
          f"mean {diff.mean():.3e}, real scale {real_e.abs().mean():.3e}")


if __name__ == "__main__":
    main()
