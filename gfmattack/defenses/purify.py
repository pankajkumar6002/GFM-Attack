"""Off-the-shelf preprocessing defenses on the adjacency.

Two standard graph-attack defenses applied BEFORE the model reads the graph, so
they are model-agnostic and need no retraining:

  * ``gcn_svd_purify`` -- GCN-SVD low-rank purification (Entezari et al., WSDM 2020).
    Truncate the adjacency to its top-r singular components and reconstruct. The
    premise is that adversarial edge flips concentrate in the high-rank tail of the
    adjacency spectrum, so a low-rank projection removes them. Note that on a
    spectral GFM this is an on-carrier test: the model's own tokenizer is an SVD of
    the same adjacency, so the defense either removes the attack (it lived in the
    tail) or preserves it (it lived in the kept leading subspace).

  * ``gnn_jaccard_purify`` -- GNN-Jaccard (Wu et al., IJCAI 2019). Drop edges whose
    endpoints have Jaccard/cosine feature similarity below a threshold. Requires node
    features; a structure-only tokenizer (OpenGraph/AnyGraph node path) does not read
    them, so this is only applicable where features exist.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds


def gcn_svd_purify(A: np.ndarray, rank: int, threshold: float = 0.01) -> sp.coo_matrix:
    """Low-rank (top-``rank``) SVD reconstruction of a dense adjacency.

    A: [N, N] dense float adjacency (symmetric, 0/1 or weighted).
    Returns a scipy COO of the reconstructed adjacency, negatives clamped to 0 and
    entries below ``threshold`` dropped (keeps it sparse; standard GCN-SVD keeps the
    dense weighted reconstruction, we threshold only to feed a sparse pipeline).
    """
    A = np.asarray(A, dtype=np.float32)
    n = A.shape[0]
    r = int(min(rank, n - 1))
    # top-r truncated SVD via scipy (efficient, avoids full dense N x N SVD).
    U, S, Vt = svds(A.astype(np.float64), k=r)
    # svds returns ascending singular values; order does not matter for reconstruction.
    A_r = (U * S) @ Vt
    A_r = np.asarray(A_r, dtype=np.float32)
    A_r[A_r < threshold] = 0.0
    return sp.coo_matrix(A_r)


def gnn_jaccard_purify(A: sp.spmatrix, X: np.ndarray, threshold: float = 0.0) -> sp.coo_matrix:
    """Drop edges between nodes with feature (Jaccard for binary, cosine else) similarity
    at or below ``threshold``. Requires node features X [N, F]."""
    A = sp.coo_matrix(A)
    X = np.asarray(X, dtype=np.float32)
    binary = np.array_equal(X, X.astype(bool).astype(np.float32))
    keep_row, keep_col, keep_data = [], [], []
    for i, j, d in zip(A.row, A.col, A.data):
        if i == j:
            keep_row.append(i); keep_col.append(j); keep_data.append(d); continue
        xi, xj = X[i], X[j]
        if binary:
            inter = float(np.logical_and(xi, xj).sum())
            union = float(np.logical_or(xi, xj).sum())
            sim = inter / union if union > 0 else 0.0
        else:
            denom = (np.linalg.norm(xi) * np.linalg.norm(xj))
            sim = float(xi @ xj) / denom if denom > 0 else 0.0
        if sim > threshold:
            keep_row.append(i); keep_col.append(j); keep_data.append(d)
    return sp.coo_matrix((keep_data, (keep_row, keep_col)), shape=A.shape)
