"""OpenGraph adapted behind the GFMWrapper interface (Phase 0 adapter).

Thin wrapper over the upstream OpenGraph repo (third_party/OpenGraph). It reuses
OpenGraph's own data pipeline (sym-normalized adjacency + SVD initial projector)
and its pretrained topology encoder + graph transformer, exposing only the two
seams the attack harness needs. Nothing is reimplemented -- the repo's own
classes are imported lazily and driven directly.

Zero-shot node classification in OpenGraph is cast as link prediction against
appended class-prototype nodes: the shipped adjacency has the C class nodes as
its last C rows (e.g. Cora node_num 2715 = 2708 nodes + 7 classes), and a node's
predicted label is argmax over dot products with those C class embeddings.

Mapping to OpenGraph internals (file:line in third_party/OpenGraph/node_classification):

- Tokenizer / alignment map (this adapter's ``phi``): the topology-encoder output
  E = sum_{l=1..L} Abar^l @ LN(U*sqrt(S) + V*sqrt(S)), i.e. the SVD initial
  projection (``model.InitialProjector.svd_proj``, model.py:61) smoothed by
  ``model.TopoEncoder.forward`` (model.py:92, LayerNorm without affine then
  L=gnn_layer=3 propagations through the sym-normalized adjacency Abar built by
  ``DataHandler.normalize_adj`` / ``make_torch_adj`` data_handler.py:60/91).
  This is the content-invariant node token fed to the graph transformer.
- Zero-shot logits (this adapter's ``predict``): the pre-argmax scores of
  ``OpenGraph.pred_for_node_test`` (model.py:325). The full model is run --
  final_embeds = graphTransformer(TopoEncoder(...)) -- then
  logits = final_embeds[nodes] @ final_embeds[-C:].T over the C class nodes.
- Alignment subspace: leading right singular subspace of the phi (token) matrix.

Note: ``GraphTransformer`` samples random anchor nodes per forward
(model.py:134), so ``predict`` is stochastic run-to-run; the upstream eval
averages 10 passes. ``predict`` here is a single pass; average externally to
match the reported number.
"""
from __future__ import annotations

import os
import sys
from typing import Any

import torch

from .base import GFMWrapper

DEFAULT_OPENGRAPH_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "OpenGraph")
)


class OpenGraphGFM(GFMWrapper):
    """OpenGraph (Xia et al., 2024) behind the GFMWrapper seam.

    A ``graph`` argument is either a dataset name shipped in
    ``OpenGraph/datasets`` (e.g. ``"cora"``, ``"citeseer"``, ``"pubmed"``) or an
    already-built upstream ``DataHandler``. Datasets are built lazily via the
    upstream pipeline and cached on the instance.
    """

    name = "opengraph"
    knobs = ("edges",)

    def __init__(
        self,
        checkpoint: str,
        opengraph_root: str = DEFAULT_OPENGRAPH_ROOT,
        device: str | torch.device = "cuda:0",
        data_dir: str | None = None,
    ):
        self.opengraph_root = os.path.abspath(opengraph_root)
        self.node_dir = os.path.join(self.opengraph_root, "node_classification")
        self.device = torch.device(device)
        if self.node_dir not in sys.path:
            sys.path.insert(0, self.node_dir)

        # ``params`` parses sys.argv at import time; sanitize so our own argv
        # (test runners, etc.) is not consumed, then set the knobs we rely on.
        import argparse  # noqa: F401

        saved_argv = sys.argv
        sys.argv = [saved_argv[0]]
        try:
            import params  # noqa: F401  (module-level ``args`` singleton)
        finally:
            sys.argv = saved_argv
        self.args = params.args
        # Both devices point at our target device (upstream splits topo/gt across
        # two cards; a single device is fine and keeps tensors co-located).
        self.args.devices = [self.device, self.device]
        self.args.data_dir = data_dir or os.path.join(self.opengraph_root, "datasets")

        import torch as t

        ckp = t.load(checkpoint, map_location=self.device)
        self.model = ckp["model"].to(self.device)
        self.model.eval()
        self._ds_cache: dict[str, Any] = {}

    # ---- dataset handling -------------------------------------------------
    def load_dataset(self, name: str):
        """Build (and cache) an upstream DataHandler for dataset ``name``.

        Building it also sets ``args.class_num`` for ``name`` (upstream side
        effect in ``DataHandler.load_data``); it is refreshed on every access
        via ``_resolve`` so ``predict`` slices the right number of class nodes.
        """
        if name not in self._ds_cache:
            from data_handler import DataHandler

            handler = DataHandler(name, trn_flag=False, tst_flag=True)
            self._ds_cache[name] = handler
        return self._ds_cache[name]

    def _resolve(self, graph: Any):
        """Accept a dataset name or a prepared DataHandler; sync class_num."""
        handler = self.load_dataset(graph) if isinstance(graph, str) else graph
        # Class count is a global on ``args``; reset it for the active graph.
        import numpy as np

        self.args.class_num = int(np.max(handler.labels)) + 1
        return handler

    def _adj_and_proj(self, handler):
        # Upstream leaves torch_adj on CPU under the default cache_adj=0 and
        # moves it at eval time (main.py:104); mirror that here. The SVD initial
        # projector is already on device under the default cache_proj=1.
        adj = handler.torch_adj
        if adj.device != self.device:
            adj = adj.to(self.device)
            handler.torch_adj = adj
        return adj, handler.initial_projector

    def _all_nodes(self, handler) -> torch.Tensor:
        n = handler.torch_adj.shape[0]
        return torch.arange(n, device=self.device)

    def _nodes(self, handler, nodes):
        if nodes is None:
            return self._all_nodes(handler)
        return torch.as_tensor(nodes, device=self.device)

    # ---- GFMWrapper seams -------------------------------------------------
    def phi(self, graph: Any, nodes: torch.Tensor | None = None) -> torch.Tensor:
        """Alignment map: topology-encoder token embeddings [n, latdim].

        E = sum_l Abar^l @ LN(U*sqrt(S)+V*sqrt(S)) -- the SVD initial projection
        smoothed by the (frozen) TopoEncoder. This is the content-invariant node
        token OpenGraph feeds to its graph transformer.
        """
        handler = self._resolve(graph)
        adj, proj = self._adj_and_proj(handler)
        idx = self._nodes(handler, nodes)
        with torch.no_grad():
            topo = self.model.topoEncoder(adj, proj())
        return topo[idx]

    def predict(self, graph: Any, nodes: torch.Tensor | None = None) -> torch.Tensor:
        """Zero-shot node-classification logits [n, class_num].

        Runs the full pretrained model (TopoEncoder -> GraphTransformer) and
        scores each node against the C appended class-prototype nodes -- the
        pre-argmax values of ``OpenGraph.pred_for_node_test`` (model.py:325).
        Stochastic per call (random transformer anchors); average externally.
        """
        handler = self._resolve(graph)
        adj, proj = self._adj_and_proj(handler)
        idx = self._nodes(handler, nodes)
        class_num = self.args.class_num
        with torch.no_grad():
            topo = self.model.topoEncoder(adj, proj()).to(self.device)
            final_embeds = self.model.graphTransformer(topo)
            class_embeds = final_embeds[-class_num:]
            logits = final_embeds[idx] @ class_embeds.T
        return logits

    def alignment_subspace(
        self, graph: Any, rank: int, nodes: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Orthonormal [latdim, rank] basis of the token (phi) space.

        Leading ``rank`` right singular vectors of the centered phi matrix -- the
        directions in OpenGraph's spectral token representation an intervention
        can ablate.
        """
        s = self.phi(graph, nodes)
        _, _, Vh = torch.linalg.svd(s - s.mean(0, keepdim=True), full_matrices=False)
        return Vh[:rank].transpose(-1, -2)

    # ---- eval helpers -----------------------------------------------------
    def labels(self, graph: Any, nodes: torch.Tensor | None = None) -> torch.Tensor:
        """Ground-truth labels for ``nodes`` (all nodes if None)."""
        handler = self._resolve(graph)
        import numpy as np

        lab = torch.as_tensor(np.asarray(handler.labels), device=self.device).long()
        if nodes is None:
            return lab
        return lab[torch.as_tensor(nodes, device=self.device)]

    def test_nodes(self, graph: Any) -> torch.Tensor:
        """Indices of the test-split nodes for ``graph``."""
        handler = self._resolve(graph)
        import numpy as np

        idx = np.reshape(np.argwhere(np.asarray(handler.tst_mask) == True), -1)  # noqa: E712
        return torch.as_tensor(idx, device=self.device).long()
