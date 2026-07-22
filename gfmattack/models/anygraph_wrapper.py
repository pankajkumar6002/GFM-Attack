"""AnyGraph adapted behind the GFMWrapper interface (Phase 0 adapter).

Thin wrapper over the upstream AnyGraph repo (third_party/AnyGraph). It reuses
AnyGraph's own data pipeline (joint adjacency-SVD + feature-SVD projectors passed
through the topology encoder) and its pretrained Mixture-of-Experts, exposing only
the seams the attack harness needs. Nothing is reimplemented; the repo's classes
are imported lazily and driven directly.

AnyGraph does zero-shot link prediction: for a target dataset it (1) builds a
content-invariant node token by summing an adjacency-SVD projection and a
feature-SVD projection and smoothing them through a frozen TopoEncoder, then
(2) routes the dataset to one of 8 experts by a lightweight link-prediction score
and predicts links with that single assigned expert.

Mapping to AnyGraph internals (file:line in third_party/AnyGraph):

- Tokenizer / alignment map (this adapter's ``phi``): ``DataHandler.projectors``
  (data_handler.py:207 make_projectors) = TopoEncoder(trn_input_adj,
  Adj_Projector(asym_adj) + Feat_Projector(feats)). Adj_Projector.svd_proj
  (model.py:146) is the U*sqrt(S)(+/||)V*sqrt(S) adjacency SVD (same form as
  OpenGraph); Feat_Projector.svd_proj (model.py:116) is the feature-matrix SVD
  with flipped dims; TopoEncoder (model.py:33) applies LayerNorm then
  sum_{l=1..gnn_layer} Abar^l. Shape [node_num, latdim=512].
- Expert routing: ``AnyGraph.assign_experts`` (model.py:283) scores each expert
  with ``Expert.attempt`` (model.py:251, sigmoid link-pred margin on sampled
  edges) plus frequency recalibration, argmax -> ``self.assignment``;
  ``summon`` (model.py:314) returns the chosen expert.
- Zero-shot link scores (this adapter's ``predict``): the assigned expert's node
  embeddings ``Expert.forward`` (model.py:178) scored source-vs-candidate with
  training edges masked out -- the same computation as ``Expert.pred_for_test``
  (model.py:224) that the upstream eval loop uses.
- Alignment subspace: leading right singular subspace of the phi (token) matrix.

Note: ``make_projectors`` re-runs randomized ``svd_lowrank`` per call and the
router samples edges, so both phi and the assignment are mildly stochastic;
upstream averages 5 passes.
"""
from __future__ import annotations

import os
import sys
from typing import Any

import torch

from .base import GFMWrapper

DEFAULT_ANYGRAPH_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "AnyGraph")
)
DEFAULT_DATA_DIR = os.path.join(
    DEFAULT_ANYGRAPH_ROOT, "datasets", "zero-shot datasets"
)


class AnyGraphGFM(GFMWrapper):
    """AnyGraph (Xia & Huang, 2024) behind the GFMWrapper seam.

    A ``graph`` argument is either a dataset name shipped in the AnyGraph
    zero-shot datasets (e.g. ``"citeseer"``, ``"cora"``) or an already-built
    upstream ``DataHandler``. Datasets are built lazily and cached; the assigned
    expert is resolved lazily per dataset and cached too.
    """

    name = "anygraph"
    knobs = ("edges", "features")

    def __init__(
        self,
        checkpoint: str,
        anygraph_root: str = DEFAULT_ANYGRAPH_ROOT,
        device: str | torch.device = "cuda:0",
        data_dir: str = DEFAULT_DATA_DIR,
    ):
        self.anygraph_root = os.path.abspath(anygraph_root)
        self.device = torch.device(device)
        os.environ["ANYGRAPH_DATA_DIR"] = data_dir
        if self.anygraph_root not in sys.path:
            sys.path.insert(0, self.anygraph_root)

        # ``params`` parses sys.argv at import; sanitize so our argv is untouched.
        saved_argv = sys.argv
        sys.argv = [saved_argv[0]]
        try:
            import params  # noqa: F401
        finally:
            sys.argv = saved_argv
        self.args = params.args
        self.args.devices = [self.device, self.device]

        import torch as t

        ckp = t.load(checkpoint, map_location=self.device)
        self.model = ckp["model"]
        self.model.eval()
        self._ds_cache: dict[str, Any] = {}
        self._expert_cache: dict[str, Any] = {}

    # ---- dataset handling -------------------------------------------------
    def load_dataset(self, name: str):
        """Build (and cache) an upstream DataHandler for dataset ``name``."""
        if name not in self._ds_cache:
            from data_handler import DataHandler

            self._ds_cache[name] = DataHandler(name)
        return self._ds_cache[name]

    def _resolve(self, graph: Any):
        if isinstance(graph, str):
            return graph, self.load_dataset(graph)
        # An already-built handler; key it by its data_name.
        return getattr(graph, "data_name", id(graph)), graph

    def assigned_expert(self, graph: Any):
        """Resolve (and cache) the MoE expert the router assigns to ``graph``."""
        key, handler = self._resolve(graph)
        if key not in self._expert_cache:
            with torch.no_grad():
                self.model.assign_experts([handler], reca=False, log_assignment=False)
                self._expert_cache[key] = (self.model.summon(0), int(self.model.assignment[0]))
        return self._expert_cache[key]

    # ---- GFMWrapper seams -------------------------------------------------
    def phi(self, graph: Any, nodes: torch.Tensor | None = None) -> torch.Tensor:
        """Alignment map: joint adj+feat SVD tokens through TopoEncoder [n, latdim].

        This is ``DataHandler.projectors`` -- the content-invariant node token
        AnyGraph feeds to its experts.
        """
        _, handler = self._resolve(graph)
        proj = handler.projectors.to(self.device)
        if nodes is None:
            return proj
        return proj[torch.as_tensor(nodes, device=self.device)]

    def predict(self, graph: Any, nodes: torch.Tensor | None = None) -> torch.Tensor:
        """Zero-shot link scores from the assigned expert [len(nodes), cand_size].

        Runs the routed expert over the tokens to get node embeddings, then scores
        each source node against every candidate node with training edges masked
        (-1e8), matching ``Expert.pred_for_test`` (model.py:224). Candidates are
        the last ``cand_size`` nodes (= all nodes for a square graph).
        """
        _, handler = self._resolve(graph)
        expert, _ = self.assigned_expert(graph)
        src = self.test_nodes(graph) if nodes is None else torch.as_tensor(
            nodes, device=self.device
        )
        csrmat = handler.tst_loader.dataset.csrmat
        cand_size = csrmat.shape[1]
        with torch.no_grad():
            final = expert.forward(handler.projectors.to(self.device))
            src_embeds = final[src]
            cand_embeds = final[-cand_size:]
            scores = src_embeds @ cand_embeds.T
            # mask training edges of the source nodes (as pred_for_test does)
            import numpy as np

            sub = csrmat[src.cpu().numpy()].tocoo()
            r = torch.as_tensor(sub.row, device=self.device).long()
            c = torch.as_tensor(sub.col, device=self.device).long()
            scores[r, c] = -1e8
        return scores

    def alignment_subspace(
        self, graph: Any, rank: int, nodes: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Orthonormal [latdim, rank] basis of the token (phi) space."""
        s = self.phi(graph, nodes)
        _, _, Vh = torch.linalg.svd(s - s.mean(0, keepdim=True), full_matrices=False)
        return Vh[:rank].transpose(-1, -2)

    # ---- eval helpers -----------------------------------------------------
    def test_nodes(self, graph: Any) -> torch.Tensor:
        """Source nodes that have held-out test edges."""
        _, handler = self._resolve(graph)
        import numpy as np

        nodes = np.asarray(handler.tst_loader.dataset.tst_nodes)
        return torch.as_tensor(nodes, device=self.device).long()

    def test_targets(self, graph: Any) -> list:
        """Per-node list of ground-truth positive candidate indices."""
        _, handler = self._resolve(graph)
        return handler.tst_loader.dataset.tstLocs
