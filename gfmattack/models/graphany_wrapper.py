"""GraphAny adapted behind the GFMWrapper interface (Phase 0 adapter).

Thin wrapper over the upstream GraphAny repo (third_party/GraphAny). It reuses
GraphAny's own data pipeline (LinearGNN channel solve + entropy-normalized
distance features) and its trained fusion MLP, exposing only the two seams the
attack harness needs.

Mapping to GraphAny internals (file:line in third_party/GraphAny):

- Per-channel LinearGNN logits {X,L1,L2,H1,H2 -> F@W}: computed by
  ``GraphDataset.compute_linear_gnn_logits`` (graphany/data.py:418-445, the
  ``torch.linalg.lstsq(..., driver="gelss")`` solve) and cached as
  ``GraphDataset.unmasked_pred`` (graphany/data.py:492-497). Each value is
  [n_nodes, num_class].
- Entropy-normalized distance features (this adapter's ``phi``): the pairwise
  conditional-gaussian distances between channel predictions,
  ``GraphDataset.dist`` [n_nodes, C*(C-1)=20] (graphany/data.py:501-535; same
  math as ``GraphAny.compute_dist`` model.py:31-51). This is the fixed-width,
  content-invariant relational representation fed to the attention MLP -- the
  natural alignment carrier.
- Softmax attention weights: ``attention = softmax(mlp(dist)/temp)`` [n, 3]
  (graphany/model.py:61-62), returned here by ``attention``.
- Fused per-node logits (this adapter's ``predict``):
  ``fused_y = sum(attention * y_pred)`` [n_nodes, num_class]
  (graphany/model.py:63-66), matching the eval path
  ``InductiveNodeClassification.predict`` (graphany/run.py:119-132).

CPU is required: the LinearGNN solve uses lstsq driver="gelss" (CPU-only).
"""
from __future__ import annotations

import os
import sys
from typing import Any

import torch

from .base import GFMWrapper

DEFAULT_GRAPHANY_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "GraphAny")
)


class GraphAnyGFM(GFMWrapper):
    """GraphAny (Zhao et al., ICLR 2025) behind the GFMWrapper seam.

    A ``graph`` argument is either an eval-dataset name (e.g. ``"Cora"``) or an
    already-built upstream ``GraphDataset``. Datasets are built lazily via the
    upstream pipeline and cached on the instance.
    """

    name = "graphany"
    knobs = ("edges", "features")

    def __init__(
        self,
        checkpoint: str,
        graphany_root: str = DEFAULT_GRAPHANY_ROOT,
        device: str | torch.device = "cpu",
        dataset_lookup: str = "CoraCiteInference",
        extra_overrides: tuple[str, ...] = (),
    ):
        self.graphany_root = os.path.abspath(graphany_root)
        self.device = torch.device(device)
        if self.device.type != "cpu":
            # lstsq gelss (LinearGNN solve) is CPU-only; keep the whole path on CPU.
            raise ValueError("GraphAny adapter requires device='cpu' (gelss driver).")
        os.environ.setdefault("DGLBACKEND", "pytorch")
        os.environ.setdefault("WANDB_MODE", "offline")
        if self.graphany_root not in sys.path:
            sys.path.insert(0, self.graphany_root)

        # importing utils registers the ``eval`` / ``rename_alias`` OmegaConf resolvers
        import graphany.utils  # noqa: F401
        from graphany.model import GraphAny

        self.cfg = self._build_cfg(dataset_lookup, extra_overrides)
        os.makedirs(self.cfg.dirs.data_cache, exist_ok=True)
        os.makedirs(self.cfg.dirs.data_storage, exist_ok=True)

        from omegaconf import OmegaConf

        ckpt = torch.load(checkpoint, map_location="cpu")
        # The checkpoint's own graph_any_config carries unresolved interpolations;
        # take the resolved config from the composed cfg tree instead.
        graph_any_kwargs = OmegaConf.to_container(self.cfg.graph_any, resolve=True)
        self.model = GraphAny(**graph_any_kwargs)
        # LightningModule state_dict prefixes the sub-module with "gnn_model.".
        sd = {
            k[len("gnn_model."):]: v
            for k, v in ckpt["state_dict"].items()
            if k.startswith("gnn_model.")
        }
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"state_dict mismatch: missing={missing} unexpected={unexpected}"
            )
        self.model.to(self.device).eval()
        self._ds_cache: dict[str, Any] = {}

    def _build_cfg(self, dataset_lookup: str, extra_overrides: tuple[str, ...]):
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from omegaconf import OmegaConf

        overrides = [
            f"project_root={self.graphany_root}",
            f"dataset={dataset_lookup}",
            "gpus=0",
            "preprocess_device=cpu",
            "use_wandb=false",
            "seed=0",
            *extra_overrides,
        ]
        GlobalHydra.instance().clear()
        with initialize_config_dir(
            version_base=None, config_dir=os.path.join(self.graphany_root, "configs")
        ):
            cfg = compose(config_name="main", overrides=overrides)
        OmegaConf.set_struct(cfg, False)
        return cfg

    # ---- dataset handling -------------------------------------------------
    def load_dataset(self, name: str):
        """Build (and cache) an upstream GraphDataset for eval-dataset ``name``."""
        if name not in self._ds_cache:
            from graphany.data import GraphDataset

            ds = GraphDataset(
                self.cfg,
                name,
                self.cfg.dirs.data_cache,
                self.cfg.train_batch_size,
                self.cfg.val_test_batch_size,
                self.cfg.n_hops,
                torch.device("cpu"),
            )
            ds.to(self.device)
            ds.dist = ds.dist.to(self.device)
            self._ds_cache[name] = ds
        return self._ds_cache[name]

    def _resolve(self, graph: Any):
        """Accept a dataset name or a prepared GraphDataset."""
        if isinstance(graph, str):
            return self.load_dataset(graph)
        return graph

    @staticmethod
    def _nodes(ds, nodes):
        if nodes is None:
            return torch.arange(ds.unmasked_pred["X"].shape[0])
        return nodes

    # ---- GFMWrapper seams -------------------------------------------------
    def channel_logits(self, graph: Any, nodes: torch.Tensor | None = None) -> dict:
        """Per-channel LinearGNN logits dict {channel -> [len(nodes), num_class]}."""
        ds = self._resolve(graph)
        idx = self._nodes(ds, nodes)
        return {c: p[idx] for c, p in ds.unmasked_pred.items()}

    def phi(self, graph: Any, nodes: torch.Tensor | None = None) -> torch.Tensor:
        """Alignment map: entropy-normalized channel-distance features [n, 20].

        This is the content-invariant relational representation GraphAny feeds to
        its attention MLP (graphany/data.py dist / model.py compute_dist).
        """
        ds = self._resolve(graph)
        idx = self._nodes(ds, nodes)
        return ds.dist[idx]

    def attention(self, graph: Any, nodes: torch.Tensor | None = None) -> torch.Tensor:
        """Softmax fusion weights over prediction channels [n, len(pred_channels)]."""
        dist = self.phi(graph, nodes)
        with torch.no_grad():
            att = self.model.mlp(dist)
            att = torch.softmax(att / self.model.att_temperature, dim=-1)
        return att

    def predict(self, graph: Any, nodes: torch.Tensor | None = None) -> torch.Tensor:
        """Fused zero-shot node-classification logits [n, num_class]."""
        ds = self._resolve(graph)
        idx = self._nodes(ds, nodes)
        logit_dict = {c: p[idx] for c, p in ds.unmasked_pred.items()}
        with torch.no_grad():
            fused, _ = self.model(logit_dict, dist=ds.dist[idx])
        return fused

    def alignment_subspace(
        self, graph: Any, rank: int, nodes: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Orthonormal [20, rank] basis of the distance-feature (phi) space.

        Top-``rank`` right singular vectors of the centered phi matrix -- the
        directions in GraphAny's relational representation an intervention can
        ablate. Same as the base default, restated for the GraphAny carrier.
        """
        s = self.phi(graph, nodes)
        _, _, Vh = torch.linalg.svd(s - s.mean(0, keepdim=True), full_matrices=False)
        return Vh[:rank].transpose(-1, -2)

    def labels(self, graph: Any, nodes: torch.Tensor | None = None) -> torch.Tensor:
        """Ground-truth labels for ``nodes`` (all nodes if None)."""
        ds = self._resolve(graph)
        idx = self._nodes(ds, nodes)
        return ds.label[idx]

    def test_nodes(self, graph: Any) -> torch.Tensor:
        ds = self._resolve(graph)
        return ds.test_mask.nonzero().view(-1)
