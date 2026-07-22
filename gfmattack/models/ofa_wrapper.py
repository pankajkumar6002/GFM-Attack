"""OFA (One-For-All) adapted behind the GFMWrapper interface (Phase 0 adapter).

Thin wrapper over the upstream OFA repo (third_party/OneForAll). OFA represents
every graph as a text-attributed graph: node text, edge text, and *class* text
are all embedded by one frozen LLM text encoder into a single shared space, and
tasks are recast as a prompt graph whose class nodes carry the class-text
embeddings. This adapter exposes that shared text-embedding space (the attack
carrier) and the class-node text embeddings (the high-leverage knob).

Mapping to OFA internals (file:line in third_party/OneForAll):

- Text encoder: OFA's default ``llm_name="ST"`` is
  ``sentence-transformers/multi-qa-distilbert-cos-v1`` (models/model.py:290-293,
  LLM_DIM_DICT). Pooling is mean-pool + L2-normalize (model.py:313-315,
  ``LLMModel.pooling``). This adapter reproduces exactly that encode path
  (mean-pool over the last hidden state, then L2-normalize), so ``phi`` lands in
  OFA's frozen text-embedding space without importing model.py (which hard-imports
  bitsandbytes).
- Node / class texts: built with OFA's own templates and data
  (data/single_graph/<name>/gen_data.py:43-50). Node text =
  ``"feature node. paper title and abstract: " + raw_text``; class-node text =
  ``"prompt node. literature category and description: " + name + "." + desc``
  where ``desc`` comes from ``categories.csv``.
- phi = frozen text-embedding tensor of the feature (content) nodes, [n, d].
- class_node_text_embeddings = frozen text-embedding tensor of the class nodes,
  [num_class, d] -- what OFA attaches to the class nodes of the prompt graph.
- predict = zero-shot class-node logits by cosine similarity in the text space
  (node vs class node). NOTE: this is the *text-space* zero-shot decoder. OFA's
  full model additionally trains an RGCN over the prompt graph
  (models/model.py PyGRGCNEdge / BinGraphModel); reproducing OFA's *trained*
  zero-shot accuracy requires that checkpoint (none is released) plus the full
  cross-domain training pipeline. See third_party/OFA_REPRO.md (blocker).

The default 'ST' encoder is deliberately the smallest OFA option (same SBERT as
ZeroG); the e5 / Llama encoders are avoided to bound downloads.
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F

from .base import GFMWrapper

DEFAULT_OFA_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "OneForAll")
)
DEFAULT_ENCODER = "sentence-transformers/multi-qa-distilbert-cos-v1"

# OFA per-dataset text templates (data/single_graph/<name>/gen_data.py). Cora is
# the wired dataset; add entries here to extend to arxiv/pubmed/wikics.
NODE_TEMPLATES = {
    "Cora": "feature node. paper title and abstract: {}",
    "Pubmed": "feature node. paper title and abstract: {}",
    "arxiv": "feature node. paper title and abstract: {}",
}
CLASS_TEMPLATES = {
    "Cora": "prompt node. literature category and description: {name}.{desc}",
    "Pubmed": "prompt node. literature category and description: {name}.{desc}",
    "arxiv": "prompt node. literature category and description: {name}.{desc}",
}


class OFAGFM(GFMWrapper):
    """One-For-All (Liu et al., ICLR 2024) behind the GFMWrapper seam.

    ``graph`` is a dataset name (e.g. ``"Cora"``) or a prepared namespace. Data is
    loaded from OFA's own ``data/single_graph/<name>/`` bundle (node ``raw_texts``,
    ``label_names``, ``y``, ``test_masks``, plus ``categories.csv`` for the class
    descriptions). Embeddings are cached per instance.
    """

    name = "ofa"
    knobs = ("text", "edges")

    def __init__(
        self,
        ofa_root: str = DEFAULT_OFA_ROOT,
        encoder_name: str = DEFAULT_ENCODER,
        device: str | torch.device = "cpu",
        max_length: int = 500,
    ):
        self.ofa_root = os.path.abspath(ofa_root)
        self.device = torch.device(device)
        self.max_length = max_length
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        if self.ofa_root not in sys.path:
            sys.path.insert(0, self.ofa_root)

        from transformers import AutoTokenizer, AutoModel

        self.tokenizer = AutoTokenizer.from_pretrained(encoder_name)
        self.encoder = AutoModel.from_pretrained(encoder_name).to(self.device).eval()
        self._ds_cache: dict[str, Any] = {}
        self._emb_cache: dict[int, dict] = {}

    # ---- dataset handling -------------------------------------------------
    def load_dataset(self, name: str):
        """Load (and cache) OFA's text-attributed graph for ``name``."""
        if name not in self._ds_cache:
            import pandas as pd

            base = os.path.join(self.ofa_root, "data", "single_graph", name)
            data = torch.load(os.path.join(base, f"{name.lower()}.pt"))
            label_names = list(data.label_names)

            cat_path = os.path.join(base, "categories.csv")
            node_tpl = NODE_TEMPLATES.get(name, "{}")
            cls_tpl = CLASS_TEMPLATES.get(name, "{name}.{desc}")
            node_text = [node_tpl.format(t) for t in data.raw_texts]

            # OFA ships two category formats: a 2-column (name,desc) CSV with header
            # (e.g. Cora), and one full description per line read as ``read().split("\n")``
            # in label order (e.g. Pubmed, whose descriptions contain commas). Try the
            # 2-column parse first, fall back to the line format faithfully to gen_data.py.
            ordered, two_col = [], True
            try:
                cat = pd.read_csv(cat_path, sep=",").values
                for label in label_names:
                    matches = cat[cat[:, 0] == label]
                    if len(matches) == 0:
                        two_col = False
                        break
                    ordered.append((label, matches[0, 1]))
            except Exception:
                two_col = False
            if two_col:
                class_text = [cls_tpl.format(name=lab, desc=d) for lab, d in ordered]
            else:
                lines = [ln for ln in open(cat_path).read().split("\n") if ln.strip()]
                assert len(lines) == len(label_names), (name, len(lines), len(label_names))
                prefix = cls_tpl.split("{name}")[0] if "{name}" in cls_tpl else ""
                class_text = [prefix + ln for ln in lines]
            test_mask = data.test_masks
            if isinstance(test_mask, list):
                test_mask = test_mask[0]

            ns = SimpleNamespace(
                name=name,
                node_text=node_text,
                class_text=class_text,
                label_names=label_names,
                y=data.y,
                edge_index=data.edge_index,
                test_mask=test_mask,
            )
            self._ds_cache[name] = ns
        return self._ds_cache[name]

    def _resolve(self, graph: Any):
        return self.load_dataset(graph) if isinstance(graph, str) else graph

    # ---- text encoding (OFA LLMModel.pooling: mean-pool + L2-normalize) ----
    @staticmethod
    def _mean_pool(out: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).float()
        return (out * m).sum(1) / m.sum(1).clamp(min=1e-9)

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        """OFA frozen text embeddings [len(texts), d] (mean-pool + L2-normalize)."""
        out = []
        for t in texts:
            tk = self.tokenizer(
                t, return_tensors="pt", padding="longest",
                truncation=True, max_length=self.max_length,
            ).to(self.device)
            hs = self.encoder(**tk, output_hidden_states=True, return_dict=True)[
                "hidden_states"
            ][-1]
            emb = F.normalize(self._mean_pool(hs, tk["attention_mask"]), p=2, dim=1)
            out.append(emb.cpu())
        return torch.cat(out, 0)

    def _embeddings(self, graph: Any) -> dict:
        ds = self._resolve(graph)
        key = id(ds)
        if key not in self._emb_cache:
            self._emb_cache[key] = {
                "node": self.encode_texts(ds.node_text),
                "class": self.encode_texts(ds.class_text),
            }
        return self._emb_cache[key]

    # ---- GFMWrapper seams -------------------------------------------------
    def phi(self, graph: Any) -> torch.Tensor:
        """Alignment map: frozen text embeddings of the feature nodes [n_nodes, d].

        OFA's unified text-embedding space -- the carrier the attack aligns and
        ablates (nodes, edges, and class nodes all live here).
        """
        return self._embeddings(graph)["node"]

    def class_node_text_embeddings(self, graph: Any) -> torch.Tensor:
        """Frozen text embeddings of the class nodes [num_class, d].

        The high-leverage attack knob: OFA hangs these on the prompt graph's
        class nodes and reads out per-class logits against them, so perturbing
        the class-description text moves the whole task.
        """
        return self._embeddings(graph)["class"]

    def predict(self, graph: Any) -> torch.Tensor:
        """Zero-shot class-node logits [n_nodes, num_class] (text-space decoder).

        Cosine similarity between node and class-node embeddings in OFA's frozen
        text space. This is the text-space zero-shot readout; OFA's *trained*
        prompt-graph RGCN readout needs a checkpoint (see OFA_REPRO.md).
        """
        emb = self._embeddings(graph)
        node = emb["node"].to(self.device)   # already L2-normalized
        cls = emb["class"].to(self.device)
        return node @ cls.t()

    def alignment_subspace(self, graph: Any, rank: int) -> torch.Tensor:
        """Orthonormal [d, rank] basis of the node text-embedding (phi) space."""
        s = self.phi(graph)
        _, _, Vh = torch.linalg.svd(s - s.mean(0, keepdim=True), full_matrices=False)
        return Vh[:rank].transpose(-1, -2)

    # ---- helpers ----------------------------------------------------------
    def labels(self, graph: Any) -> torch.Tensor:
        return self._resolve(graph).y

    def test_nodes(self, graph: Any) -> torch.Tensor:
        return self._resolve(graph).test_mask.nonzero().view(-1)
