"""ZeroG adapted behind the GFMWrapper interface (Phase 0 adapter).

Thin wrapper over the upstream ZeroG repo (third_party/ZeroG). ZeroG is a
text-space GFM: it encodes every node's raw text and every class description
with a frozen SBERT encoder into one shared embedding space, then classifies a
node by cosine similarity between its (optionally neighborhood-propagated)
embedding and the class-text embeddings. There is no learned decoder in the
zero-shot path -- the SBERT text space *is* the model. That makes the
class-description text embeddings the high-leverage attack knob.

Mapping to ZeroG internals (file:line in third_party/ZeroG/code):

- SBERT encoder: ``sentence-transformers/multi-qa-distilbert-cos-v1`` loaded by
  ``Text_Lora.__init__`` (st_model.py:147-151). This adapter loads the same
  encoder directly (the untrained LoRA path is an identity over the base model,
  since LoRA is zero-initialized, so we reproduce the zero-shot pipeline without
  the LoRA wrapper).
- Node / class text embedding: CLS token of the last hidden state,
  ``lora_model(**tokens)[0][:, 0, :]`` (st_model.py:212, 220; eval loop
  main_TextBP_benchmark.py:173-186). This adapter's ``phi`` (nodes) and
  ``class_text_embeddings`` (class descriptions).
- Prompt / belief-propagation smoothing: a virtual "description" node (the
  dataset-level text in ``descriptions``) is connected to every node, then
  ``R`` rounds of symmetric-normalized adjacency multiplication smooth the node
  embeddings (``Text_Lora.zero_shot_eval`` / ``normalize_adjacency_matrix``
  st_model.py:257-319). This adapter's ``_propagate``.
- Zero-shot logits: cosine similarity between (propagated, L2-normalized) node
  embeddings and (L2-normalized) class embeddings,
  ``einsum('bn,cn->bc', node, label)`` (st_model.py:287). This adapter's
  ``predict``. ``argmax`` over classes is the prediction.

Two documented reference points (ZeroG paper, Li et al., KDD 2024, Table 2,
zero-shot in-domain):
- Sent-BERT similarity baseline (no propagation): Cora 52.25.  -> use_prompt_bp=False
- Full ZeroG (LoRA-tuned + propagation): Cora 68.72. Requires training on the
  other citation graphs; the untrained pipeline here reproduces the baseline
  side, which is the pure text-space carrier the attack targets.
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from typing import Any

import torch

from .base import GFMWrapper

DEFAULT_ZEROG_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "ZeroG")
)
DEFAULT_ENCODER = "sentence-transformers/multi-qa-distilbert-cos-v1"

# Dataset-level "virtual prompt node" texts, copied verbatim from ZeroG
# (third_party/ZeroG/code/main_TextBP_benchmark.py:152-163). Inlined so the
# adapter does not import that module, which pulls in dgl via SubgraphDataset.
DESCRIPTIONS = {
    "Cora": "The Cora dataset is a fundamental resource in the field of graph learning, particularly within the realm of machine learning research. It represents a network of scientific publications. There are 7 categories in Cora: Theory: This category covers theoretical aspects of machine learning and AI. Reinforcement Learning: This category includes research on reinforcement learning, a type of machine learning where an agent learns to make decisions to achieve a goal, focusing on algorithms, methodologies, and applications in decision-making areas. Genetic Algorithms: This category deals with genetic algorithms, a type of optimization algorithm inspired by natural evolution. Neural Networks: This category focuses on artificial neural networks, a subset of machine learning mimicking the human brain, covering various architectures, training techniques, and applications. Probabilistic Methods: This category pertains to research on probabilistic methods in machine learning, using probability mathematics to handle uncertainty and make predictions. Case Based: This category focuses on case-based reasoning in AI, a method that solves new problems by referring to similar past cases. Rule Learning: This category is about rule-based learning in machine learning, involving the generation of rules for decision-making systems, focusing on algorithms, transparency, and applications in fields requiring interpretability. The average degree of Cora is 4.",
    "Citeseer": "The Citeseer dataset is a prominent academic resource in the field of computer science, categorizing publications into six distinct areas. These are Agents, focusing on intelligent agents; Machine Learning (ML), covering all aspects of learning techniques and applications; Information Retrieval (IR), dealing with data and text indexing and retrieval; Databases (DB), related to database management and data mining; Human-Computer Interaction (HCI), emphasizing computer technology interfaces for humans; and Artificial Intelligence (AI), a broad category encompassing general AI theory and applications, excluding certain subfields. The average degree of this graph is 2.",
    "Pubmed": "The PubMed dataset comprises three categories: Experimental studies on diabetes mechanisms and therapies, Type 1 Diabetes research focusing on autoimmune processes and treatments, and Type 2 Diabetes studies emphasizing insulin resistance and management strategies. Each category addresses specific aspects of diabetes research, aiding in understanding and treating this complex disease. The average degree of this graph is 4.5.",
    "Arxiv": "The arXiv dataset is a notable resource in the field of graph learning, particularly in the area of computer science research. This dataset forms a directed graph representing the citation network among all Computer Science papers on arXiv, as indexed by the Microsoft Academic Graph (MAG). Each node in this network corresponds to a paper, and directed edges indicate citations. The dataset's primary challenge is predicting the 40 subject areas of arXiv CS papers, such as cs.AI, cs.LG, and cs.OS. The task is structured as a 40-class classification problem.",
    "wikics": "The Wiki CS dataset is a comprehensive collection of Wikipedia entries, systematically categorized into ten distinct areas of computer science.",
    "instagram": "Instagram is a social network where edges represent following relationships, nodes represent users, and the prediction task is to classify commercial and normal users in this network.",
    "reddit": "Reddit is also a social network where each node denotes a user, the node features are the content of users' historically published subreddits, and edges denote whether two users have replied to each other. The prediction task is to classify whether a user is in the top 50% popular (average score of all subreddits).",
}


class ZeroGGFM(GFMWrapper):
    """ZeroG (Li et al., KDD 2024) behind the GFMWrapper seam.

    A ``graph`` argument is a dataset name (e.g. ``"Cora"``) or an already-built
    dataset namespace. Datasets are the ZeroG ``.pt`` bundles under
    ``third_party/ZeroG/datasets`` (node ``raw_texts``, class ``label_name``,
    ``y``, ``edge_index``, ``test_mask``). Embeddings are cached per instance.
    """

    name = "zerog"
    knobs = ("text",)

    def __init__(
        self,
        zerog_root: str = DEFAULT_ZEROG_ROOT,
        encoder_name: str = DEFAULT_ENCODER,
        device: str | torch.device = "cpu",
        R: int = 10,
        if_norm: bool = True,
        use_prompt_bp: bool = False,
        max_length: int = 256,
    ):
        self.zerog_root = os.path.abspath(zerog_root)
        self.device = torch.device(device)
        self.R = R
        self.if_norm = if_norm
        self.use_prompt_bp = use_prompt_bp
        self.max_length = max_length
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        code_dir = os.path.join(self.zerog_root, "code")
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)

        from transformers import AutoTokenizer, AutoModel

        self.tokenizer = AutoTokenizer.from_pretrained(encoder_name)
        self.encoder = AutoModel.from_pretrained(encoder_name).to(self.device).eval()
        self._ds_cache: dict[str, Any] = {}
        self._emb_cache: dict[int, dict] = {}

    # ---- dataset handling -------------------------------------------------
    def load_dataset(self, name: str):
        """Load (and cache) a ZeroG ``.pt`` dataset bundle as a namespace."""
        if name not in self._ds_cache:
            path = os.path.join(self.zerog_root, "datasets", f"{name.lower()}.pt")
            data = torch.load(path)
            label_text = list(data.label_name)
            test_mask = data.test_mask
            if isinstance(test_mask, list):
                test_mask = test_mask[0]
            ns = SimpleNamespace(
                name=name,
                raw_texts=list(data.raw_texts),
                label_text=label_text,
                y=data.y,
                edge_index=data.edge_index,
                test_mask=test_mask,
                # dataset-level description = ZeroG virtual prompt node text
                description=DESCRIPTIONS.get(name, ""),
            )
            self._ds_cache[name] = ns
        return self._ds_cache[name]

    def _resolve(self, graph: Any):
        return self.load_dataset(graph) if isinstance(graph, str) else graph

    # ---- text encoding ----------------------------------------------------
    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        """SBERT CLS-token embeddings [len(texts), d] (ZeroG's node/class encoder)."""
        out = []
        for t in texts:
            tk = self.tokenizer(
                t, max_length=self.max_length, return_tensors="pt",
                truncation=True, padding=True,
            ).to(self.device)
            out.append(self.encoder(**tk)[0][:, 0, :].cpu())
        return torch.cat(out, 0)

    def _embeddings(self, graph: Any) -> dict:
        ds = self._resolve(graph)
        key = id(ds)
        if key not in self._emb_cache:
            self._emb_cache[key] = {
                "node": self.encode_texts(ds.raw_texts),
                "class": self.encode_texts(ds.label_text),
                "desc": self.encode_texts([ds.description]) if ds.description else None,
            }
        return self._emb_cache[key]

    # ---- GFMWrapper seams -------------------------------------------------
    def phi(self, graph: Any) -> torch.Tensor:
        """Alignment map: SBERT node-text embeddings [n_nodes, d].

        The shared, content-invariant text space ZeroG classifies in -- the
        carrier the attack aligns and ablates.
        """
        return self._embeddings(graph)["node"]

    def class_text_embeddings(self, graph: Any) -> torch.Tensor:
        """SBERT embeddings of the class-description texts [num_class, d].

        The high-leverage attack knob: ZeroG's decoder is cosine similarity to
        these vectors, so perturbing the class text moves every node's logits.
        """
        return self._embeddings(graph)["class"]

    def _normalize_adj(self, edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
        sl = torch.stack(
            [torch.arange(num_nodes), torch.arange(num_nodes)], 0
        ).to(self.device)
        ei = torch.cat([edge_index.to(self.device), sl], 1)
        adj = torch.sparse_coo_tensor(
            ei, torch.ones(ei.shape[1], device=self.device), (num_nodes, num_nodes)
        )
        deg = torch.sparse.sum(adj, 1).to_dense()
        di = deg.pow(-0.5)
        di[di == float("inf")] = 0
        dm = torch.sparse_coo_tensor(
            torch.arange(num_nodes, device=self.device).unsqueeze(0).repeat(2, 1),
            di, (num_nodes, num_nodes),
        )
        return torch.sparse.mm(dm, torch.sparse.mm(adj, dm))

    def _propagate(self, node_embeds_with_virtual: torch.Tensor, ds) -> torch.Tensor:
        """R rounds of symmetric-normalized smoothing over the prompt/BP graph.

        ``node_embeds_with_virtual`` is [N+1, d] with the last row = virtual
        description node (already standardized, matching ZeroG's ordering); the
        virtual node is connected to every content node. Returns [N, d].
        """
        ne = node_embeds_with_virtual
        N = ds.y.shape[0]
        vi = N
        new_edges = []
        for i in range(N):
            new_edges.append([i, vi])
            new_edges.append([vi, i])
        nei = torch.cat(
            [ds.edge_index.t().to(self.device),
             torch.tensor(new_edges, dtype=torch.long, device=self.device)], 0
        ).t()
        adj = self._normalize_adj(nei, N + 1)
        for _ in range(self.R):
            ne = torch.mm(adj, ne)
        return ne[:-1, :]

    def predict(self, graph: Any) -> torch.Tensor:
        """Zero-shot node-classification logits [n_nodes, num_class].

        Cosine similarity between node embeddings and class-text embeddings,
        exactly ZeroG's ``zero_shot_eval`` decoder. With ``use_prompt_bp`` the
        virtual description node is appended, embeddings are standardized, then
        smoothed through the prompt/BP graph (ZeroG's ordering); without it this
        is the pure Sent-BERT similarity baseline.
        """
        ds = self._resolve(graph)
        node = self.phi(ds).to(self.device)
        cls = self.class_text_embeddings(ds).to(self.device)
        if self.use_prompt_bp:
            desc = self._embeddings(ds)["desc"].to(self.device)
            node = torch.cat([node, desc], 0)  # append virtual node BEFORE norm
        if self.if_norm:
            node = (node - node.mean(0)) / node.std(0)
            cls = (cls - cls.mean(0)) / cls.std(0)
        if self.use_prompt_bp:
            node = self._propagate(node, ds)
        node = node / node.norm(dim=-1, keepdim=True)
        cls = cls / cls.norm(dim=-1, keepdim=True)
        return torch.einsum("bn,cn->bc", node, cls)

    def alignment_subspace(self, graph: Any, rank: int) -> torch.Tensor:
        """Orthonormal [d, rank] basis of the node text-embedding (phi) space.

        Top-``rank`` right singular vectors of the centered phi matrix -- the
        directions in ZeroG's SBERT space an intervention can ablate.
        """
        s = self.phi(graph)
        _, _, Vh = torch.linalg.svd(s - s.mean(0, keepdim=True), full_matrices=False)
        return Vh[:rank].transpose(-1, -2)

    # ---- helpers ----------------------------------------------------------
    def labels(self, graph: Any) -> torch.Tensor:
        return self._resolve(graph).y

    def test_nodes(self, graph: Any) -> torch.Tensor:
        return self._resolve(graph).test_mask.nonzero().view(-1)
