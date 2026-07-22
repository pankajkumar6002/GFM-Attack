"""GFT (Wang et al., NeurIPS 2024) behind the GFMWrapper interface (Phase 0).

Thin adapter over the upstream GFT repo (third_party/GFT). GFT learns a discrete
vector-quantized "computation-tree vocabulary": a SAGE encoder phi maps each node
to a continuous embedding z, then a vector quantizer assigns z to its nearest
codebook entry j = argmin_j ||z - c_j|| (cosine variant: argmax cosine similarity).
The discrete token assignment j is what our codebook-flip attack targets; z is the
continuous carrier the alignment subspace is built from.

Mapping to GFT internals (file:line under third_party/GFT/GFT):

- Continuous carrier z (this adapter's ``phi``): the pre-quantization encoder
  output ``Encoder.encode`` (model/encoder.py:146). SAGE message passing over
  node_text_feat, [N, hidden_dim=768].
- Discrete codebook assignment j (this adapter's ``codebook_tokens``): the VQ
  argmin. ``VectorQuantize.forward`` (model/vq.py:849) -> ``CosineSimCodebook.forward``
  (model/vq.py:623): ``dist = einsum(flatten, embed)`` cosine sims (vq.py:650),
  ``embed_ind = gumbel_sample(dist).argmax`` (vq.py:652, via gumbel_sample vq.py:79).
  At eval (training=False, temp default) this is a pure argmax = nearest code.
  GFT uses ``use_cosine_sim=True`` (finetune.py:128), heads=4 separate codebooks.
- Classification logits (this adapter's ``predict``): the standard-setting fusion of
  a prototype classifier and a linear classifier over the quantized codes, matching
  ``task/node.py:eval_node`` (node.py:181-197):
    pred = (1 - trade_off) * softmax(proto_logits) + trade_off * softmax(lin_logits)
  proto_logits from cosine distance of z to class prototypes (ft_model.py get_proto_logits);
  lin_logits = decoder(quantize) (ft_model.py get_lin_logits). The decoder + prototypes
  are produced by finetuning on the target graph (a fresh TaskModel per split).
- Alignment subspace: leading right singular vectors of the centered carrier z
  (base-class default, restated on the z carrier).

The pretrained (frozen) encoder + vq come from the authors' Seed=1 checkpoint. The
decoder is the only part trained during adaptation; encoder + vq are the transferable
tree vocabulary carried over from pretraining.
"""
from __future__ import annotations

import os
import sys
from copy import deepcopy
from typing import Any

import torch

from .base import GFMWrapper

DEFAULT_GFT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "GFT")
)


def _add_gft_to_path(gft_root: str) -> str:
    """Put the inner GFT package dir on sys.path so ``import model.*`` etc. resolve."""
    inner = os.path.join(gft_root, "GFT")
    for p in (inner, os.path.join(inner, "dataset")):
        if p not in sys.path:
            sys.path.insert(0, p)
    return inner


class GFTGFM(GFMWrapper):
    """GFT behind the GFMWrapper seam (codebook / VQ carrier).

    Loads the frozen pretrained encoder + vector quantizer, then adapts a decoder
    on a downstream graph. The four seams (phi, codebook_tokens, predict,
    alignment_subspace) all operate on a ``TaskModel`` the wrapper holds after
    ``finetune`` (or ``attach_task_model``).
    """

    name = "gft"
    knobs = ("text", "edges")

    # pretrain hyperparameters baked into the Seed=1 checkpoint (args.py / config)
    PT_DEFAULTS = dict(
        input_dim=768, hidden_dim=768, num_layers=2, backbone="sage",
        normalize="none", dropout=0.15, code_dim=768, codebook_size=128,
        codebook_head=4, codebook_decay=0.8, commit_weight=0.25,
        ortho_reg_weight=1.0, ortho_reg_max_codes=32,
    )

    def __init__(
        self,
        checkpoint_dir: str | None = None,
        gft_root: str = DEFAULT_GFT_ROOT,
        device: str | torch.device = "cuda",
        pretrain_seed: int = 1,
        pretrain_epoch: int = 25,
    ):
        self.gft_root = os.path.abspath(gft_root)
        self.device = torch.device(device)
        _add_gft_to_path(self.gft_root)

        import torch.nn as nn
        from model.encoder import Encoder
        from model.vq import VectorQuantize
        from utils.others import load_params

        p = dict(self.PT_DEFAULTS)
        if checkpoint_dir is None:
            checkpoint_dir = os.path.join(
                self.gft_root, "ckpts", "pretrain_model",
                "codebook_size_{}_layer_{}_pretrain_on_all_seed_{}".format(
                    p["codebook_size"], p["num_layers"], pretrain_seed),
            )
        self.checkpoint_dir = checkpoint_dir

        encoder = Encoder(
            input_dim=p["input_dim"], hidden_dim=p["hidden_dim"],
            activation=nn.ReLU, num_layers=p["num_layers"],
            backbone=p["backbone"], normalize=p["normalize"], dropout=p["dropout"],
        )
        vq = VectorQuantize(
            dim=p["hidden_dim"], codebook_size=p["codebook_size"],
            codebook_dim=p["code_dim"], heads=p["codebook_head"],
            separate_codebook_per_head=True, decay=p["codebook_decay"],
            commitment_weight=p["commit_weight"], use_cosine_sim=True,
            orthogonal_reg_weight=p["ortho_reg_weight"],
            orthogonal_reg_max_codes=p["ortho_reg_max_codes"],
            orthogonal_reg_active_codes_only=False, kmeans_init=True,
            ema_update=False,
        )
        # load_params does a dummy fwd for VQ (kmeans buffers) before load_state_dict.
        encoder = load_params(encoder, os.path.join(checkpoint_dir, f"encoder_{pretrain_epoch}.pt"))
        vq = load_params(vq, os.path.join(checkpoint_dir, f"vq_{pretrain_epoch}.pt"))
        self.encoder = encoder.to(self.device).eval()
        self.vq = vq.to(self.device).eval()
        self.pt_params = p
        self.task_model = None  # set by finetune / attach_task_model

    # ---- data handling ----------------------------------------------------
    def build_dataset(self, name: str = "cora"):
        """Build (data, splits, labels, num_classes) via the upstream OFA pipeline.

        First call downloads the SBERT text encoder (multi-qa-distilbert-cos-v1) and
        caches the processed OFA graph under ``<gft_root>/data``.
        """
        from dataset.process_datasets import get_finetune_graph
        from utils.preprocess import pre_node

        data_path = os.path.join(self.gft_root, "data")
        dataset, splits, labels, num_classes, _ = get_finetune_graph(data_path, name)
        dataset = pre_node(dataset)
        data = dataset[0]
        data.y = labels
        return data, splits, labels, num_classes

    def _tensors(self, data):
        x = data.node_text_feat.to(self.device)
        edge_index = data.edge_index.to(self.device)
        edge_attr = data.edge_text_feat[data.xe].to(self.device)
        return x, edge_index, edge_attr

    # ---- GFMWrapper seams -------------------------------------------------
    def phi(self, graph: Any) -> torch.Tensor:
        """Continuous carrier z: pre-quantization encoder embedding [N, hidden]."""
        model = self.task_model if self.task_model is not None else self
        x, edge_index, edge_attr = self._tensors(graph)
        with torch.no_grad():
            if self.task_model is not None:
                return self.task_model.encode(x, edge_index, edge_attr)
            return self.encoder(x, edge_index, edge_attr)

    def codebook_tokens(self, graph: Any):
        """Discrete token assignment j and the codebook C (the attack targets).

        Returns (indices, codebook):
          indices  : [N, heads] long, the argmin/argmax nearest-code assignment per head.
          codebook : [heads, codebook_size, code_dim] the code vectors C (== vq.codebook).
        """
        vq = self.task_model.vq if self.task_model is not None else self.vq
        z = self.phi(graph)
        with torch.no_grad():
            quantize, indices, commit_loss, codes = vq(z)
        return indices, vq.codebook

    def predict(self, graph: Any, split: dict | None = None) -> torch.Tensor:
        """Standard-setting classification logits [N, num_classes].

        Mirrors task/node.py:eval_node (standard, full-graph): fuse a prototype
        classifier (cosine distance of z to train-set class prototypes) and a linear
        classifier over the quantized codes. Requires a finetuned task_model and the
        split used to build prototypes.
        """
        if self.task_model is None:
            raise RuntimeError("call finetune()/attach_task_model() before predict().")
        m = self.task_model
        split = split if split is not None else self._last_split
        x, edge_index, edge_attr = self._tensors(graph)
        y = graph.y.to(self.device)
        m.eval()
        with torch.no_grad():
            z = m.encode(x, edge_index, edge_attr)
            train_mask = split["train"]
            code, _ = m.get_codes(z, use_orig_codes=True)
            code_train, y_train = code[train_mask], y[train_mask]
            proto_emb = m.get_class_prototypes(code_train, y_train, m.num_classes).detach()
            query_emb = z if m.use_z_in_predict else code
            pred_proto = m.get_proto_logits(query_emb, proto_emb).softmax(dim=-1)
            pred_lin = m.get_lin_logits(z).mean(1).softmax(dim=-1)
            pred = (1 - m.trade_off) * pred_proto + m.trade_off * pred_lin
        return pred

    def alignment_subspace(self, graph: Any, rank: int) -> torch.Tensor:
        """Orthonormal [hidden, rank] basis: leading right singular vectors of z.

        The directions in GFT's continuous carrier an intervention can ablate. The
        discrete codebook C sits on top of this space; the attack flips assignments
        within it.
        """
        s = self.phi(graph)
        _, _, Vh = torch.linalg.svd(s - s.mean(0, keepdim=True), full_matrices=False)
        return Vh[:rank].transpose(-1, -2)

    # ---- adaptation (produces the decoder + prototypes predict needs) -----
    def attach_task_model(self, task_model, split):
        self.task_model = task_model.to(self.device)
        self._last_split = split
        return self

    def finetune(self, name: str = "cora", split_idx: int = 0, params: dict | None = None):
        """Finetune a fresh TaskModel on one standard split (reproduces one run).

        Returns (best_test_acc, task_model). Reuses the upstream ft_node / eval_node
        so the wrapper's predict path is identical to the repo's evaluation.
        """
        import torch.nn as nn
        import yaml
        from model.ft_model import TaskModel
        from torch.optim import AdamW
        from task.node import ft_node, eval_node
        from utils.early_stop import EarlyStopping
        from utils.others import seed_everything

        p = dict(self.pt_params)
        # finetune defaults + per-dataset config (config/finetune.yaml)
        p.update(dict(
            setting="standard", task="node", finetune_lr=1e-3, finetune_epochs=1000,
            early_stop=200, batch_size=0, lambda_proto=1.0, lambda_act=1.0,
            trade_off=0.5, num_instances_per_class=0, no_lin_clf=False,
            no_proto_clf=False, separate_decoder_for_each_head=True,
            use_z_in_predict=True, use_cosine_sim=True, activation=nn.ReLU,
        ))
        with open(os.path.join(self.gft_root, "config", "finetune.yaml")) as f:
            cfg = yaml.safe_load(f)
        p.update(cfg["node"][name])

        data, splits, labels, num_classes = self.build_dataset(name)
        p["num_classes"] = num_classes
        if p.get("no_lin_clf"):
            p["trade_off"] = 0
        if p.get("no_proto_clf"):
            p["trade_off"] = 1
        split = splits[split_idx] if isinstance(splits, list) else splits
        if params:
            p.update(params)

        data = data.to(self.device)
        seed_everything(split_idx)
        task_model = TaskModel(
            encoder=deepcopy(self.encoder), vq=deepcopy(self.vq),
            num_classes=num_classes, params=p,
        ).to(self.device)
        opt = AdamW(task_model.parameters(), lr=p["finetune_lr"])
        stopper = EarlyStopping(patience=p["early_stop"])
        best_val, best_test = -1.0, 0.0  # report test at the best-val epoch (repo Logger)
        for epoch in range(p["finetune_epochs"]):
            ft_node(model=task_model, dataset=data, loader=None, optimizer=opt,
                    split=split, labels=labels.to(self.device), params=p,
                    num_neighbors=[30] * p["num_layers"])
            res = eval_node(model=task_model, dataset=data, loader=None, split=split,
                            labels=labels.to(self.device), params=p,
                            num_neighbors=[-1] * p["num_layers"])
            if res["val"] >= best_val:
                best_val, best_test = res["val"], res["test"]
            if stopper(res):
                break
        self.attach_task_model(task_model, split)
        self._last_data = data
        return best_test, task_model
