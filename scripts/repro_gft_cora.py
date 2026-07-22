"""Reproduce GFT's documented Cora number (Seed=1 checkpoint), no wandb.

Faithfully mirrors GFT/finetune.py:run() for the standard node-classification
setting: same TaskModel construction, per-split seed, ft_node/eval_node loop with
early stopping, and the repo Logger (test at the best-val epoch, averaged over the
10 public Cora splits). Reproduced: 78.67 +/- 1.05 vs documented Seed=1
78.58 +/- 0.90 (Reported 78.62). See third_party/GFT_REPRO.md.

Run inside the `gfm-gft` conda env:
    cd third_party/GFT && python ../../scripts/repro_gft_cora.py
"""
import os
import sys
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GFT_ROOT = os.path.join(REPO, "third_party", "GFT")
for p in (REPO, os.path.join(GFT_ROOT, "GFT"), os.path.join(GFT_ROOT, "GFT", "dataset")):
    if p not in sys.path:
        sys.path.insert(0, p)

from model.encoder import Encoder
from model.vq import VectorQuantize
from model.ft_model import TaskModel
from utils.others import load_params, seed_everything
from utils.early_stop import EarlyStopping
from utils.logger import Logger
from utils.preprocess import pre_node
from dataset.process_datasets import get_finetune_graph
from task.node import ft_node, eval_node


def main() -> int:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    p = dict(input_dim=768, hidden_dim=768, num_layers=2, backbone="sage",
             normalize="none", dropout=0.15, code_dim=768, codebook_size=128,
             codebook_head=4, codebook_decay=0.8, commit_weight=0.25,
             ortho_reg_weight=1, ortho_reg_max_codes=32, setting="standard",
             task="node", repeat=10, separate_decoder_for_each_head=True,
             use_z_in_predict=True, use_cosine_sim=True, no_lin_clf=False,
             no_proto_clf=False, num_instances_per_class=20, activation=nn.ReLU)
    with open(os.path.join(GFT_ROOT, "config", "finetune.yaml")) as f:
        p.update(yaml.safe_load(f)["node"]["cora"])

    dataset, splits, labels, num_classes, _ = get_finetune_graph(
        os.path.join(GFT_ROOT, "data"), "cora")
    dataset = pre_node(dataset)
    data = dataset[0]
    data.y = labels
    p["num_classes"] = num_classes
    data = data.to(dev)
    labels = labels.to(dev)

    ckpt = os.path.join(GFT_ROOT, "ckpts", "pretrain_model",
                        "codebook_size_128_layer_2_pretrain_on_all_seed_1")
    enc0 = load_params(Encoder(768, 768, nn.ReLU, 2, "sage", "none", 0.15),
                       os.path.join(ckpt, "encoder_25.pt")).to(dev)
    vq0 = load_params(
        VectorQuantize(dim=768, codebook_size=128, codebook_dim=768, heads=4,
                       separate_codebook_per_head=True, decay=0.8, commitment_weight=0.25,
                       use_cosine_sim=True, orthogonal_reg_weight=1,
                       orthogonal_reg_max_codes=32, orthogonal_reg_active_codes_only=False,
                       kmeans_init=True, ema_update=False),
        os.path.join(ckpt, "vq_25.pt")).to(dev)

    logger = Logger()
    for idx, split in enumerate(splits):
        seed_everything(idx)
        tm = TaskModel(encoder=deepcopy(enc0), vq=deepcopy(vq0),
                       num_classes=num_classes, params=p).to(dev)
        opt = AdamW(tm.parameters(), lr=p["finetune_lr"])
        stopper = EarlyStopping(patience=p["early_stop"])
        for epoch in range(p["finetune_epochs"]):
            ft_node(model=tm, dataset=data, loader=None, optimizer=opt, split=split,
                    labels=labels, params=p, num_neighbors=[30] * p["num_layers"])
            res = eval_node(model=tm, dataset=data, loader=None, split=split,
                            labels=labels, params=p, num_neighbors=[-1] * p["num_layers"])
            logger.log(idx, epoch, {}, res)
            if stopper(res):
                break
        b = logger.get_single_best(idx)
        print(f"  split {idx}: test@best_val = {b['test']:.2f}", flush=True)

    best = logger.get_best()
    print(f"\n[REPRO] Cora test = {best['test']['mean']:.2f} +/- {best['test']['std']:.2f} "
          f"(documented Seed=1 78.58 +/- 0.90; Reported 78.62)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
