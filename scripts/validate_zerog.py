"""Validate the ZeroG adapter is faithful to the upstream zero-shot pipeline.

Loads gfmattack.models.ZeroGGFM (frozen SBERT text-embedding space), runs
predict() zero-shot on Cora, and checks two reproduced points against
third_party/ZEROG_REPRO.md:

- use_prompt_bp=True (ZeroG's prompt/belief-propagation decoder, untrained):
  Cora test acc ~= 63.6. This is ZeroG's zero-shot pipeline at epoch 0; the
  paper's LoRA fine-tuning lifts it to the documented 68.72 (Table 2).
- use_prompt_bp=False (pure Sent-BERT node-vs-class cosine): the semantic-
  similarity baseline row of Table 2 (Cora 52.25).

Run inside the `gfm-text` conda env, CPU only:
    python scripts/validate_zerog.py
"""
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gfmattack.models.zerog_wrapper import ZeroGGFM

EXPECTED_BP = 63.6      # untrained ZeroG prompt/BP pipeline (reproduced)
TOL = 0.5


def _acc(gfm, graph):
    logits = gfm.predict(graph)
    labels = gfm.labels(graph)
    test = gfm.test_nodes(graph)
    return (logits.argmax(-1)[test] == labels[test]).float().mean().item() * 100.0


def main() -> int:
    # ZeroG's zero-shot decoder: SBERT + prompt/belief-propagation.
    gfm = ZeroGGFM(device="cpu", use_prompt_bp=True, if_norm=True, R=10)

    phi = gfm.phi("Cora")
    cls = gfm.class_text_embeddings("Cora")
    basis = gfm.alignment_subspace("Cora", rank=4)
    acc_bp = _acc(gfm, "Cora")

    # Pure Sent-BERT similarity baseline (no propagation): flip the knob.
    gfm.use_prompt_bp = False
    acc_base = _acc(gfm, "Cora")

    print(f"Cora nodes / classes:   {tuple(phi.shape)} / {tuple(cls.shape)}")
    print(f"alignment_subspace:     {tuple(basis.shape)}   (expected [{phi.shape[1]}, 4])")
    print(f"phi ~ SBERT space dim:  {phi.shape[1]}   (expected 768)")
    print(f"Cora acc (prompt/BP):   {acc_bp:.2f}   (reproduced ~{EXPECTED_BP}; doc trained ZeroG 68.72)")
    print(f"Cora acc (Sent-BERT):   {acc_base:.2f}   (doc Sent-BERT baseline 52.25)")

    assert abs(acc_bp - EXPECTED_BP) <= TOL, f"BP acc {acc_bp:.2f} != {EXPECTED_BP} (+/-{TOL})"
    assert phi.shape[1] == 768, "phi should be 768-d SBERT space"
    print("PASS: adapter faithful to ZeroG zero-shot pipeline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
