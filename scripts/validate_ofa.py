"""Validate the OFA adapter loads OFA's frozen text-embedding space and does a
zero-shot readout on Cora.

Loads gfmattack.models.OFAGFM (default 'ST' encoder = the same SBERT as ZeroG,
mean-pool + L2-normalize, exactly OFA's LLMModel.pooling), builds Cora's node /
class-node texts with OFA's own templates + categories.csv, and runs the
text-space zero-shot readout (node vs class-node cosine).

This checks the adapter is faithful to OFA's text-embedding carrier and class-node
knob. It is NOT OFA's trained prompt-graph RGCN accuracy (no checkpoint ships;
see third_party/OFA_REPRO.md). The reproduced text-space number is recorded there.

Run inside the `gfm-text` conda env, CPU only:
    python scripts/validate_ofa.py
"""
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gfmattack.models.ofa_wrapper import OFAGFM

EXPECTED_TEXT_ZS = 51.93  # OFA text-space zero-shot on Cora (see OFA_REPRO.md)
TOL = 0.5


def main() -> int:
    gfm = OFAGFM(device="cpu")

    phi = gfm.phi("Cora")
    cls = gfm.class_node_text_embeddings("Cora")
    basis = gfm.alignment_subspace("Cora", rank=4)

    logits = gfm.predict("Cora")
    labels = gfm.labels("Cora")
    test = gfm.test_nodes("Cora")
    acc = (logits.argmax(-1)[test] == labels[test]).float().mean().item() * 100.0

    print(f"Cora nodes / classes:   {tuple(phi.shape)} / {tuple(cls.shape)}")
    print(f"alignment_subspace:     {tuple(basis.shape)}   (expected [{phi.shape[1]}, 4])")
    print(f"phi ~ OFA ST space dim: {phi.shape[1]}   (expected 768)")
    print(f"Cora acc (text-space zero-shot): {acc:.2f}")
    print("NOTE: text-space readout, not OFA's trained prompt-graph RGCN (see OFA_REPRO.md).")

    # faithfulness: 768-d L2-normalized carrier, reproduces the recorded readout
    assert phi.shape[1] == 768, "phi should be 768-d OFA ST space"
    assert cls.shape[0] == 7, "Cora has 7 class nodes"
    assert abs(acc - EXPECTED_TEXT_ZS) <= TOL, (
        f"text-space zero-shot {acc:.2f} != {EXPECTED_TEXT_ZS} (+/-{TOL})")
    print("PASS: OFA text-embedding carrier + class-node knob wired.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
