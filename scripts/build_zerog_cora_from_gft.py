"""Build ZeroG's cora.pt dataset bundle from GFT's already-downloaded Cora.

ZeroG's dataset .pt files live on Google Drive (not in the repo). But ZeroG only needs the
raw node texts, class label names, labels, edge_index, and a test mask -- all of which GFT's
cached Cora (third_party/GFT/data/Cora) already carries (same Cora TAG). This builds the
ZeroG-shaped bundle from that on-disk data, so the ZeroG FPR row is reproducible without the
Drive download and uses the identical Cora graph the other carriers use.

Writes third_party/ZeroG/datasets/cora.pt with the attributes zerog_wrapper.load_dataset reads:
  raw_texts [N] node text, label_name [C] class names, y [N], edge_index [2,E], test_mask [N].
"""
import os
import sys
from types import SimpleNamespace

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GFT_CORA = os.path.join(REPO, "third_party", "GFT", "data", "Cora", "processed",
                        "geometric_data_processed.pt")
OUT = os.path.join(REPO, "third_party", "ZeroG", "datasets", "cora.pt")


def main():
    d = torch.load(GFT_CORA, weights_only=False)
    data = d[0] if isinstance(d, tuple) else d
    tm = data.test_masks
    test_mask = tm[0] if isinstance(tm, list) else tm      # first split, matches GFT split 0

    bundle = SimpleNamespace(
        raw_texts=list(data.raw_texts),
        label_name=list(data.label_names),
        y=data.y.clone(),
        edge_index=data.edge_index.clone(),
        test_mask=test_mask.clone(),
    )
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    torch.save(bundle, OUT)
    print(f"[build] wrote {OUT}")
    print(f"[build] N={len(bundle.raw_texts)} C={len(bundle.label_name)} "
          f"test={int(test_mask.sum())} classes={bundle.label_name}")


if __name__ == "__main__":
    main()
