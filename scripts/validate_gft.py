"""Validate the GFT adapter is faithful to the upstream pipeline.

Loads the Seed=1 pretrained encoder + vector quantizer through
gfmattack.models.GFTGFM, finetunes one standard Cora split (reusing the repo's
ft_node/eval_node), then:
  - checks the four seams (phi z, codebook_tokens j+C, predict, alignment_subspace);
  - asserts predict() == the repo eval_node test accuracy bit-for-bit;
  - asserts the split test accuracy is in the documented band.

The reproduced 10-split number (78.67 +/- 1.05 vs documented Seed=1 78.58 +/- 0.90)
comes from scripts/repro_gft_cora.py. See third_party/GFT_REPRO.md.

Run inside the `gfm-gft` conda env (needs a GPU for a quick finetune):
    cd third_party/GFT && python ../../scripts/validate_gft.py
"""
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gfmattack.models.gft_wrapper import GFTGFM


def main() -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gfm = GFTGFM(device=dev)
    print(f"loaded frozen encoder+vq; vq codebook C {tuple(gfm.vq.codebook.shape)}")

    # finetune one standard Cora split (split 0) via the repo pipeline
    test_acc, task_model = gfm.finetune("cora", split_idx=0)
    data, split = gfm._last_data, gfm._last_split

    # seams
    z = gfm.phi(data)
    idx, C = gfm.codebook_tokens(data)
    logits = gfm.predict(data)
    basis = gfm.alignment_subspace(data, rank=8)

    test_mask = split["test"]
    acc = (logits.argmax(1)[test_mask] == data.y.to(z.device)[test_mask]).float().mean().item() * 100

    # predict() must match the repo's own eval_node exactly
    from task.node import eval_node
    params = dict(task="node", setting="standard", num_classes=int(data.y.max()) + 1,
                  no_lin_clf=False, no_proto_clf=False, use_z_in_predict=True,
                  num_layers=2, trade_off=task_model.trade_off,
                  num_instances_per_class=task_model.num_instances_per_class)
    repo = eval_node(model=task_model, dataset=data, loader=None, split=split,
                     labels=data.y.to(z.device), params=params, num_neighbors=[-1] * 2)

    print(f"phi z shape:          {tuple(z.shape)}   (expected [*, 768])")
    print(f"codebook_tokens j:    {tuple(idx.shape)}  C {tuple(C.shape)}   "
          f"(expected [*, 4] and [4, 128, 768]); unique codes {int(idx.unique().numel())}")
    print(f"alignment_subspace:   {tuple(basis.shape)}  (expected [768, 8])")
    print(f"predict test acc:     {acc:.2f}")
    print(f"repo eval_node test:  {repo['test']:.2f}   (must match predict)")
    print(f"split-0 test@final:   {test_acc:.2f}   (documented Cora mean 78.6)")

    assert z.shape[1] == 768
    assert tuple(C.shape) == (4, 128, 768)
    assert idx.shape[1] == 4
    ortho = (basis.T @ basis - torch.eye(8, device=basis.device)).abs().max().item()
    assert ortho < 1e-2, f"subspace not orthonormal: {ortho}"
    assert abs(acc - repo["test"]) < 1e-3, "predict() != repo eval_node"
    assert 74.0 <= test_acc <= 82.0, f"split test acc {test_acc} out of band"
    print("PASS: adapter faithful.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
