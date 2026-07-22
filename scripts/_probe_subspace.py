"""Is the phi leading-subspace 'rotation' the attack, or just randomized-SVD noise?
Compare clean-vs-clean (rebuild with ZERO flips -> fresh randomized svd_lowrank) to
clean-vs-attacked principal angles."""
import os
import sys

import numpy as np
import scipy.sparse as sp
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gfmattack.models.opengraph_wrapper import OpenGraphGFM
from gfmattack.causal.subspace import principal_angles
from gfmattack.causal.align_then_ablate import align_then_ablate

CKPT = os.path.join(ROOT, "third_party", "OpenGraph", "Models", "pretrn_gen1.mod")
DEV = "cuda:2"
RANK = 8


def main():
    gfm = OpenGraphGFM(checkpoint=CKPT, device=DEV)
    h = gfm._resolve("cora")
    test = gfm.test_nodes("cora").to(DEV)
    from model import InitialProjector

    Vc = gfm.alignment_subspace(h, rank=RANK, nodes=test)      # clean, cached proj
    # rebuild with ZERO flips -> fresh randomized SVD on the SAME graph
    coo = sp.coo_matrix(np.asarray(h.adj.todense(), dtype=np.float32))
    torch_adj, asym = h.make_torch_adj(coo)
    saved = (h.torch_adj, h.asym_adj, h.initial_projector)
    h.torch_adj, h.asym_adj, h.initial_projector = torch_adj.to(DEV), asym.to(DEV), InitialProjector(asym.to(DEV))
    Vc2 = gfm.alignment_subspace(h, rank=RANK, nodes=test)
    h.torch_adj, h.asym_adj, h.initial_projector = saved

    ang = principal_angles(Vc, Vc2)
    print(f"clean-vs-clean (fresh randomized SVD, SAME graph): "
          f"principal angles max {float(ang.max()):.3f} mean {float(ang.mean()):.3f} rad")
    print("(pi/2 = 1.571). If this is already ~pi/2, the 'subspace rotation' metric is "
          "dominated by svd_lowrank re-randomization, not the attack.)")

    # Also: does the cached-clean subspace differ across two cached reads? (should be 0)
    Vc3 = gfm.alignment_subspace(h, rank=RANK, nodes=test)
    ang2 = principal_angles(Vc, Vc3)
    print(f"clean-vs-clean (same cached proj): max {float(ang2.max()):.3e} rad (expect ~0)")


if __name__ == "__main__":
    main()
