"""End-to-end harness demo on the reference spectral GFM (no external models needed).

Exercises E1 (evasion) and E3 (align-then-ablate) so the pipeline is validated before
the real checkpoints are wired. E2 (cross-domain transfer) needs genuinely different
graphs sharing one alignment map, which only the real GFMs provide, so it is run against
the model registry in Phase 0, not on this single-graph reference. Run:
    python scripts/demo_reference_pipeline.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gfmattack.models.reference import ReferenceSpectralGFM, RefGraph
from gfmattack.eval.runner import run_evasion, run_causal


def multi_block(n=80, k=4, p_in=0.30, p_out=0.06, seed=0):
    """k communities => k-class node classification; signal spread over k eigenvectors."""
    g = torch.Generator().manual_seed(seed)
    y = torch.tensor([i * k // n for i in range(n)])
    a = torch.zeros(n, n)
    for i in range(n):
        for j in range(i + 1, n):
            pr = p_in if y[i] == y[j] else p_out
            if torch.rand(1, generator=g).item() < pr:
                a[i, j] = a[j, i] = 1.0
    return RefGraph(a, y)


if __name__ == "__main__":
    torch.manual_seed(0)
    g = multi_block(n=80, k=4, p_in=0.30, p_out=0.06)
    model = ReferenceSpectralGFM(dim=32, order=3, num_classes=4).fit(g)

    print("== E1 evasion ==")
    e1 = run_evasion(model, g, ptb_rate=0.20, steps=300)
    print(f"  clean {e1['acc_clean']:.2f} | attacked {e1['acc_attacked']:.2f} "
          f"(ASR {e1['asr']:.2f}) | random {e1['acc_random']:.2f} "
          f"(ASR {e1['asr_random']:.2f}) | flips {e1['n_flips']} | "
          f"flip-rate {e1['flip_rate']:.2f}")

    print("== E3 align-then-ablate ==")
    e3 = run_causal(model, g, rank=6, ptb_rate=0.20, steps=300)
    c = e3["causal"]
    print(f"  acc: clean {c['acc_clean']:.2f} atk {c['acc_attacked']:.2f} | "
          f"P-ablated: clean {c['acc_clean_ablated']:.2f} atk {c['acc_attacked_ablated']:.2f}")
    print(f"  effect full {c['effect_full']:.2f} | ablated {c['effect_ablated']:.2f} | "
          f"placebo {c['effect_placebo']:.2f}")
    print(f"  mediated fraction {c['mediated_fraction']:.2f} | "
          f"placebo mediated {c['placebo_mediated_fraction']:.2f}")
    print("\nHarness runs end-to-end (E1 attack + E3 causal table). Numbers are"
          "\nillustrative on the reference model; real-GFM results follow Phase 0 binding.")
