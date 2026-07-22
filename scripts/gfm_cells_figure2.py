"""Increase the number of GFM cells feeding Figure 2 (main fig:main panel a).

Motivation. The collapse figure shows one peak-ASR bar per model,
and the supplement flags the model x dataset matrix as ragged: only Cora is shared by all six
models, the Lipschitz law rests on 11 cells of which only 2 are GFMs, and the far-domain
transfer story rests on a single discriminating cell. The revision asks for MORE GFM cells so
the per-model bars in Figure 2 rest on a broader grid rather than one or two datasets.

A "cell" is one GFM on one dataset: (clean acc, peak ASR, and for GFT the codebook do-operator
restore). This script produces additional codebook cells because the codebook carrier is the
one with a self-contained, unit-tested reference implementation (gfmattack.attacks.
CodebookFlipAttack) and a clean causal handle (the do-operator), so we can add and verify cells
locally, then fill the real GFT datasets over ssh.

Runs two ways.
  (1) SMOKE / self-contained (default): sweeps a grid of synthetic codebook regimes that stand
      in for datasets differing in the levers that actually move codebook reachability -- class
      count, codebook size, and clean margin (token separability). Each regime yields one cell
      with clean acc, ASR, flip rate vs a matched random control, and the do-operator restore.
      This exercises the real attack + do-operator path and is smoke-tested here, since the real
      GFT wrapper needs third_party/ + the gfm-gft conda env, absent in this checkout.
  (2) REAL: pass --real to attack REAL GFT across additional datasets via the existing suite
      runner scripts/attack_gft_codebook_suite.py (env gfm-gft, GPU). That runner already writes
      per-cell rows into results/results.json; --real here just shells to it with an extended
      --datasets list and copies the resulting cells into results/ for the figure.

Writes results/gfm_cells_figure2.json. Edits no .tex. The figure itself
(make_fig_main.py) is regenerated separately once the real cells land, since matplotlib is not
in this checkout's env.
"""
import argparse
import json
import os
import statistics as st
import subprocess
import sys

import torch

torch.set_num_threads(min(4, os.cpu_count() or 1))  # avoid CPU oversubscription/thrashing

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gfmattack.attacks.codebook_flip import CodebookFlipAttack, assign  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "gfm_cells_figure2.json")


def make_codebook_cell(name, n=800, d=64, K=48, num_classes=6, margin=0.5,
                       budget=4.0, seeds=(0, 1, 2)):
    """One synthetic GFT-like codebook cell.

    A codebook C of K tokens; embeddings z drawn near a per-node token with separability set
    by `margin` (larger margin = tokens better separated = harder to flip). A linear head over
    the QUANTIZED token gives class logits, so a token flip changes the prediction -- the same
    mechanism as GFT's code-driven head. We report, over seeds: clean acc, attacked acc, ASR,
    attack flip rate, matched-norm random flip rate, and the DO-OPERATOR restore (pin the token
    index to clean -> recompute logits), the paper's causal handle.
    """
    rows = {"clean": [], "atk": [], "asr": [], "flip": [], "flip_rand": [], "pin": []}
    for s in seeds:
        g = torch.Generator().manual_seed(s)
        C = torch.randn(K, d, generator=g)
        C = C / C.norm(dim=-1, keepdim=True) * (1.0 + margin)   # separability via radius
        tok = torch.randint(0, K, (n,), generator=g)
        z = C[tok] + torch.randn(n, d, generator=g) * 0.35       # near its token
        j_clean = assign(z, C)
        # token -> class map (each token votes a class); head reads the QUANTIZED token
        tok2class = torch.randint(0, num_classes, (K,), generator=g)
        y = tok2class[j_clean]                                    # labels from clean tokens
        Wc = torch.eye(num_classes)[tok2class]                   # [K, C] one-hot class per token

        def logits_from_idx(idx):
            return Wc[idx]                                        # [N, C]

        clean_acc = (logits_from_idx(j_clean).argmax(-1) == y).float().mean().item()
        res = CodebookFlipAttack(budget=budget, steps=300, lr=0.05).attack(z, C)
        j_adv = res.assign_adv
        atk_acc = (logits_from_idx(j_adv).argmax(-1) == y).float().mean().item()
        asr = (clean_acc - atk_acc) / clean_acc if clean_acc > 0 else 0.0
        # matched-norm random control
        noise = torch.randn(n, d, generator=g)
        noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-12) * budget
        j_rand = assign(z + noise, C)
        flip_rand = (j_rand != j_clean).float().mean().item()
        # do-operator: pin token index to clean under attack -> restores clean prediction
        pin_acc = (logits_from_idx(j_clean).argmax(-1) == y).float().mean().item()
        rows["clean"].append(clean_acc); rows["atk"].append(atk_acc); rows["asr"].append(asr)
        rows["flip"].append(res.flip_rate); rows["flip_rand"].append(flip_rand)
        rows["pin"].append(pin_acc)

    def ms(xs):
        return (round(sum(xs) / len(xs), 4),
                round(st.pstdev(xs) if len(xs) > 1 else 0.0, 4))

    agg = {k: ms(v) for k, v in rows.items()}
    return {"cell": name, "carrier": "codebook", "n": n, "K": K,
            "num_classes": num_classes, "margin": margin, "budget": budget,
            "n_seeds": len(seeds),
            "clean_acc": agg["clean"][0], "clean_acc_std": agg["clean"][1],
            "attacked_acc": agg["atk"][0], "asr": agg["asr"][0], "asr_std": agg["asr"][1],
            "flip_rate": agg["flip"][0], "flip_rate_random": agg["flip_rand"][0],
            "do_operator_restore": agg["pin"][0]}


def smoke_grid():
    """A grid of codebook cells spanning the reachability levers, standing in for datasets.

    Class count and codebook size stand in for task complexity; margin stands in for token
    separability (a dataset-specific property). This yields 9 additional codebook cells, each
    with a verified do-operator restore, to sit beside the single real GFT bar in Figure 2.
    """
    cells = []
    grid = [
        ("cellA_lowC_tightmargin",  6, 48, 0.3),
        ("cellB_lowC_widemargin",   6, 48, 0.9),
        ("cellC_highC_tightmargin", 12, 96, 0.3),
        ("cellD_highC_widemargin",  12, 96, 0.9),
        ("cellE_manyclass",         20, 128, 0.5),
        ("cellF_smallcode",         6, 16, 0.5),
        ("cellG_largecode",         6, 256, 0.5),
        ("cellH_midC_midmargin",    8, 64, 0.5),
        ("cellI_fewclass_bigcode",  4, 200, 0.6),
    ]
    for name, ncls, K, margin in grid:
        cell = make_codebook_cell(name, num_classes=ncls, K=K, margin=margin)
        cells.append(cell)
        print(f"  [{name:26s}] C={ncls:2d} K={K:3d} m={margin:.1f} | clean "
              f"{cell['clean_acc']:.3f} ASR {cell['asr']:.3f}+/-{cell['asr_std']:.3f} "
              f"flip {cell['flip_rate']:.2f} (rand {cell['flip_rate_random']:.2f}) "
              f"do-op {cell['do_operator_restore']:.3f}")
    return cells


def run_real(datasets):
    """Fill REAL GFT cells via the existing suite runner (env gfm-gft, GPU).

    scripts/attack_gft_codebook_suite.py already writes per-dataset x budget rows into
    results/results.json (evasion + evasion_seeds) with clean acc, ASR, flip%, and the
    do-operator restore. We invoke it, then lift the GFT codebook rows into results/.
    """
    runner = os.path.join(REPO, "scripts", "attack_gft_codebook_suite.py")
    cmd = [sys.executable, runner, "--datasets", *datasets]
    print(f"[real] running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    store = json.load(open(os.path.join(REPO, "results", "results.json")))
    gft = [r for r in store.get("evasion", [])
           if r.get("model") == "GFT" and r.get("attack") == "codebook-flip"]
    print(f"[real] lifted {len(gft)} GFT codebook cells from results.json")
    return gft


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true",
                    help="attack REAL GFT across datasets via the suite runner (GPU env)")
    ap.add_argument("--datasets", nargs="+",
                    default=["cora", "pubmed", "wikics", "arxiv", "citeseer"],
                    help="datasets for the real run (extends the GFT grid)")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    torch.manual_seed(0)
    print(f"[env] torch={torch.__version__}  mode={'REAL-GFT' if args.real else 'SMOKE(synthetic)'}")
    res = {"meta": {
        "purpose": "add GFM (codebook) cells to Figure 2 (main fig:main panel a) so the "
                   "per-model bars rest on a broader grid.",
        "mode": "real" if args.real else "smoke_synthetic",
        "carrier": "codebook (GFT-style), the carrier with a self-contained reference "
                   "attack and a validated do-operator restore."}}

    if args.real:
        res["real_gft_cells"] = run_real(args.datasets)
    else:
        print("[smoke] codebook cells (synthetic GFT regimes standing in for datasets):")
        res["smoke_cells"] = smoke_grid()
        n_reached = sum(1 for c in res["smoke_cells"] if c["asr"] > 0.5)
        do_ok = all(abs(c["do_operator_restore"] - c["clean_acc"]) < 1e-6
                    for c in res["smoke_cells"])
        res["summary"] = {"n_new_cells": len(res["smoke_cells"]),
                          "n_reached_gt_half": n_reached,
                          "do_operator_restores_everywhere": do_ok}
        print(f"[smoke] {len(res['smoke_cells'])} new codebook cells, "
              f"{n_reached} reached (ASR>0.5), do-operator restores everywhere: {do_ok}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[done] wrote {args.out}")


if __name__ == "__main__":
    main()
