"""A4 fix: LEACE / INLP concept-erasure causal ablation vs plain projection vs placebo.

Repo-free: needs only torch + scipy + numpy and the gfmattack package. Loads the exported
GFT and GraphAny Cora bundles, reproduces each model's predict, crafts the model's attack on
the alignment carrier, then runs the align-then-ablate causal test with FOUR ablation
operators on the SAME rank-r alignment subspace concept:

  projection : x <- (I - P P^T) x            (plain orthogonal removal -- confounded, A4)
  leace      : minimal least-squares erasure of Z = (x-mean) @ P   (Belrose 2023)
  inlp       : iterated nullspace projection of the clean-vs-attacked separator (Ravfogel 2020)
  placebo    : project out a matched-rank RANDOM subspace (specificity control)

For each: clean-ablated accuracy (should stay high => specific) and mediated fraction
(1 - effect_ablated/effect_full; ~1 => the subspace carries the attack). The A4 question:
does the closed-form LEACE erasure give a clean mediated fraction WITHOUT destroying clean
accuracy, where plain projection was confounded (clean acc collapses)?

Writes JSON to --out.
"""
import argparse
import json
import os
import sys
import time

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from gfmattack.causal.subspace import project_out, random_subspace
from gfmattack.causal.erasure import fit_leace_subspace, fit_inlp
from gfmattack.eval.metrics import mediated_fraction

from rgfm_remote_runner import GFTReadout, codebook_flip_attack
from rgfm_generality_runner import build_graphany, pgd_attack


def acc(logits, y):
    return (logits.argmax(-1) == y).float().mean().item()


def alignment_subspace(X, rank):
    """Top-`rank` right singular vectors of centered X (orthonormal [d, rank])."""
    _, _, Vh = torch.linalg.svd(X - X.mean(0, keepdim=True), full_matrices=False)
    return Vh[:rank].transpose(-1, -2).contiguous()


def causal_row(name, eraser, decode, x_clean, x_adv, y, eff_full, a_clean, a_atk):
    xc, xa = eraser(x_clean), eraser(x_adv)
    a_clean_abl = acc(decode(xc), y)
    a_atk_abl = acc(decode(xa), y)
    eff_abl = a_clean_abl - a_atk_abl
    return dict(method=name,
                acc_clean_ablated=round(a_clean_abl, 4),
                acc_attacked_ablated=round(a_atk_abl, 4),
                effect_ablated=round(eff_abl, 4),
                mediated_fraction=round(mediated_fraction(eff_full, eff_abl), 4),
                clean_acc_cost=round(a_clean - a_clean_abl, 4))


def run_gft(bundle, dev, rank, budget, steps):
    b = torch.load(bundle, map_location="cpu")
    ro = GFTReadout(b, dev)
    z = b["z"].to(dev)
    y = b["y"].to(dev)
    test = b["test_mask"].to(dev)
    z_test, y_test = z[test], y[test]
    decode = ro.predict

    a_clean = acc(decode(z_test), y_test)
    z_adv, flip = codebook_flip_attack(ro, z_test, budget, steps=steps)
    a_atk = acc(decode(z_adv), y_test)
    eff_full = a_clean - a_atk
    P = alignment_subspace(z_test, rank).to(dev)
    print(f"[gft] N_test={z_test.shape[0]} d={z_test.shape[1]} rank={rank} budget={budget} "
          f"flip={flip:.3f} clean={a_clean:.4f} attacked={a_atk:.4f} eff={eff_full:.4f}")
    return _rows("gft", decode, z_test, z_adv, y_test, P, rank, dev,
                 a_clean, a_atk, eff_full, flip, budget)


def run_graphany(bundle, dev, rank, steps):
    b = torch.load(bundle, map_location="cpu")
    M = build_graphany(b, dev)
    decode, R, y, C = M["readout"], M["R"], M["y"], M["C"]
    eps = M["attack_eps"]
    a_clean = acc(decode(R), y)
    R_adv = pgd_attack(decode, R, y, M["attack_kind"], eps, steps=steps)
    a_atk = acc(decode(R_adv), y)
    eff_full = a_clean - a_atk
    P = alignment_subspace(R, rank).to(dev)
    print(f"[graphany] N_test={R.shape[0]} d={R.shape[1]} rank={rank} eps={eps} "
          f"clean={a_clean:.4f} attacked={a_atk:.4f} eff={eff_full:.4f}")
    return _rows("graphany", decode, R, R_adv, y, P, rank, dev,
                 a_clean, a_atk, eff_full, None, eps)


def _rows(model, decode, x_clean, x_adv, y, P, rank, dev, a_clean, a_atk, eff_full, flip, budget):
    d = P.shape[0]
    g = torch.Generator(device=dev).manual_seed(0)
    P_rand = random_subspace(d, rank, device=dev, dtype=x_clean.dtype, generator=g)

    # erasers
    e_proj = lambda x: project_out(x, P)
    e_placebo = lambda x: project_out(x, P_rand)
    e_leace = fit_leace_subspace(x_clean, P)                      # fit on clean only
    # INLP on clean-vs-attacked separator (rank iters), fit on clean+attacked reps
    Xcat = torch.cat([x_clean, x_adv], 0)
    lab = torch.cat([torch.zeros(x_clean.shape[0], dtype=torch.long, device=dev),
                     torch.ones(x_adv.shape[0], dtype=torch.long, device=dev)])
    e_inlp = fit_inlp(Xcat, lab, num_iters=rank)

    rows = []
    for name, er in [("projection", e_proj), ("leace", e_leace),
                     ("inlp", e_inlp), ("placebo", e_placebo)]:
        rows.append(causal_row(name, er, decode, x_clean, x_adv, y, eff_full, a_clean, a_atk))
    for r in rows:
        print(f"    {r['method']:<11} clean-abl={r['acc_clean_ablated']:.4f} "
              f"(cost {r['clean_acc_cost']:+.4f})  mediated={r['mediated_fraction']:.4f}")
    return dict(model=model, dataset="cora", rank=rank, budget=budget,
                d=int(x_clean.shape[1]), n_test=int(x_clean.shape[0]),
                flip_rate=(round(flip, 4) if flip is not None else None),
                acc_clean=round(a_clean, 4), acc_attacked=round(a_atk, 4),
                effect_full=round(eff_full, 4), ablations=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gft", default=os.path.join(REPO, "scratch_gft_cora.pt"))
    ap.add_argument("--graphany", default=os.path.join(REPO, "scratch_graphany_cora.pt"))
    ap.add_argument("--out", default=os.path.join(REPO, "leace_causal_results.json"))
    ap.add_argument("--gft_rank", type=int, default=12)
    ap.add_argument("--graphany_rank", type=int, default=6)
    ap.add_argument("--budget", type=float, default=4.0)
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    print(f"[env] device={dev} torch={torch.__version__} gpu={gpu}")
    t0 = time.time()
    out = dict(meta=dict(device=dev, torch=torch.__version__, gpu=gpu,
                         gft_rank=args.gft_rank, graphany_rank=args.graphany_rank,
                         budget=args.budget, steps=args.steps),
               results=[])
    if os.path.exists(args.gft):
        out["results"].append(run_gft(args.gft, dev, args.gft_rank, args.budget, args.steps))
    if os.path.exists(args.graphany):
        out["results"].append(run_graphany(args.graphany, dev, args.graphany_rank, args.steps))
    out["meta"]["seconds"] = round(time.time() - t0, 1)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[done] wrote {args.out} ({out['meta']['seconds']}s)")


if __name__ == "__main__":
    main()
