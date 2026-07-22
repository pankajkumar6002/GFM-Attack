"""FEATURE attack across GraphAny's full eval-dataset suite, with seeds.

Runs the two input-space feature attacks that already exist for Cora
  (1) L-inf PGD  (scripts/attack_graphany_feature.py)  at eps=0.1
  (2) sparse L0  (scripts/attack_graphany_feature_l0.py) at k=25
on every dataset that loads through the GraphAny wrapper, using the arxiv
checkpoint (GraphAny is fully inductive, so one checkpoint evaluates every
domain). For each dataset x attack we run several SEEDS and record clean acc,
attacked acc and ASR, plus a RANDOM baseline of the same budget.

Seeds change GraphAny's reference/label split (get_data_split_masks seed / the
multi-split index): heterophily (Wisconsin/Texas/Cornell), WikiCS and Amazon
resplit per seed, so clean+attacked vary; the fixed-split citation graphs
(Cora/Citeseer/Pubmed/Arxiv) and Arxiv give near-identical seeds (only the
random baseline RNG moves), which we report honestly.

Gradients come from the SAME validated torch surrogate as the Cora scripts
(dist reimplemented in torch, ~1e-6 vs sklearn); every reported number is
RE-EVALUATED on GraphAny's real pipeline (gelss lstsq + sklearn dist + MLP)
via the reused real_eval().

Run (per dataset group, so a slow graph can't sink the rest):
  conda activate gfm-graphany
  python scripts/attack_graphany_suite.py --datasets Texas,Cornell,Wisconsin --seeds 0,1,2
"""
import argparse
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from gfmattack.models.graphany_wrapper import GraphAnyGFM
from gfmattack.eval.results import record as _record, DEFAULT_PATH
import attack_graphany_feature as base
import attack_graphany_feature_l0 as l0

# Optional per-run results file (set by --out); lets parallel groups avoid a
# concurrent read-modify-write race on the shared results.json, then merge.
RESULTS_PATH = DEFAULT_PATH


def record(section, row):
    _record(section, row, RESULTS_PATH)

CKPT = os.path.join(ROOT, "third_party", "GraphAny", "checkpoints", "graph_any_arxiv.pt")

EPS = 0.1          # L-inf feature budget
K = 25             # L0 (sparse) feature budget
N_STEPS_LINF = base.N_STEPS   # 60 (overridable via --steps-linf)
N_STEPS_L0 = l0.N_STEPS       # 120 (overridable via --steps-l0)

# friendly name -> GraphAny meta name
NAME_MAP = {
    "Cora": "Cora", "Citeseer": "Citeseer", "PubMed": "Pubmed", "ogbn-arxiv": "Arxiv",
    "WikiCS": "WkCS",
    "Wisconsin": "Wisconsin", "Texas": "Texas", "Cornell": "Cornell",
    "Amazon-Photo": "AmzPhoto", "Amazon-Computers": "AmzComp",
}


def random_linf_baseline(pipe, test, eps, seed):
    """Same L-inf budget as the attack, random sign per coordinate (unclamped,
    matching the attack's threat model)."""
    g = torch.Generator().manual_seed(seed)
    sign = torch.randint(0, 2, (len(test), pipe.X0.shape[1]), generator=g).float() * 2 - 1
    X = pipe.X0.clone()
    X[test] = pipe.X0[test] + eps * sign
    return X.detach()


def run_one(friendly, gname, seed, n_linf=N_STEPS_LINF, n_l0=N_STEPS_L0):
    """Build wrapper at this seed, run both attacks + baselines on one dataset."""
    model = GraphAnyGFM(CKPT, dataset_lookup="CoraCiteInference",
                        extra_overrides=(f"seed={seed}",))
    ds = model.load_dataset(gname)
    pipe = base.TorchPipeline(model, ds)
    test = model.test_nodes(ds).long()
    y = ds.label[test]
    xmax = pipe.X0.max().item()

    logit_clean = {c: p[test] for c, p in ds.unmasked_pred.items()}
    with torch.no_grad():
        fused_clean, _ = model.model(logit_clean, dist=ds.dist[test].clone())
        clean_acc = (fused_clean.argmax(-1) == y).float().mean().item()

    out = {"friendly": friendly, "seed": seed, "n_test": int(len(test)),
           "clean_acc": clean_acc}

    # ---- (1) L-inf PGD, eps=0.1 ----
    X_adv, _ = base.pgd_feature_attack(pipe, test, y, EPS, n_linf)
    fused_adv, _ = base.real_eval(model, ds, pipe, X_adv, test)
    adv_acc = (fused_adv.argmax(-1) == y).float().mean().item()
    Xr = random_linf_baseline(pipe, test, EPS, seed)
    fused_r, _ = base.real_eval(model, ds, pipe, Xr, test)
    rand_acc = (fused_r.argmax(-1) == y).float().mean().item()
    out["linf"] = dict(adv=adv_acc, asr=1.0 - adv_acc / max(clean_acc, 1e-9),
                       rand=rand_acc, rand_asr=1.0 - rand_acc / max(clean_acc, 1e-9))

    # ---- (2) L0 sparse, k=25 ----
    X_adv0, delta0 = l0.pgd_l0_attack(pipe, test, y, K, n_l0, xmax)
    fused_adv0, _ = base.real_eval(model, ds, pipe, X_adv0, test)
    adv_acc0 = (fused_adv0.argmax(-1) == y).float().mean().item()
    Xr0, _ = l0.random_l0_baseline(pipe, test, K, xmax, seed=seed)
    fused_r0, _ = base.real_eval(model, ds, pipe, Xr0, test)
    rand_acc0 = (fused_r0.argmax(-1) == y).float().mean().item()
    l0_ach = (delta0.abs() > 1e-8).float().sum(1).mean().item()
    out["l0"] = dict(adv=adv_acc0, asr=1.0 - adv_acc0 / max(clean_acc, 1e-9),
                     rand=rand_acc0, rand_asr=1.0 - rand_acc0 / max(clean_acc, 1e-9),
                     l0_ach=l0_ach)

    # ---- record per-seed rows ----
    record("evasion", dict(
        model="GraphAny", dataset=friendly, attack="feature-Linf", budget=EPS, seed=seed,
        acc_clean=round(clean_acc, 4), acc_attacked=round(adv_acc, 4),
        asr=round(out["linf"]["asr"], 4), n_test=int(len(test))))
    record("evasion", dict(
        model="GraphAny", dataset=friendly, attack="feature-Linf-random", budget=EPS,
        seed=seed, acc_clean=round(clean_acc, 4), acc_attacked=round(rand_acc, 4),
        asr=round(out["linf"]["rand_asr"], 4), n_test=int(len(test))))
    record("evasion", dict(
        model="GraphAny", dataset=friendly, attack="feature-L0", budget=K, seed=seed,
        acc_clean=round(clean_acc, 4), acc_attacked=round(adv_acc0, 4),
        asr=round(out["l0"]["asr"], 4), l0_achieved=round(l0_ach, 2), n_test=int(len(test))))
    record("evasion", dict(
        model="GraphAny", dataset=friendly, attack="feature-L0-random", budget=K, seed=seed,
        acc_clean=round(clean_acc, 4), acc_attacked=round(rand_acc0, 4),
        asr=round(out["l0"]["rand_asr"], 4), n_test=int(len(test))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True,
                    help="comma list of friendly names (e.g. Texas,Cornell)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps-linf", type=int, default=N_STEPS_LINF)
    ap.add_argument("--steps-l0", type=int, default=N_STEPS_L0)
    ap.add_argument("--out", default=None, help="results json path (default shared store)")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    if args.out:
        global RESULTS_PATH
        RESULTS_PATH = args.out

    for friendly in args.datasets.split(","):
        friendly = friendly.strip()
        gname = NAME_MAP[friendly]
        for seed in seeds:
            t = time.time()
            try:
                o = run_one(friendly, gname, seed, args.steps_linf, args.steps_l0)
            except Exception as e:  # keep the suite alive; report the failure
                print(f"[FAIL] {friendly} seed={seed}: {type(e).__name__}: {e}",
                      flush=True)
                continue
            dt = time.time() - t
            L, L0 = o["linf"], o["l0"]
            print(f"[{friendly:14s} seed={seed} n_test={o['n_test']:5d}] "
                  f"clean {o['clean_acc']:.3f} | "
                  f"Linf adv {L['adv']:.3f} ASR {L['asr']:.3f} (rand {L['rand']:.3f}) | "
                  f"L0 adv {L0['adv']:.3f} ASR {L0['asr']:.3f} (rand {L0['rand']:.3f}) "
                  f"l0_ach {L0['l0_ach']:.1f} | {dt:.0f}s", flush=True)


if __name__ == "__main__":
    main()
