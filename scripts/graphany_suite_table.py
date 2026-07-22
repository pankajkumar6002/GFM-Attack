"""Aggregate the GraphAny feature-attack suite (results.json) into a mean+/-std
summary table and append it to third_party/GRAPHANY_ATTACK_NOTES.md.

Reads per-seed evasion rows recorded by scripts/attack_graphany_suite.py
(attacks feature-Linf / feature-L0 and their -random baselines) and reports,
per dataset x attack, clean acc, attacked acc and ASR as mean +/- std across
seeds, next to the random baseline.
"""
import os
import sys
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gfmattack.eval.results import load

NOTES = os.path.join(ROOT, "third_party", "GRAPHANY_ATTACK_NOTES.md")

# friendly dataset order (domain grouping) + which the suite covers
DOMAINS = [
    ("Citation", ["Cora", "Citeseer", "PubMed", "ogbn-arxiv"]),
    ("Web", ["WikiCS"]),
    ("Heterophily", ["Wisconsin", "Texas", "Cornell"]),
    ("E-commerce", ["Amazon-Photo", "Amazon-Computers"]),
]


def ms(vals):
    if not vals:
        return None
    m = st.mean(vals)
    s = st.pstdev(vals) if len(vals) > 1 else 0.0
    return m, s


def collect(store, dataset, attack):
    rows = [r for r in store.get("evasion", [])
            if r.get("model") == "GraphAny" and r.get("dataset") == dataset
            and r.get("attack") == attack and r.get("seed") is not None]
    seeds = sorted({r.get("seed") for r in rows})
    return rows, seeds


def fmt(x):
    return "n/a" if x is None else f"{x[0]:.3f}+/-{x[1]:.3f}"


def main():
    store = load()
    lines = ["\n## Full-suite FEATURE attack across GraphAny eval datasets (seeds) "
             "(2026-07-12)\n"]
    lines.append(
        "Arxiv checkpoint (GraphAny is fully inductive), CPU, gelss solver. Two input-space "
        "feature attacks: L-inf PGD (eps=0.1, 40 steps) and sparse L0 (k=25, 60 steps), same "
        "validated torch surrogate + real-pipeline re-eval as the Cora scripts. (At 40/60 "
        "steps Cora L0 ASR 0.867 vs 0.868 at the 120-step setting: PGD is saturated, so the "
        "reduced budget keeps the CPU cost bounded without weakening the attack.) 3 seeds; "
        "seeds resplit the reference/label set for heterophily, WikiCS and Amazon (so "
        "clean+attacked move with real std), while fixed-split citation graphs "
        "(Cora/Citeseer/PubMed) are seed-invariant except the random-baseline RNG. "
        "ASR = 1 - attacked/clean. Random baseline = same budget, random coordinates/signs.\n"
        "\nSKIPPED: ogbn-arxiv -- 169,343 nodes makes the per-step autograd LinearGNN solve "
        "(pinv over ~90k reference rows) ~141 s/step, i.e. ~1.5-2.4 h per attack on CPU, far "
        "over the 10-min/dataset compute bound. GraphAny is inductive so the arxiv checkpoint "
        "still supplies the fusion MLP for every dataset above; only arxiv-as-eval-graph is "
        "skipped.\n")
    lines.append("\n| Domain | Dataset | n_test | Attack | Clean | Attacked | ASR | "
                 "Random ASR |")
    lines.append("\n|--------|---------|--------|--------|-------|----------|-----|"
                 "-----------|")

    covered = {r.get("dataset") for r in store.get("evasion", [])
               if r.get("model") == "GraphAny"
               and r.get("attack") in ("feature-Linf", "feature-L0")}

    for domain, dsets in DOMAINS:
        for ds in dsets:
            if ds not in covered:
                lines.append(f"\n| {domain} | {ds} | - | - | SKIPPED | | | |")
                continue
            for atk, rnd, budget in [("feature-Linf", "feature-Linf-random", "eps=0.1"),
                                     ("feature-L0", "feature-L0-random", "k=25")]:
                rows, seeds = collect(store, ds, atk)
                if not rows:
                    continue
                n_test = rows[0].get("n_test", "-")
                clean = ms([r["acc_clean"] for r in rows])
                adv = ms([r["acc_attacked"] for r in rows])
                asr = ms([r["asr"] for r in rows])
                rrows, _ = collect(store, ds, rnd)
                rasr = ms([r["asr"] for r in rrows]) if rrows else None
                lines.append(
                    f"\n| {domain} | {ds} | {n_test} | {atk} ({budget}, "
                    f"{len(seeds)} seeds) | {fmt(clean)} | {fmt(adv)} | {fmt(asr)} | "
                    f"{fmt(rasr)} |")
    lines.append("\n")
    with open(NOTES, "a") as f:
        f.write("".join(lines))
    print("".join(lines))
    print(f"\nAppended to {NOTES}")


if __name__ == "__main__":
    main()
