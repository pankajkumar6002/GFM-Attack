"""TASK A (review3 item 4): the no-free-evasion PARETO table.

Section 5 claims an adaptive attacker that adds a stay-on-manifold penalty is caught by a
TWO-SIDED density test, and the same penalty that lowers the detection score also destroys
the attack. That pareto / no-free-lunch claim currently lives in one sentence. This produces
the table behind it: sweep the manifold-penalty weight lambda and, at each lambda, report
BOTH the two-sided detection AUC and the attack ASR. The claim holds iff there is NO lambda
with high ASR AND low two-sided AUC (they trade off). If such a lambda exists, it BREAKS the
claim -- reported honestly.

Faithful: reuses detection_defense.run_graphany / run_gft verbatim (same attack, same budget,
same detector, same 50/50 ref/eval protocol), varying only the split seed for error bars.
GraphAny carrier = dist[20] continuous, Mahalanobis penalty. GFT carrier = z[768] codebook,
Mahalanobis-on-z penalty (the two-sided density test).

Writes results/detsweep_extra.json (NOT results.json). Edits no .tex.
"""
import json
import os
import sys
import statistics as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import detection_defense as dd  # noqa: E402

OUT = os.path.join(ROOT, "results", "detsweep_extra.json")
SEEDS = [0, 1, 2]
import os as _os
if _os.environ.get("DETSWEEP_SEEDS"):
    SEEDS = [int(x) for x in _os.environ["DETSWEEP_SEEDS"].split(",")]


def agg(sweeps, lam_key, keys):
    """Aggregate a list-of-sweeps (one per seed) into per-lambda mean/std for each metric."""
    lams = [p[lam_key] for p in sweeps[0]]
    rows = []
    for i, lam in enumerate(lams):
        row = {"lambda": lam}
        for name, k in keys.items():
            vals = [s[i][k] for s in sweeps]
            row[name + "_mean"] = round(st.mean(vals), 4)
            row[name + "_std"] = round(st.pstdev(vals), 4) if len(vals) > 1 else 0.0
        rows.append(row)
    return rows


def verdict(rows, asr_key="asr_mean", auc_key="auc2_mean", asr_hi=0.30, auc_lo=0.75):
    """A lambda BREAKS the claim if it keeps ASR high (>=asr_hi of the lambda=0 ASR) while the
    two-sided AUC is low (<auc_lo). Report the best-for-attacker operating point either way."""
    asr0 = rows[0][asr_key]
    floor = asr_hi * asr0
    # candidate evasive points: two-sided AUC below chance-ish AND attack still meaningful
    breakers = [r for r in rows if r[asr_key] >= floor and r[auc_key] < auc_lo]
    # best-for-attacker = among all lambdas, the one with lowest AUC among those keeping ASR>=floor
    keep = [r for r in rows if r[asr_key] >= floor]
    best = min(keep, key=lambda r: r[auc_key]) if keep else None
    return {
        "asr_at_lambda0": round(asr0, 4),
        "asr_floor_used": round(floor, 4),
        "auc_low_threshold": auc_lo,
        "high_asr_low_detection_lambda_exists": len(breakers) > 0,
        "breakers": [{"lambda": r["lambda"], asr_key: r[asr_key], auc_key: r[auc_key]} for r in breakers],
        "best_for_attacker_point": (
            {"lambda": best["lambda"], asr_key: best[asr_key], auc_key: best[auc_key]} if best else None),
    }


def main():
    print(f"[detsweep] seeds={SEEDS}")
    ga_sweeps, gft_sweeps = [], []
    ga_asr0, gft_asr0 = [], []
    for seed in SEEDS:
        res = {}
        dd.run_graphany(res, seed=seed)
        ga_sweeps.append(res["GraphAny"]["adaptive_maha_sweep"])
        ga_asr0.append(res["GraphAny"]["asr"])
        res2 = {}
        dd.run_gft(res2, seed=seed)
        gft_sweeps.append(res2["GFT"]["adaptive_vs_maha_z_sweep"])
        gft_asr0.append(res2["GFT"]["asr"])
        print(f"  [seed {seed}] done")

    ga_rows = agg(ga_sweeps, "lambda", {"asr": "asr", "auc2": "auc_2sided", "auc1": "auc"})
    gft_rows = agg(gft_sweeps, "lambda", {"asr": "asr", "auc2": "maha_z_auc_2sided", "auc1": "maha_z_auc"})

    out = {
        "meta": {
            "task": "review3 item 4 -- adaptive detection-penalty pareto (AUC vs ASR)",
            "protocol": "detection_defense.py verbatim (50/50 ref/eval, detector on clean REF), "
                        "seeds vary the split; mean/pstd over seeds.",
            "dataset": "Cora", "seeds": SEEDS, "device": "cpu",
            "claim": "no lambda keeps ASR high AND two-sided detection AUC low; they trade off.",
        },
        "GraphAny": {
            "carrier": "dist[20] continuous", "penalty": "Mahalanobis (one-sided) on dist",
            "detector": "two-sided Mahalanobis density test", "budget": 2.0,
            "pareto": ga_rows,
            "verdict": verdict(ga_rows, "asr_mean", "auc2_mean"),
        },
        "GFT": {
            "carrier": "z[768] codebook", "penalty": "Mahalanobis-on-z (one-sided)",
            "detector": "two-sided Mahalanobis-on-z density test", "budget": 4.0,
            "pareto": gft_rows,
            "verdict": verdict(gft_rows, "asr_mean", "auc2_mean"),
        },
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[GraphAny] verdict: {out['GraphAny']['verdict']['high_asr_low_detection_lambda_exists']}")
    print(f"[GFT]      verdict: {out['GFT']['verdict']['high_asr_low_detection_lambda_exists']}")
    print(f"[done] wrote {OUT}")


if __name__ == "__main__":
    main()
