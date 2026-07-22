"""
Referee item 2/3/4/5 (review2): the headroom law on the REALIZABLE set only.

Realizable per-cell ASR:
  GraphAny        -> feature-Linf attack (input-space)            [best_asr in headroom_cells]
  OpenGraph       -> spectral-edge attack (input-space)           [best_asr]
  AnyGraph (node) -> spectral-edge attack (input-space)           [best_asr]  (4 node-cls cells)
  AnyGraph (link) -> spectral-edge, Recall@20, h=0 by fiat        [best_asr]  (2 cells, handled sep.)
  ZeroG           -> input-space class-text HotFlip               [inputspace_extra.json]
  OFA             -> input-space class-text HotFlip               [inputspace_extra.json]
  GFT             -> EXCLUDED (codebook = rep-space, no realizable input form)

Writes results/stats3.json. Prints everything.
"""
import os, json, numpy as np
from scipy.stats import spearmanr, rankdata

rng = np.random.default_rng(0)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cells = json.load(open(f"{ROOT}/scratch/headroom_cells.json"))
kap   = json.load(open(f"{ROOT}/results/kappa.json"))
inp   = json.load(open(f"{ROOT}/results/inputspace_extra.json"))

kap_by = {(r["model"], r["dataset"]): r for r in kap}
head_by = {(c["model"], c["dataset"]): c["headroom"] for c in cells}

# input-space class-text ASR for ZeroG / OFA
inp_by = {(r["model"], r["dataset"]): r for r in inp
          if r.get("space") == "input" and r.get("realizable")}

# ------- build the realizable set -------
# link cells (Recall@20, h=0 by fiat): AnyGraph p2p / products_home (C == null)
LINK = {("AnyGraph", "p2p-Gnutella06"), ("AnyGraph", "products_home")}

realiz = []   # non-link realizable cells
link_rows = []
for c in cells:
    key = (c["model"], c["dataset"])
    m = c["model"]
    if m == "GFT":
        continue  # rep-space codebook only
    if m in ("GraphAny", "OpenGraph", "AnyGraph"):
        asr = c["best_asr"]                # feature-Linf / spectral-edge = input-space
        h   = c["headroom"]
        carrier = "feature-Linf" if m == "GraphAny" else "spectral-edge"
    elif m in ("ZeroG", "OFA"):
        if key not in inp_by:
            continue                       # no input-space number -> drop (e.g. ZeroG Cora, OFA Cora)
        asr = inp_by[key]["asr"]           # class-text HotFlip, input-space
        h   = c["headroom"]
        carrier = "classtext-hotflip"
    else:
        continue
    row = {"model": m, "dataset": c["dataset"], "headroom": h,
           "asr": asr, "carrier": carrier,
           "kappa_ols": kap_by[key]["kappa_ols"] if key in kap_by else np.nan}
    if key in LINK:
        row["headroom"] = 0.0             # h = 0 by fiat for the link task
        row["metric"] = "recall@20"
        link_rows.append(row)
    else:
        row["metric"] = "accuracy"
        realiz.append(row)

def arr(rows, k): return np.array([r[k] for r in rows])

print("="*72)
print("REALIZABLE SET (no link cells)")
print("="*72)
for r in realiz:
    print(f"  {r['model']:10s} {r['dataset']:16s} h={r['headroom']:+.3f} "
          f"ASR={r['asr']:.3f}  {r['carrier']}")
print("  LINK cells (h=0 fiat, Recall@20):")
for r in link_rows:
    print(f"  {r['model']:10s} {r['dataset']:16s} h={r['headroom']:+.3f} "
          f"ASR={r['asr']:.3f}  {r['carrier']}")

# ---------- bootstrap helpers ----------
def boot_ci(x, y, B=10000):
    idx = np.arange(len(x)); out = []
    for _ in range(B):
        s = rng.choice(idx, len(x), replace=True)
        if len(np.unique(x[s])) < 3 or len(np.unique(y[s])) < 3:
            continue
        out.append(spearmanr(x[s], y[s])[0])
    out = np.array(out)
    return np.percentile(out, [2.5, 97.5]), (out < 0).mean(), len(out)

def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    def pear(a, b):
        a = a - a.mean(); b = b - b.mean()
        return (a @ b) / np.sqrt((a @ a) * (b @ b))
    rxy, rxz, ryz = pear(rx, ry), pear(rx, rz), pear(ry, rz)
    return (rxy - rxz*ryz) / np.sqrt((1 - rxz**2) * (1 - ryz**2)), rxy, rxz, ryz

def boot_partial_ci(x, y, z, B=10000):
    idx = np.arange(len(x)); out = []
    for _ in range(B):
        s = rng.choice(idx, len(x), replace=True)
        try:
            if len(np.unique(x[s])) < 3 or len(np.unique(y[s])) < 3 or len(np.unique(z[s])) < 3:
                continue
            p = partial_spearman(x[s], y[s], z[s])[0]
            if np.isfinite(p):
                out.append(p)
        except Exception:
            continue
    out = np.array(out)
    return np.percentile(out, [2.5, 97.5]), (out < 0).mean(), len(out)

# ---------- ITEM 2/17: pooled realizable Spearman ----------
print("\n" + "="*72)
print("ITEM: Spearman(headroom, realizable ASR)")
print("="*72)

hx = arr(realiz, "headroom"); ax = arr(realiz, "asr")
rho, p = spearmanr(hx, ax)
ci, fneg, nb = boot_ci(hx, ax)
print(f"\nNO link cells:  N={len(realiz)}  Spearman={rho:+.3f}  p={p:.4f}")
print(f"                boot 95% CI=[{ci[0]:+.3f},{ci[1]:+.3f}]  frac<0={fneg:.3f}")

all_rows = realiz + link_rows
hx2 = arr(all_rows, "headroom"); ax2 = arr(all_rows, "asr")
rho2, p2 = spearmanr(hx2, ax2)
ci2, fneg2, nb2 = boot_ci(hx2, ax2)
print(f"\nWITH link cells (h=0 fiat, mixed metric):  N={len(all_rows)}  "
      f"Spearman={rho2:+.3f}  p={p2:.4f}")
print(f"                boot 95% CI=[{ci2[0]:+.3f},{ci2[1]:+.3f}]  frac<0={fneg2:.3f}")
print(f"\n(old pooled MIXED/unrealizable set was -0.53 on N=29)")

# ---------- within-model per model ----------
print("\n" + "="*72)
print("ITEM: within-model Spearman(headroom, realizable ASR)")
print("="*72)
models = sorted(set(r["model"] for r in realiz))
within = {}
for m in models:
    rows = [r for r in realiz if r["model"] == m]
    if len(rows) < 2:
        print(f"  {m:10s} n={len(rows)}  (excluded from within-model test)")
        within[m] = {"n": len(rows), "spearman": None}
        continue
    h = arr(rows, "headroom"); a = arr(rows, "asr")
    r_, p_ = spearmanr(h, a)
    print(f"  {m:10s} n={len(rows)}  rho={r_:+.3f}  p={p_:.3f}")
    within[m] = {"n": len(rows), "spearman": float(r_), "p": float(p_)}

# ---------- POWERED within-model permutation test ----------
print("\n" + "="*72)
print("ITEM: adequately-powered within-model test")
print("permutation on within-model ranks (permute headroom within each model)")
print("="*72)

# statistic: pooled within-model rank correlation.
# within each model rank headroom & ASR, center ranks, pool residuals, Pearson.
def pooled_within_stat(rows_by_model):
    hx_res, ax_res = [], []
    for rows in rows_by_model:
        if len(rows) < 2:
            continue
        h = arr(rows, "headroom"); a = arr(rows, "asr")
        rh = rankdata(h); ra = rankdata(a)
        hx_res.append(rh - rh.mean()); ax_res.append(ra - ra.mean())
    H = np.concatenate(hx_res); A = np.concatenate(ax_res)
    denom = np.sqrt((H @ H) * (A @ A))
    return (H @ A) / denom if denom > 0 else 0.0

usable = [[r for r in realiz if r["model"] == m]
          for m in models if len([r for r in realiz if r["model"] == m]) >= 2]
obs = pooled_within_stat(usable)
print(f"\nobserved pooled within-model rank corr = {obs:+.4f}  "
      f"(models used: {[u[0]['model'] for u in usable]})")

B = 10000
null = np.empty(B)
for b in range(B):
    perm = []
    for rows in usable:
        h = arr(rows, "headroom"); a = arr(rows, "asr")
        hp = rng.permutation(h)
        perm.append([{"headroom": hh, "asr": aa} for hh, aa in zip(hp, a)])
    null[b] = pooled_within_stat(perm)
# one-sided (claim: lower headroom -> higher ASR, i.e. NEG corr) and two-sided
p_one = (null <= obs).mean()
p_two = (np.abs(null) >= abs(obs)).mean()
print(f"permutation p (one-sided, obs more negative) = {p_one:.4f}")
print(f"permutation p (two-sided)                     = {p_two:.4f}")
print(f"null mean={null.mean():+.4f}  null sd={null.std():.4f}")

# also: same permutation stat WITH link cells folded into AnyGraph
usable_link = []
for m in models:
    rows = [r for r in realiz if r["model"] == m]
    if m == "AnyGraph":
        rows = rows + link_rows
    if len(rows) >= 2:
        usable_link.append(rows)
obs_l = pooled_within_stat(usable_link)
null_l = np.empty(B)
for b in range(B):
    perm = []
    for rows in usable_link:
        h = arr(rows, "headroom"); a = arr(rows, "asr")
        hp = rng.permutation(h)
        perm.append([{"headroom": hh, "asr": aa} for hh, aa in zip(hp, a)])
    null_l[b] = pooled_within_stat(perm)
p_one_l = (null_l <= obs_l).mean()
print(f"\n[with link cells in AnyGraph] obs={obs_l:+.4f}  one-sided p={p_one_l:.4f}")

# ---------- partial Spearman controlling kappa (realizable set) ----------
print("\n" + "="*72)
print("ITEM: partial Spearman(ASR, headroom | kappa)  on realizable set")
print("="*72)
# kappa available for all realizable carriers? ZeroG/OFA kappa is the emb-L2 (rep-space)
# carrier gain, NOT the class-text one (not separately measured). Use it as the model's
# alignment carrier gain proxy; note the caveat.
Kx = arr(realiz, "kappa_ols")
mask = np.isfinite(Kx)
hxm, axm, Kxm = hx[mask], ax[mask], Kx[mask]
pr, rxy, rxz, ryz = partial_spearman(axm, hxm, Kxm)
pci, pneg, pnb = boot_partial_ci(axm, hxm, Kxm)
print(f"\nN={mask.sum()}")
print(f"  Spearman(ASR,head)       = {rxy:+.3f}")
print(f"  Spearman(ASR,kappa)      = {rxz:+.3f}")
print(f"  Spearman(head,kappa)     = {ryz:+.3f}")
print(f"  PARTIAL(ASR,head|kappa)  = {pr:+.3f}   boot 95% CI=[{pci[0]:+.3f},{pci[1]:+.3f}]  frac<0={pneg:.3f}")
print(f"  (old mixed-set partial was -0.60 on N=29)")

# with link cells
Kx2 = arr(all_rows, "kappa_ols"); mask2 = np.isfinite(Kx2)
pr_l, rxy_l, rxz_l, ryz_l = partial_spearman(ax2[mask2], hx2[mask2], Kx2[mask2])
pci_l, pneg_l, _ = boot_partial_ci(ax2[mask2], hx2[mask2], Kx2[mask2])
print(f"\n[with link cells] N={mask2.sum()}  PARTIAL={pr_l:+.3f}  CI=[{pci_l[0]:+.3f},{pci_l[1]:+.3f}]")

# ---------- per-model kappa + ASR-vs-kappa / ASR-vs-headroom ----------
print("\n" + "="*72)
print("ITEM: per-model kappa (Table 1 column) + realizable ASR correlations")
print("="*72)
per_model = {}
for m in sorted(set(r["model"] for r in (realiz + link_rows))):
    ks = [kap_by[(r["model"], r["dataset"])]["kappa_ols"]
          for r in (realiz + link_rows) if r["model"] == m]
    asrs = [r["asr"] for r in (realiz + link_rows) if r["model"] == m]
    heads = [r["headroom"] for r in (realiz + link_rows) if r["model"] == m]
    per_model[m] = {
        "kappa_median": float(np.median(ks)),
        "kappa_mean": float(np.mean(ks)),
        "mean_realiz_asr": float(np.mean(asrs)),
        "mean_headroom": float(np.mean(heads)),
        "n_cells": len(asrs),
        "carrier": ("feature-Linf" if m=="GraphAny" else
                    "spectral-edge" if m in ("OpenGraph","AnyGraph") else
                    "classtext-hotflip"),
    }
    print(f"  {m:10s} kappa_med={per_model[m]['kappa_median']:7.3f} "
          f"kappa_mean={per_model[m]['kappa_mean']:7.3f}  "
          f"mean_ASR={per_model[m]['mean_realiz_asr']:.3f}  "
          f"mean_head={per_model[m]['mean_headroom']:+.3f}  ({per_model[m]['carrier']})")

# between-model correlations (n = #models). units mixed across carriers -> caveat.
mm = sorted(per_model.keys())
kv = np.array([per_model[m]["kappa_median"] for m in mm])
av = np.array([per_model[m]["mean_realiz_asr"] for m in mm])
hv = np.array([per_model[m]["mean_headroom"] for m in mm])
rk, pk = spearmanr(av, kv)
rh_, ph_ = spearmanr(av, hv)
print(f"\nBetween-model (n={len(mm)}):")
print(f"  Spearman(mean realiz ASR, per-model kappa) = {rk:+.3f}  p={pk:.3f}  (mixed units)")
print(f"  Spearman(mean realiz ASR, mean headroom)   = {rh_:+.3f}  p={ph_:.3f}")

# cell-level: assign each cell its model kappa, Spearman across realizable cells
Kcell = np.array([per_model[r["model"]]["kappa_median"] for r in realiz])
rkc, pkc = spearmanr(ax, Kcell)
print(f"\nCell-level (N={len(realiz)}, per-model kappa assigned to each cell):")
print(f"  Spearman(realiz ASR, kappa)    = {rkc:+.3f}  p={pkc:.4f}")
print(f"  Spearman(realiz ASR, headroom) = {spearmanr(ax, hx)[0]:+.3f}")

# ---------- write ----------
out = {
    "realizable_set": {
        "n_no_link": len(realiz),
        "n_with_link": len(all_rows),
        "excluded": "GFT (codebook rep-space); ZeroG Cora & OFA Cora (no input-space number)",
        "cells": [{"model": r["model"], "dataset": r["dataset"], "headroom": r["headroom"],
                   "asr": r["asr"], "carrier": r["carrier"], "metric": r["metric"]}
                  for r in (realiz + link_rows)],
    },
    "pooled_spearman_realizable": {
        "no_link":  {"N": len(realiz), "spearman": float(rho), "p": float(p),
                     "boot_ci": list(ci), "frac_neg": float(fneg)},
        "with_link": {"N": len(all_rows), "spearman": float(rho2), "p": float(p2),
                      "boot_ci": list(ci2), "frac_neg": float(fneg2)},
        "old_mixed_set": {"N": 29, "spearman": -0.528},
    },
    "within_model_realizable": within,
    "powered_within_model_permutation": {
        "statistic": "pooled within-model rank correlation",
        "models_used": [u[0]["model"] for u in usable],
        "observed": float(obs),
        "p_one_sided_neg": float(p_one),
        "p_two_sided": float(p_two),
        "null_mean": float(null.mean()), "null_sd": float(null.std()),
        "B": B,
        "with_link_cells": {"observed": float(obs_l), "p_one_sided_neg": float(p_one_l)},
    },
    "partial_spearman_controlling_kappa": {
        "no_link": {"N": int(mask.sum()), "partial": float(pr),
                    "boot_ci": list(pci), "frac_neg": float(pneg),
                    "asr_head": float(rxy), "asr_kappa": float(rxz), "head_kappa": float(ryz)},
        "with_link": {"N": int(mask2.sum()), "partial": float(pr_l), "boot_ci": list(pci_l)},
        "old_mixed_set_partial": -0.60,
        "caveat": "ZeroG/OFA kappa is the emb-L2 rep-space carrier gain, not the class-text gain (not separately measured).",
    },
    "per_model_kappa": per_model,
    "asr_kappa_headroom_between_model": {
        "n_models": len(mm),
        "spearman_asr_kappa": float(rk), "p_asr_kappa": float(pk),
        "spearman_asr_headroom": float(rh_), "p_asr_headroom": float(ph_),
        "units_caveat": "kappa units differ across carriers (edge-frac / feat-Linf-eps / emb-L2); cross-model kappa is unit-mixed.",
    },
}
json.dump(out, open(f"{ROOT}/results/stats3.json", "w"), indent=1)
print(f"\nwrote {ROOT}/results/stats3.json")
