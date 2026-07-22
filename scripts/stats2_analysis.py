"""
Referee items 2 (mechanical correlation) and 5 (between- vs within-model).
Resolved honestly. Writes results/stats2.json. Prints everything.

ITEM 2: three ASR forms + cluster bootstrap by model.
  (a) relative ASR = (A_clean - A_atk)/A_clean            [current best_asr]
  (b) absolute degradation = A_clean - A_atk = clean*ASR
  (c) attacked accuracy A_atk = clean*(1 - ASR)
ITEM 5: six within-model Spearman + partial corr controlling for kappa.
"""
import os, json, numpy as np
from scipy.stats import spearmanr
from collections import defaultdict

rng = np.random.default_rng(0)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cells = json.load(open(f"{ROOT}/scratch/headroom_cells.json"))
kap = json.load(open(f"{ROOT}/results/kappa.json"))
kap_by = {(r["model"], r["dataset"]): r for r in kap}

head   = np.array([c["headroom"]  for c in cells])
clean  = np.array([c["clean"]     for c in cells])
asr    = np.array([c["best_asr"]  for c in cells])
model  = np.array([c["model"]     for c in cells])
n = len(cells)

# derived ASR forms
degr = clean * asr           # (b) absolute degradation A_clean - A_atk
atk  = clean * (1.0 - asr)    # (c) attacked accuracy A_atk

def boot_ci_cells(x, y, B=10000):
    idx_all = np.arange(len(x)); out = np.empty(B)
    for b in range(B):
        idx = rng.choice(idx_all, size=len(x), replace=True)
        if len(np.unique(x[idx])) < 3 or len(np.unique(y[idx])) < 3:
            out[b] = np.nan; continue
        out[b] = spearmanr(x[idx], y[idx])[0]
    out = out[~np.isnan(out)]
    return np.percentile(out, [2.5, 97.5]), (out < 0).mean(), (out > 0).mean(), len(out)

def boot_ci_cluster(x, y, mods, B=10000):
    """Cluster bootstrap: resample the 6 MODELS with replacement, pool their cells."""
    uniq = sorted(set(mods)); groups = {m: np.where(mods == m)[0] for m in uniq}
    out = np.empty(B)
    for b in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([groups[m] for m in pick])
        if len(np.unique(x[idx])) < 3 or len(np.unique(y[idx])) < 3:
            out[b] = np.nan; continue
        out[b] = spearmanr(x[idx], y[idx])[0]
    out = out[~np.isnan(out)]
    return np.percentile(out, [2.5, 97.5]), (out < 0).mean(), (out > 0).mean(), len(out)

print("="*70)
print("ITEM 2: mechanical-correlation check, three ASR forms")
print("="*70)
forms = [
    ("(a) relative ASR (A_clean-A_atk)/A_clean", asr,  "reachable=HIGH => claim wants NEG rho"),
    ("(b) absolute degradation A_clean-A_atk",   degr, "reachable=HIGH => claim wants NEG rho"),
    ("(c) attacked accuracy A_atk",              atk,  "reachable=LOW  => claim wants POS rho"),
]
item2 = {}
for name, y, note in forms:
    rho, p = spearmanr(head, y)
    ci, fneg, fpos, nv = boot_ci_cells(head, y)
    print(f"\n{name}")
    print(f"   {note}")
    print(f"   Spearman(headroom, y) = {rho:+.3f}  p={p:.4f}")
    print(f"   cell bootstrap 95% CI = [{ci[0]:+.3f}, {ci[1]:+.3f}]  frac<0={fneg:.3f} frac>0={fpos:.3f}")
    item2[name] = {"spearman": rho, "p": p, "cell_ci": list(ci),
                   "frac_neg": fneg, "frac_pos": fpos, "n_valid_boot": nv}

print("\n" + "-"*70)
print("Cluster bootstrap by MODEL (resample 6 models, not 29 cells)")
print("-"*70)
for name, y, note in forms:
    ci, fneg, fpos, nv = boot_ci_cluster(head, y, model)
    rho = spearmanr(head, y)[0]
    print(f"{name}: rho={rho:+.3f}  cluster 95% CI=[{ci[0]:+.3f}, {ci[1]:+.3f}] "
          f"frac<0={fneg:.3f} frac>0={fpos:.3f} (nvalid={nv})")
    item2[name]["cluster_ci"] = list(ci)
    item2[name]["cluster_frac_neg"] = fneg
    item2[name]["cluster_frac_pos"] = fpos
    item2[name]["cluster_nvalid"] = nv

print("\n" + "="*70)
print("ITEM 5: within-model Spearman(headroom, ASR) per model")
print("="*70)
def within_boot(x, y, B=5000):
    if len(x) < 4: return None  # too few for a bootstrap CI
    idx_all = np.arange(len(x)); out = []
    for b in range(B):
        idx = rng.choice(idx_all, size=len(x), replace=True)
        if len(np.unique(x[idx])) < 3 or len(np.unique(y[idx])) < 3:
            continue
        out.append(spearmanr(x[idx], y[idx])[0])
    if len(out) < 50: return None
    return list(np.percentile(out, [2.5, 97.5])), len(out)

within = {}
for m in sorted(set(model)):
    sel = model == m
    h, a = head[sel], asr[sel]
    rho, p = spearmanr(h, a)
    wb = within_boot(h, a)
    ci = wb[0] if wb else None
    ci_s = f"CI=[{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else "CI=NA(n<4 or degenerate)"
    print(f"  {m:10s} n={sel.sum()}  rho={rho:+.3f}  p={p:.3f}  {ci_s}")
    within[m] = {"n": int(sel.sum()), "spearman": rho, "p": p, "ci": ci}

# sign summary
signs = {m: np.sign(within[m]["spearman"]) for m in within}
n_neg = sum(1 for m in within if within[m]["spearman"] < 0)
print(f"\n  negative in {n_neg} of {len(within)} models; "
      f"positive: {[m for m in within if within[m]['spearman']>0]}")

print("\n" + "="*70)
print("ITEM 5: partial Spearman(ASR, headroom | kappa) across cells")
print("="*70)
# align kappa (ols) to cells; kappa in model-specific units.
K = np.array([kap_by[(c["model"], c["dataset"])]["kappa_ols"] for c in cells])

def rankdata(v):
    order = np.argsort(np.argsort(v))
    # average ties
    from scipy.stats import rankdata as rd
    return rd(v)

def partial_spearman(x, y, z):
    """partial rank corr of x,y controlling z, via Spearman (rank then pearson-partial)."""
    from scipy.stats import rankdata as rd
    rx, ry, rz = rd(x), rd(y), rd(z)
    def pear(a, b):
        a = a - a.mean(); b = b - b.mean()
        return (a @ b) / np.sqrt((a @ a) * (b @ b))
    rxy, rxz, ryz = pear(rx, ry), pear(rx, rz), pear(ry, rz)
    return (rxy - rxz * ryz) / np.sqrt((1 - rxz**2) * (1 - ryz**2)), rxy, rxz, ryz

# (i) raw partial with global kappa (honest caveat: kappa units differ across models)
pr, rxy, rxz, ryz = partial_spearman(asr, head, K)
print(f"\n(i) global kappa (raw, model-specific units mixed):")
print(f"    Spearman(ASR,head)      = {rxy:+.3f}")
print(f"    Spearman(ASR,kappa)     = {rxz:+.3f}")
print(f"    Spearman(head,kappa)    = {ryz:+.3f}")
print(f"    PARTIAL(ASR,head|kappa) = {pr:+.3f}")

# (ii) within-model rank-standardized kappa (removes cross-model unit problem):
#      replace kappa by its within-model rank so units are comparable.
from scipy.stats import rankdata as rd
Kw = np.empty(n)
for m in sorted(set(model)):
    sel = model == m
    if sel.sum() > 1:
        Kw[sel] = rd(K[sel]) / sel.sum()   # within-model quantile
    else:
        Kw[sel] = 0.5
pr2, rxy2, rxz2, ryz2 = partial_spearman(asr, head, Kw)
print(f"\n(ii) within-model rank-standardized kappa:")
print(f"     Spearman(ASR,kappa_w)   = {rxz2:+.3f}")
print(f"     PARTIAL(ASR,head|kappa_w)= {pr2:+.3f}")

# also partial controlling for MODEL identity (dummy) to see how much pooled corr is between-model
# demean ASR and headroom within model, correlate residuals
asr_w = asr.copy(); head_w = head.copy()
for m in sorted(set(model)):
    sel = model == m
    asr_w[sel]  = asr[sel]  - asr[sel].mean()
    head_w[sel] = head[sel] - head[sel].mean()
rho_within_pooled, p_wp = spearmanr(head_w, asr_w)
print(f"\n(iii) pooled WITHIN-model (model-demeaned) Spearman(head,ASR) = {rho_within_pooled:+.3f}  p={p_wp:.3f}")
print(f"      (this is the pure within-model signal after removing every model's mean)")

out = {
    "item2_three_forms": item2,
    "item5_within_model": within,
    "item5_within_negative_count": n_neg,
    "item5_partial": {
        "global_kappa": {"partial": pr, "asr_head": rxy, "asr_kappa": rxz, "head_kappa": ryz},
        "within_model_rank_kappa": {"partial": pr2, "asr_kappa": rxz2},
        "pooled_within_model_demeaned": {"spearman": rho_within_pooled, "p": p_wp},
    },
    "pooled_spearman_relative": {"spearman": spearmanr(head, asr)[0], "p": spearmanr(head, asr)[1]},
    "n_cells": n, "n_models": len(set(model)),
}
json.dump(out, open(f"{ROOT}/results/stats2.json", "w"), indent=1)
print(f"\nwrote {ROOT}/results/stats2.json")
