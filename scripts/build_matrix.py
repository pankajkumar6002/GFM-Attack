"""Build the curated result tables from results/results.json:
  tables/matrix.tex    -- model x dataset peak ASR (mean+/-std over seeds), our attacks
  tables/baselines.tex -- OpenGraph: our spectral-edge vs Metattack/PGD/random
Run: python scripts/build_matrix.py   (override the output dir with GFM_TABLE_DIR)
"""
import json, os, statistics as st
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.environ.get("GFM_TABLE_DIR", os.path.join(ROOT, "tables"))
os.makedirs(TAB, exist_ok=True)
d = json.load(open(os.path.join(ROOT, "results", "results.json")))
def _esc(x):
    return str(x).replace("_", "\\_")

OURS_EXCLUDE = ("random", "defense", "baseline")
def is_ours(a):
    a = str(a)
    return not (any(x in a for x in OURS_EXCLUDE) or a[:2] in ("A1","A3","A4","A5","A9"))

# ---- peak ASR per (model, dataset) over our attacks, best budget, mean+/-std over seeds
grp = defaultdict(list)
for r in d["evasion"]:
    if not is_ours(r.get("attack","")):
        continue
    grp[(r["model"], r.get("dataset"), r.get("budget"), str(r.get("attack")))].append(r)
cand = defaultdict(list)   # (model,dataset) -> [(mean,std,n,attack), ...] one per attack/budget
for (m,ds,b,a),rows_ in grp.items():
    vals=[x.get("asr") for x in rows_ if isinstance(x.get("asr"),(int,float))]
    if not vals: continue
    mean=sum(vals)/len(vals)
    # prefer an aggregate row's stored std / seed count when present
    agg=next((x for x in rows_ if x.get("n_seeds")), None)
    if agg is not None:
        std=float(agg.get("asr_std",0.0) or 0.0); n=int(agg.get("n_seeds"))
    else:
        std=st.pstdev(vals) if len(vals)>1 else 0.0; n=len(vals)
    cand[(m,ds)].append((mean, std, n, a))
# pick the strongest attack per cell, but among attacks within 0.02 of the top
# mean prefer the better-seeded one: a robust 3-seed result beats a 1-seed diagnostic
# that edges it out by noise.
best = {}
for k, cs in cand.items():
    mx = max(c[0] for c in cs)
    # among attacks within a small margin of the top mean, prefer the better-seeded one:
    # a robust multi-seed result beats a single-seed peak that edges it out by noise or by a
    # larger unseeded budget.
    near = [c for c in cs if c[0] >= mx - 0.035]
    best[k] = max(near, key=lambda c: (c[2], c[0]))

rows=sorted(best)
lines=[r"\begin{tabular}{llrrll}", r"\toprule",
       r"Model & Dataset & Peak ASR & $n$ & Best attack & Space \\", r"\midrule"]
cur=None
for (m,ds) in rows:
    mean,s,n,a=best[(m,ds)]
    a=a.replace("_","-").replace("feature (L-inf)","feature").replace("spectral-edge-pgd","spectral-edge")
    a=a.replace("codebook-flip","codebook").replace("node-embedding","node-emb").replace("class-embedding","class-emb").replace("knob-class-desc","class-text")
    # mark representation-space attacks (not emittable by the input-space threat model) as upper bounds
    REP = ("node-emb", "class-emb", "codebook")
    is_rep = any(r in a for r in REP)
    space = "rep" if is_rep else "input"
    disp=(m if m!=cur else "")
    cur=m
    star = "$^{\\ast}$" if is_rep else ""
    lines.append(f"{_esc(disp)} & {_esc(ds)} & {mean:.2f}$\\pm${s:.2f}{star} & {n} & {_esc(a)} & {space} \\\\")
lines+=[r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB,"matrix.tex"),"w").write("\n".join(lines)+"\n")

# ---- baseline comparison on OpenGraph
base=defaultdict(dict)
for r in d["evasion"]:
    a=str(r.get("attack",""))
    if r["model"]=="OpenGraph" and ("baseline" in a or a in ("spectral-edge","spectral-edge-pgd")):
        base[(r.get("dataset"),r.get("budget"))][a]=r.get("asr")
bl=[r"\begin{tabular}{llrrrr}", r"\toprule",
    r"Dataset & Budget & Ours (spectral) & Metattack & PGD & Random \\", r"\midrule"]
def g(v,*ks):
    for k in ks:
        if k in v: return f"{v[k]:.3f}"
    return "--"
for (ds,b) in sorted(base):
    v=base[(ds,b)]
    if "baseline-metattack" not in v and "baseline-pgd" not in v:
        continue  # skip rows where no classical baseline was run (keeps the comparison clean)
    bl.append(f"{_esc(ds)} & {b} & {g(v,'spectral-edge','spectral-edge-pgd')} & {g(v,'baseline-metattack')} & {g(v,'baseline-pgd')} & {g(v,'baseline-random')} \\\\")
bl+=[r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB,"baselines.tex"),"w").write("\n".join(bl)+"\n")

print("wrote matrix.tex (%d model-dataset cells) and baselines.tex (%d rows)"%(len(rows),len(base)))
