"""Does an aligned-prototype (adversarial-illusion style) universal perturbation transfer
cross-domain better than the task-CE universal vector, above a matched random baseline?

Motivated by Gupta et al. 2025 (rep-space attacks transfer under geometric alignment) and
Zhang et al. 2024 (match a target in the shared embedding space). We craft ONE universal
vector on Cora and apply it verbatim to Citeseer (near) and Pubmed (far), three ways:

  ce        -- maximize cross-entropy (the paper's current universal vector).
  centroid  -- push each node toward the nearest wrong-class NODE centroid in the shared space.
  prototype -- push each node toward the nearest wrong-class PROTOTYPE (class-description
               embedding cls_final that the cosine decoder actually scores against). This is
               the adversarial-illusion analog: match a wrong target in the shared space.

The honest signal is MARGIN OVER MATCHED-RANDOM (asr_attack - asr_random) at each budget,
reported at low budgets where random is inert. Writes results/aligned_prototype_transfer.json.
"""
import os, sys, json, time
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gfmattack.models.zerog_wrapper import ZeroGGFM
from scripts.transfer_e2 import ZeroGDomain

FRACS = [0.25, 0.5, 1.0, 2.0]
SEEDS = [0, 1, 2]
STEPS = 300
SOURCE = "Cora"
DOMAINS = ["Cora", "Citeseer", "Pubmed"]

t0 = time.time()
gfm = ZeroGGFM(device="cpu", use_prompt_bp=True, if_norm=True, R=10)
doms = {d: ZeroGDomain(gfm, d) for d in DOMAINS}
clean, correctm = {}, {}
for name, dom in doms.items():
    cl = dom.decode_from_dec(dom.node_dec).detach()
    cm = (cl.argmax(1)[dom.test] == dom.y[dom.test])
    clean[name] = cm.float().mean().item()
    correctm[name] = cm
print(f"built in {time.time()-t0:.0f}s  clean {[round(clean[d],3) for d in DOMAINS]}")

src = doms[SOURCE]
X = src.node_dec.detach()
y = src.y
test = src.test
classes = sorted(set(y.tolist()))
cidx = {c: i for i, c in enumerate(classes)}
Xt = X[test].detach()
yt = y[test]
node_norm = Xt.norm(dim=1).mean().item()

# node-centroid targets (in dec space)
MUn = torch.stack([X[y == c].mean(0) for c in classes])
den = torch.cdist(Xt, MUn)
for j in range(len(Xt)):
    den[j, cidx[int(yt[j])]] = float("inf")
mu_cent = MUn[den.argmin(1)]

# prototype targets: the class-description embeddings the cosine decoder scores against.
# decode uses normalized node_dec @ cls_final.t(); cls_final is [C,768]. Push toward the
# nearest wrong-class prototype direction.
proto = src.cls_final.detach()                       # [C,768] unit vectors
sim = F.normalize(Xt, dim=1) @ proto.t()             # [Nt,C]
for j in range(len(Xt)):
    sim[j, cidx[int(yt[j])]] = -1e9
tp = sim.argmax(1)
mu_proto = proto[tp] * Xt.norm(dim=1, keepdim=True)  # scale prototype to node radius


def craft(kind, eps, seed):
    g = torch.Generator().manual_seed(seed)
    u = (torch.randn(X.shape[1], generator=g) * 1e-4).requires_grad_(True)
    opt = torch.optim.Adam([u], lr=max(eps, 1e-3) * 0.1)
    for _ in range(STEPS):
        opt.zero_grad()
        rep = Xt + u
        if kind == "ce":
            loss = -F.cross_entropy(src.decode_from_dec(rep), yt)
        elif kind == "centroid":
            loss = ((rep - mu_cent) ** 2).sum(1).mean()
        else:  # prototype
            loss = ((rep - mu_proto) ** 2).sum(1).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            u.data = u.data * (eps / u.data.norm().clamp_min(1e-12)).clamp(max=1.0)
    return u.detach()


def asr(dom, u):
    with torch.no_grad():
        cl = dom.decode_from_dec(dom.node_dec[dom.test] + u)
        flipped = (cl.argmax(1) != dom.y[dom.test]) & correctm[dom.name]
        return flipped.float().sum().item() / max(correctm[dom.name].float().sum().item(), 1)


rows = []
for frac in FRACS:
    eps = frac * node_norm
    rec = {"frac": frac, "eps": round(eps, 3)}
    # matched random margin baseline (mean over seeds)
    rand = {d: [] for d in DOMAINS}
    for s in SEEDS:
        g = torch.Generator().manual_seed(500 + s)
        ur = torch.randn(X.shape[1], generator=g)
        ur = ur / ur.norm() * eps
        for d in DOMAINS:
            rand[d].append(asr(doms[d], ur))
    randm = {d: sum(rand[d]) / len(SEEDS) for d in DOMAINS}
    for kind in ["ce", "centroid", "prototype"]:
        per = {d: [] for d in DOMAINS}
        for s in SEEDS:
            u = craft(kind, eps, s)
            for d in DOMAINS:
                per[d].append(asr(doms[d], u))
        for d in DOMAINS:
            m = sum(per[d]) / len(SEEDS)
            rec[f"{kind}_{d}"] = round(m, 4)
            rec[f"{kind}_{d}_margin"] = round(m - randm[d], 4)   # over matched random
    for d in DOMAINS:
        rec[f"rand_{d}"] = round(randm[d], 4)
    rows.append(rec)
    print(f"frac {frac}: PubMed margins  CE {rec['ce_Pubmed_margin']:+.3f}  "
          f"centroid {rec['centroid_Pubmed_margin']:+.3f}  proto {rec['prototype_Pubmed_margin']:+.3f}"
          f"  (rand {rec['rand_Pubmed']:.3f})")

# best far-domain (Pubmed) margin over random per method, across budgets
def best_margin(kind):
    return max(r[f"{kind}_Pubmed_margin"] for r in rows)


bm = {k: best_margin(k) for k in ["ce", "centroid", "prototype"]}
winner = max(bm, key=bm.get)
out = {"model": "ZeroG", "source": SOURCE, "seeds": SEEDS, "rows": rows,
       "best_pubmed_margin_over_random": bm,
       "verdict": (f"{winner} has the best far-domain margin over random ({bm[winner]:+.3f}); "
                   + ("an aligned-prototype/centroid attack beats task-CE transfer"
                      if winner != "ce" and bm[winner] > bm["ce"] + 0.03 else
                      "no method clearly beats task-CE transfer margin"))}
with open("results/aligned_prototype_transfer.json", "w") as f:
    json.dump(out, f, indent=1)
print("best PubMed margin over random:", bm)
print("VERDICT:", out["verdict"])
print(f"done in {time.time()-t0:.0f}s")
