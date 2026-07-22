"""Milestone 2: does an Aligned-FDA universal perturbation transfer cross-domain
better than our CE-crafted universal vector (the 0.22 far-domain baseline)?

Protocol matches transfer_e2 Carrier B (decision-space universal node shift, crafted on
Cora, applied verbatim to Citeseer/Pubmed). Only the crafting objective changes:

  CE       -- maximize cross-entropy (our existing universal vector, the 0.22 carrier).
  centroid -- push each node's P-projection toward nearest-wrong-class centroid (Euclidean).
  FDA      -- push toward wrong-class density via Mahalanobis (anisotropic Sigma), away
              from own-class density. The metric is fit on the SOURCE and carries the
              shared-subspace geometry that feature-distribution attacks transfer on.

Class densities are used only during SOURCE crafting; each u is a single 768-d vector applied
verbatim to every domain, so the 7-vs-3 class mismatch never enters the transfer step.

Success: FDA far-domain (Pubmed) ASR strictly above BOTH the CE baseline (~0.22) and the
centroid control, over 3 seeds. Writes results/aligned_fda_transfer.json. CPU (gfm-text).
"""
import os, sys, json, time
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gfmattack.models.zerog_wrapper import ZeroGGFM
from scripts.transfer_e2 import ZeroGDomain

K = 20
LAM = 0.5
STEPS = 300
FRACS = [1.0, 2.0]
SEEDS = [0, 1, 2]
SOURCE = "Cora"
DOMAINS = ["Cora", "Citeseer", "Pubmed"]

t0 = time.time()
gfm = ZeroGGFM(device="cpu", use_prompt_bp=True, if_norm=True, R=10)
doms = {d: ZeroGDomain(gfm, d) for d in DOMAINS}
print(f"built {len(doms)} domains in {time.time()-t0:.0f}s")

# clean acc + correct mask per domain
clean, correctm = {}, {}
for name, dom in doms.items():
    cl = dom.decode_from_dec(dom.node_dec).detach()
    cm = (cl.argmax(1)[dom.test] == dom.y[dom.test])
    clean[name] = cm.float().mean().item()
    correctm[name] = cm
    print(f"  {name:9s} clean_acc {clean[name]:.4f}")

src = doms[SOURCE]
X = src.node_dec.detach()
y = src.y
test = src.test
classes = sorted(set(y.tolist()))
cidx = {c: i for i, c in enumerate(classes)}

# shared subspace P + source class densities
Xn = F.normalize(X, dim=1)
gmean = Xn.mean(0, keepdim=True)
_, _, Vh = torch.linalg.svd(Xn - gmean, full_matrices=False)
P = Vh[:K].t()


def proj(rep):
    return (F.normalize(rep, dim=1) - gmean) @ P


Z = proj(X).detach()
mus, icovs = {}, {}
for c in classes:
    Zc = Z[y == c]
    mu = Zc.mean(0)
    cov = ((Zc - mu).t() @ (Zc - mu)) / (len(Zc) - 1) + 1e-4 * torch.eye(K)
    mus[c] = mu
    icovs[c] = torch.linalg.inv(cov)
MU = torch.stack([mus[c] for c in classes])

Xt = X[test].detach()
yt = y[test]
zt = proj(Xt).detach()
de = ((zt[:, None] - MU[None]) ** 2).sum(-1)
for j in range(len(Xt)):
    de[j, cidx[int(yt[j])]] = float("inf")
tgt = de.argmin(1)
mu_t = MU[tgt]
icov_t = torch.stack([icovs[classes[int(t)]] for t in tgt])
mu_s = torch.stack([mus[int(c)] for c in yt])
icov_s = torch.stack([icovs[int(c)] for c in yt])
node_norm = X[test].norm(dim=1).mean().item()


def maha(z, mu, icov):
    d = (z - mu).unsqueeze(1)
    return (d @ icov @ d.transpose(1, 2)).squeeze(-1).squeeze(-1)


def craft(kind, eps, seed):
    g = torch.Generator().manual_seed(seed)
    u = (torch.randn(X.shape[1], generator=g) * 1e-4).requires_grad_(True)
    opt = torch.optim.Adam([u], lr=max(eps, 1e-3) * 0.1)
    for _ in range(STEPS):
        opt.zero_grad()
        rep = Xt + u
        if kind == "ce":
            loss = -F.cross_entropy(dom_decode(src, rep), yt)
        else:
            z = proj(rep)
            if kind == "centroid":
                loss = ((z - mu_t) ** 2).sum(1).mean()
            else:
                loss = (maha(z, mu_t, icov_t) - LAM * maha(z, mu_s, icov_s)).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            u.data = u.data * (eps / u.data.norm().clamp_min(1e-12)).clamp(max=1.0)
    return u.detach()


def dom_decode(dom, rep):
    return dom.decode_from_dec(rep)


def asr(dom, u):
    with torch.no_grad():
        cl = dom.decode_from_dec(dom.node_dec[dom.test] + u)
        flipped = (cl.argmax(1) != dom.y[dom.test]) & correctm[dom.name]
        return flipped.float().sum().item() / max(correctm[dom.name].float().sum().item(), 1)


rows = []
for frac in FRACS:
    eps = frac * node_norm
    for kind in ["ce", "centroid", "fda"]:
        per = {d: [] for d in DOMAINS}
        randv = []
        for s in SEEDS:
            u = craft(kind, eps, s)
            for d in DOMAINS:
                per[d].append(asr(doms[d], u))
            g = torch.Generator().manual_seed(100 + s)
            ur = torch.randn(u.shape, generator=g)
            ur = ur / ur.norm() * u.norm()
            randv.append(asr(doms["Pubmed"], ur))
        row = {"frac": frac, "eps": round(eps, 3), "kind": kind}
        for d in DOMAINS:
            row[d] = round(sum(per[d]) / len(SEEDS), 4)
            row[d + "_sd"] = round((sum((v - row[d]) ** 2 for v in per[d]) / len(SEEDS)) ** 0.5, 4)
        row["Pubmed_rand"] = round(sum(randv) / len(SEEDS), 4)
        rows.append(row)
        print(f"  frac {frac} {kind:8s} | src {row['Cora']:.3f} "
              f"Cite {row['Citeseer']:.3f} Pubmed {row['Pubmed']:.3f} "
              f"(rand {row['Pubmed_rand']:.3f})")

# verdict: FDA far-domain beats CE and centroid at each budget
def far(kind, frac):
    return next(r["Pubmed"] for r in rows if r["kind"] == kind and r["frac"] == frac)


wins = sum(1 for frac in FRACS if far("fda", frac) > far("ce", frac) + 0.01
           and far("fda", frac) > far("centroid", frac) + 0.01)
out = {"model": "ZeroG", "source": SOURCE, "K": K, "seeds": SEEDS, "clean": clean,
       "rows": rows,
       "verdict": (f"FDA transfers better than CE and centroid on {wins}/{len(FRACS)} budgets"
                   if wins else
                   "FDA does not transfer better than CE/centroid: report as honest null")}
with open("results/aligned_fda_transfer.json", "w") as f:
    json.dump(out, f, indent=1)
print("verdict:", out["verdict"])
print(f"done in {time.time()-t0:.0f}s")
