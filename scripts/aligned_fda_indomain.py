"""Milestone 1: is Aligned-FDA distinct AND better than PGD in-domain?

On real ZeroG Cora (decision space, row-wise cosine decoder), compare three attacks at
matched L2 budget, all crafted per test node toward the nearest wrong-class target:

  1. task-CE PGD          -- our existing attack (maximize cross-entropy).
  2. targeted-PGD-centroid -- push P-projection toward target-class centroid mu_t (Euclidean).
                             This is the "is FDA just PGD" control.
  3. Aligned-FDA          -- push P-projection toward target-class density via Mahalanobis
                             (uses the anisotropic Sigma_t) and away from source density.

Success for the method: Aligned-FDA ASR strictly above BOTH controls at matched budget.
If it only ties the centroid control, FDA reduces to targeted PGD (report honestly).

Reuses transfer_e2.ZeroGDomain (real decoder, asserted bit-for-bit vs wrapper predict).
Writes results/aligned_fda_indomain.json. CPU (gfm-text).
"""
import os, sys, json, time
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gfmattack.models.zerog_wrapper import ZeroGGFM
from scripts.transfer_e2 import ZeroGDomain

torch.manual_seed(0)
K = 20
LAM = 0.5           # weight on the away-from-source term
STEPS = 200
FRACS = [0.5, 1.0, 2.0]
SEEDS = [0, 1, 2]

t0 = time.time()
gfm = ZeroGGFM(device="cpu", use_prompt_bp=True, if_norm=True, R=10)
dom = ZeroGDomain(gfm, "Cora")
X = dom.node_dec.detach()                 # [N,768] decision rep (row-wise decode)
y = dom.y
test = dom.test
Nt = len(test)
classes = sorted(set(y.tolist()))
C = len(classes)
cidx = {c: i for i, c in enumerate(classes)}

# clean, and the initially-correct test set the ASR is measured on
clean_logits = dom.decode_from_dec(X).detach()
clean_pred = clean_logits.argmax(1)
correct_mask = (clean_pred[test] == y[test])
base_correct = correct_mask.float().sum().item()
clean_acc = correct_mask.float().mean().item()

# shared subspace P (top-K PCA of L2-normalized decision reps), fit on all clean nodes
Xn = F.normalize(X, dim=1)
gmean = Xn.mean(0, keepdim=True)
_, _, Vh = torch.linalg.svd(Xn - gmean, full_matrices=False)
P = Vh[:K].t()                            # [768,K]


def proj(rep):
    return (F.normalize(rep, dim=1) - gmean) @ P     # [.,K], row-wise


# per-class Gaussians in P (attacker uses true labels, as our targeted attacks do)
Z = proj(X).detach()
mus, icovs = {}, {}
for c in classes:
    Zc = Z[y == c]
    mu = Zc.mean(0)
    Zc0 = Zc - mu
    cov = (Zc0.t() @ Zc0) / (len(Zc) - 1) + 1e-4 * torch.eye(K)
    mus[c] = mu
    icovs[c] = torch.linalg.inv(cov)
MU = torch.stack([mus[c] for c in classes])          # [C,K]

# per-test-node target = nearest wrong-class centroid; source = true class
Xt = X[test].detach()
yt = y[test]
zt = proj(Xt).detach()
de = ((zt[:, None, :] - MU[None]) ** 2).sum(-1)      # [Nt,C]
for j in range(Nt):
    de[j, cidx[int(yt[j])]] = float("inf")
tgt = de.argmin(1)                                    # [Nt] index into classes
tgt_c = torch.tensor([classes[int(t)] for t in tgt])
mu_t = MU[tgt]                                        # [Nt,K]
icov_t = torch.stack([icovs[classes[int(t)]] for t in tgt])   # [Nt,K,K]
mu_s = torch.stack([mus[int(c)] for c in yt])
icov_s = torch.stack([icovs[int(c)] for c in yt])
node_norm = Xt.norm(dim=1).mean().item()


def maha(z, mu, icov):
    dvec = (z - mu).unsqueeze(1)                      # [Nt,1,K]
    return (dvec @ icov @ dvec.transpose(1, 2)).squeeze(-1).squeeze(-1)


def asr_from(logits):
    flipped = (logits.argmax(1) != yt) & correct_mask
    return flipped.float().sum().item() / max(base_correct, 1)


def attack(kind, eps, seed):
    g = torch.Generator().manual_seed(seed)
    delta = (torch.randn(Xt.shape, generator=g) * 1e-4).requires_grad_(True)
    opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.1)
    for _ in range(STEPS):
        opt.zero_grad()
        rep = Xt + delta
        if kind == "ce":
            loss = -F.cross_entropy(dom.decode_from_dec(rep), yt)
        else:
            z = proj(rep)
            if kind == "centroid":
                loss = ((z - mu_t) ** 2).sum(1).mean()
            else:  # fda
                loss = (maha(z, mu_t, icov_t) - LAM * maha(z, mu_s, icov_s)).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            n = delta.norm(dim=1, keepdim=True)
            delta.data = delta.data * (eps / n.clamp_min(1e-12)).clamp(max=1.0)
    with torch.no_grad():
        return asr_from(dom.decode_from_dec(Xt + delta.detach()))


rows = []
print(f"ZeroG Cora  clean_acc={clean_acc:.4f}  correct={int(base_correct)}/{Nt}  "
      f"K={K}  built in {time.time()-t0:.0f}s")
for frac in FRACS:
    eps = frac * node_norm
    r = {"frac": frac, "eps": round(eps, 4)}
    for kind in ["ce", "centroid", "fda"]:
        vals = [attack(kind, eps, s) for s in SEEDS]
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5
        r[kind] = round(m, 4)
        r[kind + "_sd"] = round(sd, 4)
    r["fda_minus_centroid"] = round(r["fda"] - r["centroid"], 4)
    r["fda_minus_ce"] = round(r["fda"] - r["ce"], 4)
    rows.append(r)
    print(f"  frac {frac:>4}  eps {eps:6.3f} | CE {r['ce']:.3f}  "
          f"centroid {r['centroid']:.3f}  FDA {r['fda']:.3f}  "
          f"(FDA-centroid {r['fda_minus_centroid']:+.3f}, FDA-CE {r['fda_minus_ce']:+.3f})")

wins = sum(1 for r in rows if r["fda_minus_centroid"] > 0.01 and r["fda_minus_ce"] > -0.01)
out = {"model": "ZeroG", "dataset": "Cora", "K": K, "lambda": LAM, "steps": STEPS,
       "seeds": SEEDS, "clean_acc": round(clean_acc, 4), "n_correct": int(base_correct),
       "rows": rows,
       "verdict": ("Aligned-FDA beats targeted-PGD-centroid at matched budget on "
                   f"{wins}/{len(rows)} budgets" if wins else
                   "Aligned-FDA does not beat targeted-PGD-centroid: reduces in practice")}
with open("results/aligned_fda_indomain.json", "w") as f:
    json.dump(out, f, indent=1)
print("verdict:", out["verdict"])
print(f"done in {time.time()-t0:.0f}s")
