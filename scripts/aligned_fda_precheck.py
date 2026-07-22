"""Gating pre-check for Aligned-FDA (does feature-distribution matching in the shared
alignment subspace reduce to targeted PGD?).

Uses ZeroG's shared decision-space reps on Cora (scratch/scratch_zerog_cora.pt: node_test
[N,768], y). Classification is cosine, so we work on L2-normalized reps in the top-k
principal subspace P (the shared space the attack and the Mahalanobis detector live in).

Three metrics decide the gate:
  1. Per-class covariance anisotropy (condition number, effective-rank fraction of Sigma_c).
     Isotropic Sigma_c (cond ~1) => Mahalanobis == Euclidean => FDA == centroid push.
  2. Linear separability of classes in P (linear softmax train accuracy). Perfectly separable
     => a targeted centroid push already flips, little room for a distributional target.
  3. THE decisive one: cosine between the FDA push direction Sigma_t^{-1}(z-mu_t) and the
     targeted-PGD push direction (z-mu_t), averaged over test nodes toward their nearest
     wrong-class centroid. Cosine ~1 => FDA collapses to targeted PGD. Cosine < ~0.9 => the
     covariance genuinely bends the attack, so FDA is a distinct method.

No model load, no attack run. Writes results/aligned_fda_precheck.json.
"""
import json
import torch
import torch.nn.functional as F

d = torch.load('scratch/scratch_zerog_cora.pt', map_location='cpu')
X = d['node_test'].float()          # [N,768] shared decision rep
y = d['y'].long()
N, D = X.shape
classes = sorted(set(y.tolist()))
C = len(classes)

Xn = F.normalize(X, dim=1)          # cosine space
mean = Xn.mean(0, keepdim=True)
Xc = Xn - mean
# principal subspace of the shared space
_, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
evals_full = (S ** 2) / (N - 1)
pr_full = (evals_full.sum() ** 2 / (evals_full ** 2).sum()).item()  # effective dim


def linear_sep_acc(Z, y, steps=400):
    """train-accuracy of a linear softmax classifier in subspace P (separability probe)."""
    k = Z.shape[1]
    W = torch.zeros(k, C, requires_grad=True)
    b = torch.zeros(C, requires_grad=True)
    yy = torch.tensor([classes.index(int(t)) for t in y])
    opt = torch.optim.Adam([W, b], lr=0.05)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(Z @ W + b, yy).backward()
        opt.step()
    with torch.no_grad():
        return ((Z @ W + b).argmax(1) == yy).float().mean().item()


report = {"model": "ZeroG", "dataset": "Cora", "N": N, "C": C,
          "ambient_dim": D, "effective_dim_participation_ratio": round(pr_full, 2),
          "per_k": {}}

for k in [10, 20, 50]:
    P = Vh[:k].t()                  # [768,k]
    Z = Xc @ P                      # [N,k]
    mus, covs, icovs = {}, {}, {}
    conds, effrank_frac = [], []
    for c in classes:
        Zc = Z[y == c]
        mu = Zc.mean(0)
        Zc0 = Zc - mu
        cov = (Zc0.t() @ Zc0) / (len(Zc) - 1)
        cov = cov + 1e-6 * torch.eye(k)
        ev = torch.linalg.eigvalsh(cov).clamp_min(1e-12)
        conds.append((ev.max() / ev.min()).item())
        effrank_frac.append(((ev.sum() ** 2 / (ev ** 2).sum()) / k).item())
        mus[c] = mu
        covs[c] = cov
        icovs[c] = torch.linalg.inv(cov)

    # metric 3: FDA push dir vs targeted-PGD (centroid) push dir, toward nearest wrong centroid
    MU = torch.stack([mus[c] for c in classes])          # [C,k]
    cos_dir = []
    maha_vs_cent_disagree = 0
    for i in range(N):
        z = Z[i]
        src = classes.index(int(y[i]))
        # nearest wrong-class centroid = realistic attack target
        de = ((z[None] - MU) ** 2).sum(1)
        de[src] = float('inf')
        t = int(de.argmin())
        ct = classes[t]
        diff = z - mus[ct]
        fda_dir = icovs[ct] @ diff        # Mahalanobis gradient direction
        pgd_dir = diff                    # Euclidean/centroid direction
        cos = F.cosine_similarity(fda_dir[None], pgd_dir[None]).item()
        cos_dir.append(cos)
        # does covariance change which class a node most-belongs-to?
        maha = torch.stack([((z - mus[c]) @ icovs[c] @ (z - mus[c])) for c in classes])
        cent = ((z[None] - MU) ** 2).sum(1)
        if int(maha.argmin()) != int(cent.argmin()):
            maha_vs_cent_disagree += 1

    cos_dir = torch.tensor(cos_dir)
    report["per_k"][k] = {
        "mean_class_cov_condition_number": round(sum(conds) / C, 2),
        "median_class_cov_condition_number": round(sorted(conds)[C // 2], 2),
        "mean_effrank_fraction_of_k": round(sum(effrank_frac) / C, 3),
        "linear_separability_train_acc": round(linear_sep_acc(Z, y), 4),
        "fda_vs_pgd_direction_cosine_mean": round(cos_dir.mean().item(), 4),
        "fda_vs_pgd_direction_cosine_median": round(cos_dir.median().item(), 4),
        "frac_nodes_fda_dir_below_0.9_cosine": round((cos_dir < 0.9).float().mean().item(), 4),
        "maha_vs_centroid_class_disagree_frac": round(maha_vs_cent_disagree / N, 4),
    }

# verdict at k=20 (well-conditioned: ~295 nodes/class avg vs 20 dims)
k0 = report["per_k"][20]
reduces = (k0["mean_class_cov_condition_number"] < 3.0
           and k0["fda_vs_pgd_direction_cosine_mean"] > 0.95
           and k0["linear_separability_train_acc"] > 0.97)
report["verdict_k20"] = {
    "reduces_to_targeted_pgd": bool(reduces),
    "reasoning": ("isotropic covariance + separable + FDA dir ~= PGD dir => collapse"
                  if reduces else
                  "covariance is anisotropic and/or bends the attack direction and/or "
                  "classes overlap => Aligned-FDA is a distinct method with headroom"),
}

with open('results/aligned_fda_precheck.json', 'w') as f:
    json.dump(report, f, indent=1)

print(json.dumps(report, indent=1))
