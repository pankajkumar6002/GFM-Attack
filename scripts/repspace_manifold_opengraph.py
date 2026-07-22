"""HINGE 2: is the OpenGraph rep-space UB attack ON or OFF the clean manifold?

Reuses attack_opengraph_repspace.craft to build the token-space perturbation, then
measures, at each budget frac (= per-node L2 as a fraction of the mean clean token
norm), whether the ATTACKED token rows leave the clean-token manifold. Detector is
the Section-5 Mahalanobis test fit on a held-out CLEAN half (50/50 split), scored on
the other clean half vs the attacked rows. Reports ASR, Maha AUC, TPR@5%FPR, and how
many clean-Maha standard deviations the attacked mean sits at, alongside the budget
frac (commensurability with the input attack).

Run (gfm-hkuds env, GPU):  python scripts/repspace_manifold_opengraph.py
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np, torch
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path: sys.path.insert(0, REPO)
from gfmattack.models.opengraph_wrapper import OpenGraphGFM
from gfmattack.eval.metrics import attack_success_rate
from scripts.attack_opengraph_repspace import clean_topo, eval_acc, craft, project_rows_l2

CKPT = os.path.join(REPO, "third_party", "OpenGraph", "Models", "pretrn_gen1.mod")
OUT = os.path.join(REPO, "results", "repspace_manifold.json")
FRACS = [0.05, 0.10, 0.20, 0.40, 0.80]
DATASETS = ["cora"]
SEED = 0


def fit_detectors(clean_fit, k=64):
    """Robust manifold detectors for d>>n: top-k whitened Mahalanobis (well-conditioned),
    off-subspace residual energy, and kNN distance to the clean set."""
    mu = clean_fit.mean(0)
    Xc = clean_fit - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(k, Vt.shape[0] - 1)
    Vk = Vt[:k].T                              # [d,k] principal directions
    var = (S[:k] ** 2) / max(len(Xc) - 1, 1)   # component variances
    return dict(mu=mu, Vk=Vk, var=var, fit=clean_fit)


def scores(X, det):
    Xc = X - det["mu"]
    proj = Xc @ det["Vk"]                       # [n,k]
    maha_k = ((proj ** 2) / (det["var"] + 1e-9)).sum(1)          # in-subspace whitened
    recon = proj @ det["Vk"].T
    resid = np.linalg.norm(Xc - recon, axis=1)                  # off-subspace residual
    # kNN mean distance to 5 nearest clean-fit points
    F = det["fit"]
    knn = np.empty(len(X))
    for i in range(len(X)):
        d = np.linalg.norm(F - X[i], axis=1)
        knn[i] = np.sort(d)[:5].mean()
    return maha_k, resid, knn


def auc_tpr(clean_scores, atk_scores, fpr=0.05):
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.zeros(len(clean_scores)), np.ones(len(atk_scores))]
    auc = roc_auc_score(y, np.r_[clean_scores, atk_scores])
    thr = np.quantile(clean_scores, 1 - fpr)
    return float(auc), float((atk_scores > thr).mean())


def main():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    gfm = OpenGraphGFM(checkpoint=CKPT, device=dev)
    results = {}
    for ds in DATASETS:
        handler = gfm._resolve(ds)
        class_num = gfm.args.class_num
        test_idx = gfm.test_nodes(ds)
        y = gfm.labels(ds, nodes=test_idx)
        topo0 = clean_topo(gfm, handler)
        rep_norm = topo0[test_idx].norm(dim=-1).mean().item()
        clean_acc = eval_acc(gfm, topo0, test_idx, y, class_num)
        clean = topo0[test_idx].detach().cpu().numpy()
        n = clean.shape[0]
        rng = np.random.default_rng(0)
        perm = rng.permutation(n)
        fit_idx, eval_idx = perm[: n // 2], perm[n // 2:]
        det = fit_detectors(clean[fit_idx])
        c_mk, c_res, c_knn = scores(clean[eval_idx], det)
        print(f"\n== OpenGraph / {ds} == clean acc {clean_acc:.3f}, rep_norm {rep_norm:.3f}, "
              f"clean subMaha {c_mk.mean():.1f}+/-{c_mk.std():.1f}, resid {c_res.mean():.2f}, knn {c_knn.mean():.2f}")
        rows = []
        for frac in FRACS:
            eps = frac * rep_norm
            delta = craft(gfm, topo0, test_idx, y, class_num, eps, SEED)
            topo = topo0.clone(); topo[test_idx] = topo0[test_idx] + delta
            acc = eval_acc(gfm, topo, test_idx, y, class_num)
            asr = attack_success_rate(clean_acc, acc)
            atk = topo[test_idx].detach().cpu().numpy()[eval_idx]  # measure same eval half
            a_mk, a_res, a_knn = scores(atk, det)
            auc_mk, tpr_mk = auc_tpr(c_mk, a_mk)
            auc_res, tpr_res = auc_tpr(c_res, a_res)
            auc_knn, tpr_knn = auc_tpr(c_knn, a_knn)
            best_auc = max(auc_mk, auc_res, auc_knn)
            disp = float(np.linalg.norm(atk - clean[eval_idx], axis=1).mean())
            std_off = (float(a_mk.mean()) - c_mk.mean()) / (c_mk.std() + 1e-12)
            print(f"[frac {frac:.2f} eps {eps:.2f}] ASR {asr:.3f} | AUC subMaha {auc_mk:.3f} "
                  f"resid {auc_res:.3f} knn {auc_knn:.3f} (best {best_auc:.3f}) | "
                  f"subMaha {std_off:.1f} clean-sd off | disp/repnorm {disp / rep_norm:.3f}")
            rows.append(dict(frac=frac, eps=round(eps, 3), asr=round(asr, 4),
                             auc_submaha=round(auc_mk, 4), auc_resid=round(auc_res, 4),
                             auc_knn=round(auc_knn, 4), best_auc=round(best_auc, 4),
                             tpr5_submaha=round(tpr_mk, 4), tpr5_resid=round(tpr_res, 4),
                             tpr5_knn=round(tpr_knn, 4),
                             submaha_std_off=round(std_off, 2),
                             disp_over_repnorm=round(disp / rep_norm, 4)))
        results[f"OpenGraph/{ds}"] = dict(carrier="token[1024] spectral", clean_acc=round(clean_acc, 4),
                                          rep_norm=round(rep_norm, 3), n_eval=len(eval_idx),
                                          detector="top64-whitened-maha + off-subspace-resid + 5NN", rows=rows)
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    old.update(results)
    json.dump(old, open(OUT, "w"), indent=2)
    print(f"\nsaved -> {OUT}")


if __name__ == "__main__":
    main()
