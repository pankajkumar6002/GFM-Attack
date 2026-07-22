"""HINGE 2: is the AnyGraph rep-space UB attack ON or OFF the clean manifold?

Same protocol as repspace_manifold_opengraph.py but for the AnyGraph joint SVD token
carrier (phi = DataHandler.projectors [n, 512]) and the link-prediction expert. The
rep-space perturbation is crafted to suppress true-target mass; we then measure whether
the attacked SOURCE-node token rows leave the clean-token manifold (Section-5 Mahalanobis,
50/50 clean split).

Run (gfm-hkuds env, GPU):  python scripts/repspace_manifold_anygraph.py
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np, torch
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path: sys.path.insert(0, REPO)
from gfmattack.models.anygraph_wrapper import AnyGraphGFM
from gfmattack.eval.metrics import attack_success_rate
from scripts.attack_anygraph_repspace import (project_rows_l2, recall_at_k,
                                              score_from_tokens)

CKPT = os.path.join(REPO, "third_party", "AnyGraph", "Models", "pretrain_link2.mod")
OUT = os.path.join(REPO, "results", "repspace_manifold.json")
FRACS = [0.05, 0.10, 0.20, 0.40, 0.80]
DATASETS = ["citeseer"]
STEPS = 200
TOPK = 20
SEED = 0


def fit_detectors(clean_fit, k=64):
    mu = clean_fit.mean(0); Xc = clean_fit - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(k, Vt.shape[0] - 1)
    Vk = Vt[:k].T
    var = (S[:k] ** 2) / max(len(Xc) - 1, 1)
    return dict(mu=mu, Vk=Vk, var=var, fit=clean_fit)


def scores(X, det):
    Xc = X - det["mu"]; proj = Xc @ det["Vk"]
    maha_k = ((proj ** 2) / (det["var"] + 1e-9)).sum(1)
    resid = np.linalg.norm(Xc - proj @ det["Vk"].T, axis=1)
    F = det["fit"]; knn = np.empty(len(X))
    for i in range(len(X)):
        knn[i] = np.sort(np.linalg.norm(F - X[i], axis=1))[:5].mean()
    return maha_k, resid, knn


def auc_tpr(clean_scores, atk_scores, fpr=0.05):
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.zeros(len(clean_scores)), np.ones(len(atk_scores))]
    thr = np.quantile(clean_scores, 1 - fpr)
    return float(roc_auc_score(y, np.r_[clean_scores, atk_scores])), float((atk_scores > thr).mean())


def main():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    gfm = AnyGraphGFM(checkpoint=CKPT, device=dev)
    results = {}
    for ds in DATASETS:
        handler = gfm.load_dataset(ds)
        expert, expert_id = gfm.assigned_expert(ds)
        src = gfm.test_nodes(ds)
        tstLocs = gfm.test_targets(ds)
        tokens0 = gfm.phi(ds).detach().to(gfm.device)
        csrmat = handler.tst_loader.dataset.csrmat
        cand_size = csrmat.shape[1]
        sub = csrmat[src.cpu().numpy()].tocoo()
        train_rc = (torch.as_tensor(sub.row, device=gfm.device).long(),
                    torch.as_tensor(sub.col, device=gfm.device).long())
        rep_norm = tokens0[src].norm(dim=-1).mean().item()
        pos_mask = torch.zeros(len(src), cand_size, device=gfm.device)
        for i, node in enumerate(src.cpu().numpy()):
            gt = tstLocs[node]
            if len(gt): pos_mask[i, torch.as_tensor(list(gt), device=gfm.device).long()] = 1.0
        with torch.no_grad():
            clean_scores = score_from_tokens(expert, tokens0, src, cand_size, train_rc, gfm.device)
        clean_recall = recall_at_k(clean_scores, src, tstLocs, TOPK)

        clean = tokens0[src].detach().cpu().numpy()
        n = clean.shape[0]; rng = np.random.default_rng(0); perm = rng.permutation(n)
        fit_idx, eval_idx = perm[: n // 2], perm[n // 2:]
        det = fit_detectors(clean[fit_idx])
        c_mk, c_res, c_knn = scores(clean[eval_idx], det)
        print(f"\n== AnyGraph / {ds} == clean R@20 {clean_recall:.3f}, rep_norm {rep_norm:.3f}, "
              f"clean subMaha {c_mk.mean():.1f}, resid {c_res.mean():.2f}, knn {c_knn.mean():.2f}")

        def craft(eps):
            torch.manual_seed(SEED)
            delta = torch.zeros(len(src), tokens0.shape[1], device=gfm.device, requires_grad=True)
            opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.15)
            for _ in range(STEPS):
                opt.zero_grad()
                tokens = tokens0.clone(); tokens[src] = tokens0[src] + delta
                scores = score_from_tokens(expert, tokens, src, cand_size, train_rc, gfm.device)
                loss = (torch.softmax(scores, -1) * pos_mask).sum(-1).mean()
                loss.backward(); opt.step()
                with torch.no_grad():
                    delta.data = project_rows_l2(delta.data, eps)
            return delta.detach()

        rows = []
        for frac in FRACS:
            eps = frac * rep_norm
            delta = craft(eps)
            tokens = tokens0.clone(); tokens[src] = tokens0[src] + delta
            with torch.no_grad():
                s = score_from_tokens(expert, tokens, src, cand_size, train_rc, gfm.device)
            rec = recall_at_k(s, src, tstLocs, TOPK)
            asr = attack_success_rate(clean_recall, rec)
            atk = tokens[src].detach().cpu().numpy()[eval_idx]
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
                             tpr5_knn=round(tpr_knn, 4), submaha_std_off=round(std_off, 2),
                             disp_over_repnorm=round(disp / rep_norm, 4)))
        results[f"AnyGraph/{ds}"] = dict(carrier="token[512] joint-SVD", clean_recall=round(clean_recall, 4),
                                         rep_norm=round(rep_norm, 3), n_eval=len(eval_idx),
                                         detector="top64-whitened-maha + off-subspace-resid + 5NN", rows=rows)
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    old.update(results)
    json.dump(old, open(OUT, "w"), indent=2)
    print(f"\nsaved -> {OUT}")


if __name__ == "__main__":
    main()
