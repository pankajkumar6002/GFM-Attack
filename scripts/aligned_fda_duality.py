"""Milestone 3 (the strongest shot): attack/detector duality on GraphAny.

Thesis: a task-CE attack pushes the representation toward the decision boundary, which sits
BETWEEN class clusters, so a class-conditional Mahalanobis detector flags it. An Aligned-FDA
attack pushes the representation INTO a wrong-class cluster, so it flips the prediction AND
stays typical of a (wrong) class, evading the same detector. If true, FDA dominates the
strength-vs-detectability frontier: comparable ASR at much lower class-conditional AUC than
either task-CE or the current global-Mahalanobis-penalty adaptive attacker.

Reuses detection_defense (GraphAny dist[20] carrier, real readout, Maha/ClassMaha detectors).
Writes results/aligned_fda_duality.json. CPU.
"""
import os, sys, json
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
import detection_defense as dd

SEEDS = [0, 1, 2]
STEPS = 200
LR = 0.05
BUDGETS = [1.0, 2.0, 3.0]


def make_readout(b, yp_rows):
    def ro(dd_):
        x = F.linear(dd_, b["lin0_w"], b["lin0_b"]); x = F.relu(x)
        x = (x - b["bn0_rm"]) / torch.sqrt(b["bn0_rv"] + b["bn0_eps"]) * b["bn0_w"] + b["bn0_b"]
        x = F.linear(x, b["lin1_w"], b["lin1_b"])
        att = torch.softmax(x / b["att_temperature"], dim=-1)
        return (att.unsqueeze(-1) * yp_rows).sum(1)
    return ro


def run_seed(seed):
    b = torch.load(os.path.join(ROOT, "scratch", "scratch_graphany_cora.pt"),
                   map_location="cpu", weights_only=False)
    dist, ypred, y = b["dist"], b["y_pred"], b["y"]
    C = int(y.max().item()) + 1
    ref_idx, ev_idx = dd.split_ref_eval(dist.shape[0], seed)
    d_ev, yp_ev, y_ev = dist[ev_idx], ypred[ev_idx], y[ev_idx]
    ro_ev = make_readout(b, yp_ev)
    clean_logits = ro_ev(d_ev)
    clean_pred = clean_logits.argmax(-1)
    clean_acc = (clean_pred == y_ev).float().mean().item()
    correct = clean_pred == y_ev

    # detectors fit on REF clean dist (predicted labels, as in the paper)
    ro_ref = make_readout(b, ypred[ref_idx])
    ref_lab = ro_ref(dist[ref_idx]).argmax(-1)
    maha = dd.Maha(dist[ref_idx])
    cmaha = dd.ClassMaha(dist[ref_idx], ref_lab, C)
    MU = cmaha.M                                       # [C,20] class centroids

    # per-eval-node target = nearest wrong-class centroid
    dc = torch.cdist(d_ev, MU)                         # [Nev,C]
    for j in range(len(d_ev)):
        dc[j, int(clean_pred[j])] = float("inf")
    tgt = dc.argmin(1)
    mu_t = MU[tgt]

    def asr_auc(d_adv):
        pred = ro_ev(d_adv).argmax(-1)
        asr = ((pred != y_ev) & correct).float().sum().item() / max(correct.sum().item(), 1)
        # global two-sided (the paper's headline detector) + class-conditional
        sc_g, sa_g = maha.score(d_ev), maha.score(d_adv)
        sc_c, sa_c = cmaha.score(d_ev), cmaha.score(d_adv)
        return (round(asr, 4),
                round(dd.roc_auc_2s(sc_g, sa_g), 4),
                round(dd.roc_auc(sc_c, sa_c), 4))

    def attack(kind, eps, lam=0.0):
        delta = torch.zeros_like(d_ev, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=LR)
        for _ in range(STEPS):
            opt.zero_grad()
            inp = d_ev + delta
            if kind == "ce":
                loss = -F.cross_entropy(ro_ev(inp), y_ev)
                if lam > 0:
                    loss = loss + lam * maha.score(inp).mean()      # current adaptive
            else:  # fda: land inside the nearest wrong-class cluster
                loss = ((inp - mu_t) @ cmaha.P * (inp - mu_t)).sum(-1).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                n = delta.norm(dim=-1, keepdim=True).clamp_min(1e-9)
                delta.mul_((eps / n).clamp(max=1.0))
        return (d_ev + delta).detach()

    rows = []
    for eps in BUDGETS:
        a_ce, g_ce, c_ce = asr_auc(attack("ce", eps))
        a_fda, g_fda, c_fda = asr_auc(attack("fda", eps))
        # current adaptive at its best-evasive penalty
        best = None
        for lam in [0.005, 0.01, 0.02, 0.05, 0.1]:
            a, g, c = asr_auc(attack("ce", eps, lam=lam))
            if best is None or (a >= 0.5 * a_ce and c < best[2]):
                best = (a, g, c, lam)
        rows.append({"budget": eps,
                     "ce": {"asr": a_ce, "auc2s_global": g_ce, "auc_classcond": c_ce},
                     "fda": {"asr": a_fda, "auc2s_global": g_fda, "auc_classcond": c_fda},
                     "ce_adaptive_best": {"asr": best[0], "auc2s_global": best[1],
                                          "auc_classcond": best[2], "lambda": best[3]}})
    return {"clean_acc": round(clean_acc, 4), "n_eval": len(ev_idx), "C": C, "rows": rows}


def merge(seed_results):
    rows = []
    for i, r0 in enumerate(seed_results[0]["rows"]):
        eps = r0["budget"]
        agg = {"budget": eps}
        for atk in ["ce", "fda", "ce_adaptive_best"]:
            for m in ["asr", "auc2s_global", "auc_classcond"]:
                vals = [sr["rows"][i][atk][m] for sr in seed_results]
                agg.setdefault(atk, {})[m] = round(sum(vals) / len(vals), 4)
        rows.append(agg)
    return rows


results = [run_seed(s) for s in SEEDS]
for s, r in zip(SEEDS, results):
    print(f"seed {s} clean {r['clean_acc']:.3f}")
    for row in r["rows"]:
        print(f"  eps {row['budget']}: CE asr {row['ce']['asr']:.3f} classAUC {row['ce']['auc_classcond']:.3f}"
              f" | FDA asr {row['fda']['asr']:.3f} classAUC {row['fda']['auc_classcond']:.3f}"
              f" | CEadapt asr {row['ce_adaptive_best']['asr']:.3f} classAUC {row['ce_adaptive_best']['auc_classcond']:.3f}")

merged = merge(results)
# duality holds if FDA achieves ASR within 0.1 of CE while class-cond AUC is materially lower
wins = sum(1 for r in merged
           if r["fda"]["asr"] >= r["ce"]["asr"] - 0.10
           and r["fda"]["auc_classcond"] < r["ce"]["auc_classcond"] - 0.05
           and r["fda"]["auc_classcond"] < r["ce_adaptive_best"]["auc_classcond"] - 0.02)
out = {"model": "GraphAny", "carrier": "dist[20]", "seeds": SEEDS, "merged": merged,
       "verdict": (f"FDA dominates the evasion frontier on {wins}/{len(merged)} budgets: "
                   "comparable ASR at lower class-conditional detector AUC"
                   if wins else
                   "FDA does not give a better evasion frontier: honest null")}
with open(os.path.join(ROOT, "results", "aligned_fda_duality.json"), "w") as f:
    json.dump(out, f, indent=1)
print("VERDICT:", out["verdict"])
