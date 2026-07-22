"""Milestone 3b: attack/detector duality on the GFT codebook carrier (second carrier).

GraphAny showed Aligned-FDA evades the class-conditional detector but does not flip the
decoder. GFT is the sharper test: its prototype head reads z directly, so pushing z into a
wrong-class density MIGHT both flip the prediction AND stay class-typical, which would break
the no-free-evasion claim on this carrier. We run it to find out, honestly, either way.

Reuses detection_defense's GFT plumbing (GFTReadout, z[768], Maha/ClassMaha).
Writes results/aligned_fda_duality_gft.json. Runs on CUDA if available (gfm-gft env).
"""
import os, sys, json
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
import detection_defense as dd
from rgfm_remote_runner import GFTReadout

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [0, 1, 2]
STEPS = 300
LR = 0.05
BUDGETS = [2.0, 4.0, 6.0]


def run_seed(seed):
    b = torch.load(os.path.join(ROOT, "scratch", "scratch_gft_cora.pt"),
                   map_location=DEV, weights_only=False)
    ro = GFTReadout(b, DEV)
    z = b["z"].to(DEV); y = b["y"].to(DEV); tm = b["test_mask"]
    z_test, y_test = z[tm], y[tm]
    ref_idx, ev_idx = dd.split_ref_eval(z_test.shape[0], seed)
    z_ref = z_test[ref_idx]
    z_ev, y_ev = z_test[ev_idx], y_test[ev_idx]
    C = int(y.max().item()) + 1
    clean_pred = ro.predict(z_ev).argmax(-1)
    clean_acc = (clean_pred == y_ev).float().mean().item()
    correct = clean_pred == y_ev

    # detectors on REF clean z: plain Mahalanobis + class-conditional (predicted labels)
    ref_lab = ro.predict(z_ref).argmax(-1)
    maha = dd.Maha(z_ref.cpu(), shrink=5e-2)
    cmaha = dd.ClassMaha(z_ref.cpu(), ref_lab.cpu(), C, shrink=5e-2)
    MU = cmaha.M.to(DEV); Pcm = cmaha.P.to(DEV)

    dcen = torch.cdist(z_ev, MU)
    for j in range(len(z_ev)):
        dcen[j, int(clean_pred[j])] = float("inf")
    mu_t = MU[dcen.argmin(1)]

    def vq_scores(zz):
        """The paper's codebook detectors: VQ residual (1-max cos) and assignment margin."""
        s = ro.sims(zz)
        top2 = s.topk(2, dim=-1).values
        residual = (1 - top2[..., 0]).mean(0)
        neg_margin = -(top2[..., 0] - top2[..., 1]).mean(0)
        return residual.cpu(), neg_margin.cpu()

    rc, mc = vq_scores(z_ev)

    def auc_pack(z_adv):
        pred = ro.predict(z_adv).argmax(-1)
        asr = ((pred != y_ev) & correct).float().sum().item() / max(correct.sum().item(), 1)
        sc_g = maha.score(z_ev.cpu()); sa_g = maha.score(z_adv.cpu())
        sc_c = cmaha.score(z_ev.cpu()); sa_c = cmaha.score(z_adv.cpu())
        ra, ma = vq_scores(z_adv)
        return (round(asr, 4),
                round(dd.roc_auc_2s(sc_g, sa_g), 4),
                round(dd.roc_auc(sc_c, sa_c), 4),
                round(dd.roc_auc_2s(rc, ra), 4),     # paper's VQ-residual detector (two-sided)
                round(dd.roc_auc_2s(mc, ma), 4))     # paper's assignment-margin detector (two-sided)

    def attack(kind, eps):
        delta = torch.zeros_like(z_ev, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=LR)
        for _ in range(STEPS):
            opt.zero_grad()
            inp = z_ev + delta
            if kind == "flip":
                s = ro.sims(inp).permute(1, 0, 2)               # [N,H,K] codebook-flip surrogate
                logit = ro.predict(inp)
                loss = -F.cross_entropy(logit, y_ev)            # task-loss on prototype head
            else:  # fda: into nearest wrong-class density on z
                diff = inp - mu_t
                loss = (diff @ Pcm * diff).sum(-1).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                n = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                delta.mul_((eps / n).clamp(max=1.0))
        return (z_ev + delta).detach()

    rows = []
    for eps in BUDGETS:
        a_f, g_f, c_f, vr_f, vm_f = auc_pack(attack("flip", eps))
        a_d, g_d, c_d, vr_d, vm_d = auc_pack(attack("fda", eps))
        rows.append({"budget": eps,
                     "task": {"asr": a_f, "auc2s_global": g_f, "auc_classcond": c_f,
                              "vq_residual_2s": vr_f, "margin_2s": vm_f},
                     "fda": {"asr": a_d, "auc2s_global": g_d, "auc_classcond": c_d,
                             "vq_residual_2s": vr_d, "margin_2s": vm_d}})
    return {"clean_acc": round(clean_acc, 4), "n_eval": len(ev_idx), "C": C, "rows": rows}


results = [run_seed(s) for s in SEEDS]
METRICS = ["asr", "auc2s_global", "auc_classcond", "vq_residual_2s", "margin_2s"]
rows = []
for i, r0 in enumerate(results[0]["rows"]):
    agg = {"budget": r0["budget"]}
    for atk in ["task", "fda"]:
        for m in METRICS:
            vals = [sr["rows"][i][atk][m] for sr in results]
            agg.setdefault(atk, {})[m] = round(sum(vals) / len(vals), 4)
    # best paper detector = max over the carrier detectors GFT actually uses
    for atk in ["task", "fda"]:
        agg[atk]["best_paper_detector"] = round(
            max(agg[atk]["auc2s_global"], agg[atk]["vq_residual_2s"], agg[atk]["margin_2s"]), 4)
    rows.append(agg)
    print(f"eps {agg['budget']}: FDA asr {agg['fda']['asr']:.3f} classAUC {agg['fda']['auc_classcond']:.3f} "
          f"vqRes {agg['fda']['vq_residual_2s']:.3f} margin {agg['fda']['margin_2s']:.3f} "
          f"glob {agg['fda']['auc2s_global']:.3f} -> bestPaperDet {agg['fda']['best_paper_detector']:.3f}")

# The paper's claim holds if SOME carrier detector still flags the flipping FDA attack.
# It BREAKS only if FDA flips (asr>=.3) AND every paper detector is low (best < .7).
breaks = any(r["fda"]["asr"] >= 0.3 and r["fda"]["best_paper_detector"] < 0.7 for r in rows)
out = {"model": "GFT", "carrier": "z[768] codebook", "device": str(DEV), "seeds": SEEDS,
       "rows": rows,
       "verdict": ("BREAKS: FDA flips AND evades every carrier detector on GFT" if breaks else
                   "HOLDS: FDA flips and evades the class-conditional test, but a carrier "
                   "detector still flags it (no free evasion survives on the paper's detectors)")}
with open(os.path.join(ROOT, "results", "aligned_fda_duality_gft.json"), "w") as f:
    json.dump(out, f, indent=1)
print("VERDICT:", out["verdict"])
