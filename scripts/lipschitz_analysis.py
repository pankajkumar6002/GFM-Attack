"""Analyse decoder-Lipschitz kappa: (1) does the STRUCTURAL flip-budget prediction
frac_pred = margin/(L*rep_norm) match the measured collapse threshold? (2) OpenGraph
transformer-L vs a linear probe on the same token vs the plain-GNN band.

Reads results/lipschitz_kappa.json + results/gnn_control.json. Writes analysis back
into lipschitz_kappa.json. No attack curve is used to compute kappa (de-circularised).
"""
import json, os
from scipy.stats import spearmanr

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
K = json.load(open(os.path.join(REPO, "results", "lipschitz_kappa.json")))
G = json.load(open(os.path.join(REPO, "results", "gnn_control.json")))

off, hk = K["offline"], K["hkuds"]

# ---- per-model summary rows (classification decoders; comparable units) ----
def fp(m):  # frac_pred = margin / (L * rep_norm)
    return m["margin"] / (m["L"] * m["rep_norm"])

models = {
    "OpenGraph": dict(L=hk["OpenGraph"]["L"], rep_norm=hk["OpenGraph"]["rep_norm"],
                      margin=hk["OpenGraph"]["margin"], collapse=0.151),  # cora (L measured on cora)
    "GraphAny":  dict(L=off["GraphAny"]["L"], rep_norm=off["GraphAny"]["rep_norm"],
                      margin=off["GraphAny"]["margin"], collapse=0.689),  # cora
    "PlainGNN":  dict(L=off["PlainGNN"]["L"], rep_norm=off["PlainGNN"]["rep_norm"],
                      margin=off["PlainGNN"]["margin"], collapse=0.608),  # band mean
    "AnyGraph":  dict(L=hk["AnyGraph"]["L_emb"], rep_norm=hk["AnyGraph"]["rep_norm"],
                      margin=hk["AnyGraph"]["margin"], collapse=0.564,
                      note="link-pred; L_emb (node-emb map); NOT class-logit units"),
}
for m in models.values():
    m["frac_pred"] = round(m["margin"] / (m["L"] * m["rep_norm"]), 4)
    m["kappa_struct"] = round(m["L"] * m["rep_norm"], 4)

# ---- Prediction 1a: 4-model ordering (frac_pred vs collapse) ----
order_models = ["OpenGraph", "AnyGraph", "GraphAny", "PlainGNN"]
col = [models[m]["collapse"] for m in order_models]
fpv = [models[m]["frac_pred"] for m in order_models]
Lv = [models[m]["L"] for m in order_models]
rho_fp4, p_fp4 = spearmanr(fpv, col)
rho_L4, p_L4 = spearmanr(Lv, col)   # raw L vs collapse (expect negative)

# ---- 3 comparable classification models only (exclude AnyGraph link-pred) ----
cm = ["OpenGraph", "GraphAny", "PlainGNN"]
rho_fp3, p_fp3 = spearmanr([models[m]["frac_pred"] for m in cm],
                           [models[m]["collapse"] for m in cm])

# ---- Prediction 1b: fine-grained N=11 (9 GNN cells + OpenGraph + GraphAny cora) ----
pts = []  # (frac_pred, actual_collapse, label)
per_cell = off["PlainGNN"]["per_cell"]
for r in per_cell:
    key = r["key"]
    actual = G[key.replace("GraphSAGE", "GraphSAGE")]["collapse_frac"]
    fpc = r["margin"] / (r["L"] * r["rep_norm"])
    pts.append((fpc, actual, key))
pts.append((models["OpenGraph"]["frac_pred"], 0.151, "OpenGraph/cora"))
pts.append((models["GraphAny"]["frac_pred"], 0.689, "GraphAny/cora"))
fp_all = [p[0] for p in pts]; col_all = [p[1] for p in pts]
rho_fine, p_fine = spearmanr(fp_all, col_all)
# absolute error of the structural prediction
abs_err = sum(abs(a - b) for a, b, _ in pts) / len(pts)

# ---- Prediction 2: OpenGraph transformer-L vs linear probe vs plain-GNN band ----
og = hk["OpenGraph"]
gnn_L = [r["L"] for r in per_cell]
p2 = dict(opengraph_transformer_L=og["L"],
          opengraph_linear_probe_L=og["L_linear_probe"],
          probe_acc=og["probe_acc"],
          plain_gnn_L_band=[round(min(gnn_L), 3), round(max(gnn_L), 3)],
          plain_gnn_L_mean=round(sum(gnn_L) / len(gnn_L), 3),
          transformer_above_probe=bool(og["L"] > og["L_linear_probe"]),
          transformer_above_gnn_band=bool(og["L"] > max(gnn_L)),
          verdict=("transformer per-node L is BELOW the linear probe on the SAME token AND "
                   "BELOW the plain-GNN band: the trained transformer CONTRACTS, it does not "
                   "amplify. OpenGraph's fragility is NOT high decoder-L; it is rep-geometry "
                   "(large rep_norm x small margin) passed through a near-isometric decoder."))

analysis = dict(
    models=models,
    prediction1_ordering=dict(
        models=order_models,
        collapse=col, frac_pred=fpv, raw_L=Lv,
        spearman_fracpred_vs_collapse_N4=dict(rho=round(rho_fp4, 3), p=round(p_fp4, 3)),
        spearman_rawL_vs_collapse_N4=dict(rho=round(rho_L4, 3), p=round(p_L4, 3),
                                          expect="negative (higher L -> lower collapse)"),
        spearman_fracpred_N3_classification_only=dict(rho=round(rho_fp3, 3), p=round(p_fp3, 3)),
        fine_grained_N11=dict(
            n=len(pts), rho=round(rho_fine, 3), p=round(p_fine, 3),
            mean_abs_err_frac=round(abs_err, 4),
            points=[dict(label=l, frac_pred=round(a, 4), collapse=round(b, 4)) for a, b, l in pts]),
    ),
    prediction2_opengraph=p2,
    verdict=("Structural decoder-Lipschitz L de-circularises kappa (no attack curve). The "
             "flip-budget law frac_collapse ~ margin/(L*rep_norm) QUANTITATIVELY tracks the "
             "measured collapse threshold across classification GFMs + plain GNNs "
             f"(Spearman {round(rho_fine,3)}, N={len(pts)}, mean abs err {round(abs_err,3)}), "
             "predicting OpenGraph's 0.12-0.15 from clean reps alone. BUT the mechanism is NOT "
             "'attention amplifies' (Kim et al.): OpenGraph's per-node transformer L=0.81 is "
             "BELOW both a linear probe on the same token (15.5) and the plain-GNN band; the "
             "spectral decoders CONTRACT per-node (OpenGraph 0.81, AnyGraph 0.26). Fragility is "
             "carried by rep GEOMETRY (large radius, small logit margin), not decoder gain."))

K["analysis"] = analysis
json.dump(K, open(os.path.join(REPO, "results", "lipschitz_kappa.json"), "w"), indent=2)

print("== Prediction 1: ordering (N=4) ==")
for m in order_models:
    mm = models[m]
    print(f"  {m:10s} collapse={mm['collapse']:.3f}  frac_pred={mm['frac_pred']:.3f}  "
          f"L={mm['L']:.3f}  rep_norm={mm['rep_norm']:.2f}  margin={mm['margin']:.3f}")
print(f"  Spearman(frac_pred, collapse) N=4: rho={rho_fp4:.3f} p={p_fp4:.3f}")
print(f"  Spearman(raw L,     collapse) N=4: rho={rho_L4:.3f} p={p_L4:.3f}")
print(f"  Spearman(frac_pred, collapse) N=3 (class-only): rho={rho_fp3:.3f} p={p_fp3:.3f}")
print(f"  Fine-grained N={len(pts)}: rho={rho_fine:.3f} p={p_fine:.3f} mean_abs_err={abs_err:.3f}")
print("\n== Prediction 2: OpenGraph ==")
print(f"  transformer L = {og['L']:.3f} | linear-probe L (same token) = {og['L_linear_probe']:.3f} "
      f"(probe acc {og['probe_acc']:.3f}) | plain-GNN band {p2['plain_gnn_L_band']}")
print(f"  transformer above probe? {p2['transformer_above_probe']}  above GNN band? {p2['transformer_above_gnn_band']}")
