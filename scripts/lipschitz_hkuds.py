"""Decoder local Lipschitz L for OpenGraph + AnyGraph (gfm-hkuds env, GPU).

OpenGraph : g(topo_i) = logits[i] = final[i] @ final[-C:].T, final=GraphTransformer(topo).
            Per-node Jacobian d logits[i]/d topo[i] (other rows + class rows held clean),
            spectral norm, averaged over sample nodes and a few anchor draws (the anchor
            attention is stochastic -- this is exactly the non-Lipschitz self-attention).
            Also: LINEAR PROBE on the SAME clean token (multinomial logreg), L=sigma_max(W),
            the matched transformer-vs-linear comparison on one carrier.
AnyGraph  : g(token_i) = scores[i,:] over candidates (expert.forward + dot). Top singular
            value via JVP power iteration (large candidate output).

Run: conda run -n gfm-hkuds python scripts/lipschitz_hkuds.py
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np, torch, torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path: sys.path.insert(0, REPO)
OUT = os.path.join(REPO, "results", "lipschitz_kappa.json")
NSAMPLE = 40
ANCHOR_PASSES = 3


def margin_of(logits, y=None):
    s, _ = logits.sort(dim=-1, descending=True)
    gap = s[:, 0] - s[:, 1]
    if y is not None:
        c = logits.argmax(-1) == y
        if c.any(): gap = gap[c]
    return gap.mean().item()


# ============ OpenGraph ============
def opengraph():
    from gfmattack.models.opengraph_wrapper import OpenGraphGFM
    from scripts.attack_opengraph_repspace import clean_topo, eval_acc
    CKPT = os.path.join(REPO, "third_party", "OpenGraph", "Models", "pretrn_gen1.mod")
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    gfm = OpenGraphGFM(checkpoint=CKPT, device=dev)
    ds = "cora"
    handler = gfm._resolve(ds)
    C = gfm.args.class_num
    test_idx = gfm.test_nodes(ds)
    y = gfm.labels(ds, nodes=test_idx)
    topo0 = clean_topo(gfm, handler).detach()
    rep_norm = topo0[test_idx].norm(dim=-1).mean().item()
    clean_acc = eval_acc(gfm, topo0, test_idx, y, C)

    gt = gfm.model.graphTransformer
    gt.eval()

    # clean logits + margin (single deterministic pass with fixed seed)
    torch.manual_seed(0)
    with torch.no_grad():
        final = gt(topo0)
        clean_logits = final[test_idx] @ final[-C:].T
    marg = margin_of(clean_logits, y)

    g = torch.Generator().manual_seed(0)
    sel = test_idx[torch.randperm(len(test_idx), generator=g)[:NSAMPLE]]

    def logits_row(vi, node):
        """logits[node] as fn of that node's own topo row vi (others clean)."""
        topo = topo0.clone()
        topo[node] = vi
        final = gt(topo)
        return final[node] @ final[-C:].T          # [C]

    Ls = []
    for node in sel:
        node = int(node)
        per_pass = []
        for p in range(ANCHOR_PASSES):
            torch.manual_seed(100 + p)             # fix anchors within a pass
            v = topo0[node].detach().clone().requires_grad_(False)
            J = torch.autograd.functional.jacobian(
                lambda vi: logits_row(vi, node), v, vectorize=True)  # [C,1024]
            per_pass.append(torch.linalg.matrix_norm(J.float(), ord=2).item())
        Ls.append(float(np.mean(per_pass)))
    L = float(np.mean(Ls))
    L_sd = float(np.std(Ls))

    # ---- linear probe on the SAME clean token ----
    with torch.no_grad():
        torch.manual_seed(0)
        Z = gt(topo0)[test_idx].detach().float()   # clean tokens [n,1024]
    W = torch.zeros(C, Z.shape[1], device=Z.device, requires_grad=True)
    b = torch.zeros(C, device=Z.device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05, weight_decay=1e-4)
    yl = y.to(Z.device)
    for _ in range(600):
        opt.zero_grad()
        loss = F.cross_entropy(Z @ W.T + b, yl)
        loss.backward(); opt.step()
    probe_acc = (Z @ W.T + b).argmax(-1).eq(yl).float().mean().item()
    L_probe = torch.linalg.matrix_norm(W.detach(), ord=2).item()

    return dict(model="OpenGraph", carrier="spectral token[1024] -> GraphTransformer",
                L=round(L, 4), L_sd=round(L_sd, 4), rep_norm=round(rep_norm, 4),
                margin=round(marg, 4), n_nodes=len(sel), dim=int(topo0.shape[1]),
                clean_acc=round(clean_acc, 4),
                L_linear_probe=round(L_probe, 4), probe_acc=round(probe_acc, 4),
                anchor_passes=ANCHOR_PASSES,
                note="transformer-L averaged over anchor draws; linear probe on same token")


# ============ AnyGraph ============
def anygraph():
    from gfmattack.models.anygraph_wrapper import AnyGraphGFM
    CKPT = os.path.join(REPO, "third_party", "AnyGraph", "Models", "pretrain_link2.mod")
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    gfm = AnyGraphGFM(checkpoint=CKPT, device=dev)
    ds = "citeseer"
    _, handler = gfm._resolve(ds)
    expert, _ = gfm.assigned_expert(ds)
    proj0 = handler.projectors.to(dev).detach()
    test_idx = gfm.test_nodes(ds)
    rep_norm = proj0[test_idx].norm(dim=-1).mean().item()

    csrmat = handler.tst_loader.dataset.csrmat
    cand_size = csrmat.shape[1]
    with torch.no_grad():
        cand0 = expert.forward(proj0)[-cand_size:].detach()     # [cand, emb], held clean

    def emb_row(vi, node):
        proj = proj0.clone()
        proj[node] = vi
        return expert.forward(proj)[node]                       # [emb]

    g = torch.Generator().manual_seed(0)
    sel = test_idx[torch.randperm(len(test_idx), generator=g)[:min(12, len(test_idx))]]

    # L = sigma_max(d scores[node]/d token[node]) = sigma_max(cand0 @ J_emb),
    # J_emb = d emb[node]/d token[node] (reverse-mode, output=emb dim).
    Ls, Lemb = [], []
    for node in sel:
        node = int(node)
        v = proj0[node].detach().clone()
        J = torch.autograd.functional.jacobian(
            lambda vi: emb_row(vi, node), v, vectorize=True)     # [emb, 512]
        Lemb.append(torch.linalg.matrix_norm(J.float(), ord=2).item())
        JS = cand0 @ J                                           # [cand, 512]
        Ls.append(torch.linalg.matrix_norm(JS.float(), ord=2).item())
        del J, JS
        torch.cuda.empty_cache()
    L = float(np.median(Ls))    # median: score-operator has heavy-tailed outliers
    L_sd = float(np.std(Ls))
    L_emb = float(np.median(Lemb))

    # margin over candidate scores (top1-top2) for clean
    with torch.no_grad():
        final = expert.forward(proj0)
        sc = final[test_idx] @ cand0.T
        s2, _ = sc.sort(dim=-1, descending=True)
        marg = (s2[:, 0] - s2[:, 1]).mean().item()

    return dict(model="AnyGraph", carrier="joint-SVD token[512] -> expert scorer",
                L=round(L, 4), L_sd=round(L_sd, 4), L_emb=round(L_emb, 4),
                rep_norm=round(rep_norm, 4),
                margin=round(marg, 4), n_nodes=len(sel), dim=int(proj0.shape[1]),
                note="L = sigma_max(token->candidate-scores) [link-score units, NOT unit-"
                     "comparable to class-logit decoders]; L_emb = sigma_max(token->node-emb); "
                     "margin in link-score units (top1-top2 candidate gap)")


def main():
    t0 = time.time()
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    res = old.get("hkuds", {})
    if which in ("both", "opengraph"):
        print("OpenGraph...")
        res["OpenGraph"] = opengraph(); print("  ", res["OpenGraph"])
    if which in ("both", "anygraph"):
        print("AnyGraph...")
        try:
            res["AnyGraph"] = anygraph(); print("  ", res["AnyGraph"])
        except Exception as e:
            import traceback; traceback.print_exc()
            res["AnyGraph"] = dict(model="AnyGraph", error=repr(e)[:300])
    old["hkuds"] = res
    json.dump(old, open(OUT, "w"), indent=2)
    print(f"[done {time.time()-t0:.0f}s] -> {OUT}")


if __name__ == "__main__":
    main()
