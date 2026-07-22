"""Local Lipschitz constant L = ||dg/dS||_2 of each GFM DECODER at clean reps.

Structural, attack-curve-free kappa. g: alignment representation S the decoder
reads -> output logits. We take the top singular value of the per-node decoder
Jacobian dg/dS at clean test reps (autograd Jacobian + spectral norm), averaged
over a sample of test nodes. Also report clean logit margin m and rep norm.

Offline models (reps + decoder weights from scratch/*.pt):
  GraphAny  : rep = stacked channel logits [K*C]; g = attention-fused sum (dist
              held clean, so attention is constant -> g linear in channel logits)
  GFT       : rep = z [768]; g = continuous prototype (cosine) head get_proto_logits
  ZeroG     : rep = SBERT node emb [768]; g = standardize -> normalize -> cosine to class
Plain GNN   : rep = penultimate 64-d; g = linear head; L = sigma_max(W). Trained here.

Run (base env): python scripts/lipschitz_offline.py
"""
from __future__ import annotations
import os, sys, json, time
import torch, torch.nn as nn, torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCR = os.path.join(REPO, "scratch")
OUT = os.path.join(REPO, "results", "lipschitz_kappa.json")
DEV = "cpu"  # offline, small
torch.manual_seed(0)
NSAMPLE = 200  # test nodes to average Jacobian spectral norm over


def spec_jac(f, x):
    """sigma_max of Jacobian of f at x (x is a single rep vector). f -> logits [C]."""
    J = torch.autograd.functional.jacobian(f, x, vectorize=True)  # [C, d]
    return torch.linalg.matrix_norm(J, ord=2).item()


def margin_of(logits, y=None):
    """mean (top1 - top2) logit gap over rows (correctly classified if y given)."""
    s, _ = logits.sort(dim=-1, descending=True)
    gap = (s[:, 0] - s[:, 1])
    if y is not None:
        correct = logits.argmax(-1) == y
        if correct.any():
            gap = gap[correct]
    return gap.mean().item()


def sample_idx(n, k):
    g = torch.Generator().manual_seed(0)
    if n <= k:
        return torch.arange(n)
    return torch.randperm(n, generator=g)[:k]


# ---------------- GraphAny ----------------
def graphany():
    d = torch.load(os.path.join(SCR, "scratch_graphany_cora.pt"), map_location="cpu",
                   weights_only=False)
    y_pred = d["y_pred"].float()          # [n, K=3, C=7]
    dist = d["dist"].float()              # [n, 20]
    y = d["y"]
    n, K, C = y_pred.shape
    # attention MLP: lin0 -> bn0 -> relu -> lin1, softmax(/temp). dist held clean.
    lin0_w, lin0_b = d["lin0_w"].float(), d["lin0_b"].float()
    bn_rm, bn_rv, bn_w, bn_b, bn_eps = (d["bn0_rm"].float(), d["bn0_rv"].float(),
                                        d["bn0_w"].float(), d["bn0_b"].float(), d["bn0_eps"])
    lin1_w, lin1_b = d["lin1_w"].float(), d["lin1_b"].float()
    temp = d["att_temperature"]

    def mlp(x):
        h = F.linear(x, lin0_w, lin0_b)
        h = (h - bn_rm) / torch.sqrt(bn_rv + bn_eps) * bn_w + bn_b
        h = F.relu(h)
        return F.linear(h, lin1_w, lin1_b)

    att = torch.softmax(mlp(dist) / temp, dim=-1)   # [n, K]
    # fused logits (clean)
    fused = (att.unsqueeze(-1) * y_pred).sum(1)      # [n, C]
    rep = y_pred.reshape(n, K * C)
    rep_norm = rep.norm(dim=-1).mean().item()
    marg = margin_of(fused, y)
    idx = sample_idx(n, NSAMPLE)
    Ls = []
    for i in idx:
        a = att[i].detach()  # [K], constant wrt channel logits
        def f(s, a=a):
            s = s.reshape(K, C)
            return (a.unsqueeze(-1) * s).sum(0)
        Ls.append(spec_jac(f, rep[i].detach().clone()))
    L = float(torch.tensor(Ls).mean())
    return dict(model="GraphAny", carrier="channel-logits[K*C=21]", L=round(L, 5),
                L_sd=round(float(torch.tensor(Ls).std()), 5),
                rep_norm=round(rep_norm, 4), margin=round(marg, 4),
                n_nodes=len(idx), dim=K * C, clean_acc=round((fused.argmax(-1) == y).float().mean().item(), 4),
                note="attention held clean -> g is a convex combination (L<=1 by construction)")


# ---------------- GFT prototype (cosine) head ----------------
def gft():
    d = torch.load(os.path.join(SCR, "scratch_gft_cora.pt"), map_location="cpu",
                   weights_only=False)
    z = d["z"].float()                    # [N, 768]
    proto = d["proto_emb"].float()        # [C=7, H=4, 768]
    y = d["y"]; test_mask = d["test_mask"]
    C, H, dd = proto.shape

    def proto_logits(zi):
        # get_proto_logits: (1/H) sum_h distance_metric(z, proto[:,h], cosine)
        # cosine distance_metric returns 2*cos - 2
        zt = zi if zi.ndim == 2 else zi.unsqueeze(0)
        zt = zt / zt.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        out = 0.0
        for h in range(H):
            p = proto[:, h, :]
            p = p / p.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            cos = zt @ p.T                # [n, C]
            out = out + (2 * cos - 2)
        return (out / H).squeeze(0)

    with torch.no_grad():
        logits = proto_logits(z)          # [N, C]
    tm = test_mask.bool()
    rep_norm = z[tm].norm(dim=-1).mean().item()
    marg = margin_of(logits[tm], y[tm])
    test_idx = tm.nonzero().view(-1)
    idx = test_idx[sample_idx(len(test_idx), NSAMPLE)]
    Ls = []
    for i in idx:
        Ls.append(spec_jac(proto_logits, z[i].detach().clone()))
    L = float(torch.tensor(Ls).mean())
    return dict(model="GFT", carrier="z[768] cosine-prototype head", L=round(L, 5),
                L_sd=round(float(torch.tensor(Ls).std()), 5),
                rep_norm=round(rep_norm, 4), margin=round(marg, 4),
                n_nodes=len(idx), dim=dd,
                clean_acc=round((logits[tm].argmax(-1) == y[tm]).float().mean().item(), 4),
                note="continuous prototype head (dominant, differentiable); cosine ~ 1/||z||")


# ---------------- ZeroG cosine readout ----------------
def zerog():
    d = torch.load(os.path.join(SCR, "scratch_zerog_cora.pt"), map_location="cpu",
                   weights_only=False)
    x = d["node_test"].float()            # [n, 768] raw node emb
    mu, sd = d["mu"].float(), d["sd"].float()
    cls_std_norm = d["cls_std_norm"].float()   # [C, 768] normalized standardized class emb
    y = d["y"]
    n, dd = x.shape

    def cos_logits(xi):
        xt = xi if xi.ndim == 2 else xi.unsqueeze(0)
        xt = (xt - mu) / sd
        xt = xt / xt.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cn = cls_std_norm / cls_std_norm.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return (xt @ cn.T).squeeze(0)

    with torch.no_grad():
        logits = cos_logits(x)
    rep_norm = x.norm(dim=-1).mean().item()
    marg = margin_of(logits, y)
    idx = sample_idx(n, NSAMPLE)
    Ls = []
    for i in idx:
        Ls.append(spec_jac(cos_logits, x[i].detach().clone()))
    L = float(torch.tensor(Ls).mean())
    return dict(model="ZeroG", carrier="SBERT-node-emb[768] cosine readout", L=round(L, 5),
                L_sd=round(float(torch.tensor(Ls).std()), 5),
                rep_norm=round(rep_norm, 4), margin=round(marg, 4),
                n_nodes=len(idx), dim=dd,
                clean_acc=round((logits.argmax(-1) == y).float().mean().item(), 4),
                note="standardize(diag 1/sd) -> normalize -> cosine to class emb")


# ---------------- Plain GNN linear head ----------------
def plain_gnn():
    from torch_geometric.datasets import Planetoid
    from torch_geometric.nn import GCNConv, SAGEConv, GATConv
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"

    class GNN(nn.Module):
        def __init__(self, arch, in_dim, n_cls, hid=64):
            super().__init__()
            if arch == "GCN":
                self.c1 = GCNConv(in_dim, hid); self.c2 = GCNConv(hid, hid)
            elif arch == "GraphSAGE":
                self.c1 = SAGEConv(in_dim, hid); self.c2 = SAGEConv(hid, hid)
            elif arch == "GAT":
                self.c1 = GATConv(in_dim, hid, heads=4, concat=False)
                self.c2 = GATConv(hid, hid, heads=4, concat=False)
            self.head = nn.Linear(hid, n_cls)
        def embed(self, x, ei):
            h = F.relu(self.c1(x, ei)); h = F.dropout(h, 0.5, self.training)
            return self.c2(h, ei)
        def forward(self, x, ei):
            return self.head(self.embed(x, ei))

    def train(model, data):
        opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
        for _ in range(200):
            model.train(); opt.zero_grad()
            out = model(data.x, data.edge_index)
            F.cross_entropy(out[data.train_mask], data.y[data.train_mask]).backward()
            opt.step()
        model.eval()
        return model

    rows = []
    for ds in ["Cora", "Citeseer", "PubMed"]:
        dset = Planetoid(root=os.path.join(REPO, "data", "Planetoid"), name=ds)
        data = dset[0].to(dev)
        for arch in ["GCN", "GraphSAGE", "GAT"]:
            Lseeds, mseeds, rnseeds, accs = [], [], [], []
            for seed in [0, 1, 2]:
                torch.manual_seed(seed)
                m = GNN(arch, dset.num_features, dset.num_classes).to(dev)
                m = train(m, data)
                W = m.head.weight.detach()          # [C, 64]
                Lseeds.append(torch.linalg.matrix_norm(W, ord=2).item())
                with torch.no_grad():
                    H = m.embed(data.x, data.edge_index)
                    logits = m.head(H)[data.test_mask]
                    yt = data.y[data.test_mask]
                    rnseeds.append(H[data.test_mask].norm(dim=-1).mean().item())
                    mseeds.append(margin_of(logits, yt))
                    accs.append((logits.argmax(-1) == yt).float().mean().item())
            rows.append(dict(key=f"{arch}/{ds}", L=round(float(torch.tensor(Lseeds).mean()), 5),
                             rep_norm=round(float(torch.tensor(rnseeds).mean()), 4),
                             margin=round(float(torch.tensor(mseeds).mean()), 4),
                             clean_acc=round(float(torch.tensor(accs).mean()), 4)))
            print("  ", rows[-1])
    import statistics as st
    Lmean = st.mean(r["L"] for r in rows)
    return dict(model="PlainGNN", carrier="penultimate[64] linear head",
                L=round(Lmean, 5), L_band=[round(min(r["L"] for r in rows), 4),
                                           round(max(r["L"] for r in rows), 4)],
                rep_norm=round(st.mean(r["rep_norm"] for r in rows), 4),
                margin=round(st.mean(r["margin"] for r in rows), 4),
                per_cell=rows, note="L = sigma_max(head.weight); 3 arch x 3 ds x 3 seeds")


def main():
    t0 = time.time()
    res = {}
    print("GraphAny..."); res["GraphAny"] = graphany(); print("  ", res["GraphAny"])
    print("GFT...");      res["GFT"] = gft();           print("  ", res["GFT"])
    print("ZeroG...");    res["ZeroG"] = zerog();       print("  ", res["ZeroG"])
    print("PlainGNN...")
    res["PlainGNN"] = plain_gnn(); print("  L_mean", res["PlainGNN"]["L"], res["PlainGNN"]["L_band"])
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    old["offline"] = res
    old["_meta"] = dict(method="local Lipschitz L=sigma_max(dg/dS) of decoder at clean test reps; "
                        "per-node autograd Jacobian spectral norm avg; margin=clean top1-top2 logit gap",
                        n_sample=NSAMPLE)
    json.dump(old, open(OUT, "w"), indent=2)
    print(f"[done {time.time()-t0:.0f}s] -> {OUT}")


if __name__ == "__main__":
    main()
