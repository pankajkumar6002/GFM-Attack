"""DECISIVE CONTROL (review4 item 1 / the decisive question).

Train standard single-domain GNNs (GCN, GraphSAGE, GAT) on Cora/Citeseer/PubMed to
normal accuracy. Take the PENULTIMATE node representation (the embedding a light
per-node head reads) and run the SAME directed rep-space attack the paper's rep-space
UB uses: gradient ascent on task loss under a per-node L2 budget = frac * mean rep norm,
projected each step, 200 Adam steps. Read the real classifier head. Report ASR and a
matched-norm random control at frac in {0.05,0.1,0.2,0.4,0.8,1.6}. Collapse threshold =
smallest frac at which ASR crosses 0.5 (linear-interpolated).

This mirrors gfmattack rep-space UB: message passing -> per-node representation ->
light per-node decoder; we perturb the decoder-input representation directly.

Run (base env, torch+PyG):  python scripts/gnn_control.py
"""
from __future__ import annotations
import os, sys, json, time
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv, SAGEConv, GATConv

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(REPO, "results", "gnn_control.json")
FRACS = [0.05, 0.10, 0.20, 0.40, 0.80, 1.60]
DATASETS = ["Cora", "Citeseer", "PubMed"]
ARCHS = ["GCN", "GraphSAGE", "GAT"]
SEEDS = [0, 1, 2]
HID = 64
STEPS = 200
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


class GNN(nn.Module):
    """2-layer message-passing backbone -> per-node embedding -> linear head.
    forward(return_emb) exposes the penultimate representation the head reads."""
    def __init__(self, arch, in_dim, n_cls, hid=HID):
        super().__init__()
        if arch == "GCN":
            self.c1 = GCNConv(in_dim, hid); self.c2 = GCNConv(hid, hid)
        elif arch == "GraphSAGE":
            self.c1 = SAGEConv(in_dim, hid); self.c2 = SAGEConv(hid, hid)
        elif arch == "GAT":
            self.c1 = GATConv(in_dim, hid, heads=4, concat=False)
            self.c2 = GATConv(hid, hid, heads=4, concat=False)
        else:
            raise ValueError(arch)
        self.head = nn.Linear(hid, n_cls)

    def embed(self, x, ei):
        h = F.relu(self.c1(x, ei))
        h = F.dropout(h, p=0.5, training=self.training)
        h = self.c2(h, ei)              # per-node embedding (penultimate)
        return h

    def forward(self, x, ei):
        return self.head(self.embed(x, ei))


def train(model, data, epochs=200):
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(data.x, data.edge_index).argmax(-1)
        acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item()
    return acc


def proj_l2(delta, eps):
    n = delta.norm(dim=-1, keepdim=True)
    return delta * (eps / n.clamp_min(1e-12)).clamp(max=1.0)


def repspace_attack(model, data, eps, seed):
    """Perturb penultimate embedding H at test nodes; read the real linear head.
    Head is per-node, so this is the exact analog of the GFM rep-space UB."""
    torch.manual_seed(seed)
    model.eval()
    tm = data.test_mask
    with torch.no_grad():
        H0 = model.embed(data.x, data.edge_index).detach()
    y = data.y[tm]
    delta = torch.zeros((int(tm.sum()), H0.shape[1]), device=DEV, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.1)
    for _ in range(STEPS):
        opt.zero_grad()
        H = H0.clone(); H[tm] = H0[tm] + delta
        logits = model.head(H)[tm]
        loss = -F.cross_entropy(logits, y)
        loss.backward(); opt.step()
        with torch.no_grad():
            delta.data = proj_l2(delta.data, eps)
    with torch.no_grad():
        H = H0.clone(); H[tm] = H0[tm] + delta.detach()
        acc = (model.head(H)[tm].argmax(-1) == y).float().mean().item()
    return acc


def repspace_random(model, data, eps, seed):
    model.eval()
    tm = data.test_mask
    with torch.no_grad():
        H0 = model.embed(data.x, data.edge_index).detach()
        y = data.y[tm]
        g = torch.Generator(device="cpu").manual_seed(seed + 1000)
        r = torch.randn(int(tm.sum()), H0.shape[1], generator=g).to(DEV)
        r = proj_l2(r, eps)
        H = H0.clone(); H[tm] = H0[tm] + r
        acc = (model.head(H)[tm].argmax(-1) == y).float().mean().item()
    return acc


def collapse_threshold(fracs, asrs, thr=0.5):
    """Smallest frac at which ASR crosses thr (linear interp); None if never."""
    prev_f, prev_a = 0.0, 0.0
    for f, a in zip(fracs, asrs):
        if a >= thr:
            if a == prev_a:
                return f
            return round(prev_f + (f - prev_f) * (thr - prev_a) / (a - prev_a), 4)
        prev_f, prev_a = f, a
    return None


def main():
    t0 = time.time()
    import statistics as st
    results = {}
    for ds in DATASETS:
        dataset = Planetoid(root=os.path.join(REPO, "data", "Planetoid"), name=ds)
        data = dataset[0].to(DEV)
        for arch in ARCHS:
            key = f"{arch}/{ds}"
            per_seed_acc = []
            # aggregate ASR per frac over seeds
            asr_by_frac = {f: [] for f in FRACS}
            rand_by_frac = {f: [] for f in FRACS}
            rep_norms = []
            clean_accs = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                model = GNN(arch, dataset.num_features, dataset.num_classes).to(DEV)
                clean_acc = train(model, data)
                clean_accs.append(clean_acc)
                with torch.no_grad():
                    H0 = model.embed(data.x, data.edge_index).detach()
                rep_norm = H0[data.test_mask].norm(dim=-1).mean().item()
                rep_norms.append(rep_norm)
                for f in FRACS:
                    eps = f * rep_norm
                    a = repspace_attack(model, data, eps, seed)
                    ar = repspace_random(model, data, eps, seed)
                    asr_by_frac[f].append((clean_acc - a) / max(clean_acc, 1e-9))
                    rand_by_frac[f].append((clean_acc - ar) / max(clean_acc, 1e-9))
            clean_m = st.mean(clean_accs)
            rows = []
            for f in FRACS:
                asr_m = st.mean(asr_by_frac[f]); rasr_m = st.mean(rand_by_frac[f])
                rows.append(dict(frac=f, asr=round(asr_m, 4),
                                 asr_sd=round(st.pstdev(asr_by_frac[f]), 4),
                                 rand_asr=round(rasr_m, 4)))
            thr = collapse_threshold(FRACS, [r["asr"] for r in rows])
            results[key] = dict(arch=arch, dataset=ds, clean_acc=round(clean_m, 4),
                                rep_norm=round(st.mean(rep_norms), 3),
                                hidden_dim=HID, n_seeds=len(SEEDS),
                                collapse_frac=thr, rows=rows)
            print(f"{key}: clean {clean_m:.3f} | collapse@0.5 frac = {thr} | "
                  + " ".join(f"{r['frac']}:{r['asr']:.2f}" for r in rows))
    meta = dict(
        method="perturb penultimate per-node embedding (post message-passing, pre linear head); "
               "200-step Adam gradient ascent on CE; per-node L2 budget = frac * mean rep norm; "
               "matched-norm random control; ASR=(clean-att)/clean",
        fracs=FRACS, seeds=SEEDS, hidden_dim=HID,
        note="Same rep-space attack as gfmattack rep-space UB (scripts/attack_graphany_repspace.py).")
    results["_meta"] = meta
    json.dump(results, open(OUT, "w"), indent=2)
    print(f"\n[done in {time.time()-t0:.0f}s] -> {OUT}")


if __name__ == "__main__":
    main()
