"""Fragility-threshold measurement for the TEXT-space alignment decoders: ZeroG and OFA.

Second alignment-specific fragility test (review5 item 1). Same protocol as
scripts/gnn_control.py / scripts/fragility2_gft.py: directed rep-space PGD attack on the
representation the real decoder reads (the node text embedding), budget = frac * mean rep
norm, 200-step Adam ascent on CE, project each step, matched-norm random control; collapse
threshold = smallest frac at which ASR crosses 0.5.

Two decoders on the SAME representation node_emb [N,768]:
  (a) the REAL zero-shot text decoder (cosine to class-text embeddings):
      ZeroG: cosine( L2((node-mu)/sd), L2(std(class)) )   (mu/sd fixed from clean nodes)
      OFA  : cosine( L2(node), L2(class) )
  (b) a PLAIN linear classifier trained on node[train] -> y[train] (matched control).

Real models loaded via the wrappers (env gfm-text, CPU). Writes to
results/fragility2_extra.json under keys ZeroG / OFA.

Run:  conda run -n gfm-text python scripts/fragility2_text.py
"""
from __future__ import annotations
import os, sys, json, time
import torch, torch.nn as nn, torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
OUT = os.path.join(REPO, "results", "fragility2_extra.json")
FRACS = [0.02, 0.05, 0.10, 0.20, 0.40, 0.80, 1.60]
SEEDS = [0, 1, 2]
STEPS = 200
DATASET = "Cora"
DEV = "cpu"


def proj_l2(delta, eps):
    n = delta.norm(dim=-1, keepdim=True)
    return delta * (eps / n.clamp_min(1e-12)).clamp(max=1.0)


def attack(ce_fn, decode_hard, z0, y, eps, seed):
    torch.manual_seed(seed)
    delta = torch.zeros_like(z0, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.1)
    for _ in range(STEPS):
        opt.zero_grad()
        loss = -ce_fn(z0 + delta)
        loss.backward()
        opt.step()
        with torch.no_grad():
            delta.data = proj_l2(delta.data, eps)
    with torch.no_grad():
        return (decode_hard(z0 + delta.detach()).argmax(-1) == y).float().mean().item()


def rand_ctrl(decode_hard, z0, y, eps, seed):
    g = torch.Generator().manual_seed(seed + 1000)
    r = proj_l2(torch.randn(z0.shape, generator=g), eps)
    with torch.no_grad():
        return (decode_hard(z0 + r).argmax(-1) == y).float().mean().item()


def collapse_threshold(fracs, asrs, thr=0.5):
    prev_f, prev_a = 0.0, 0.0
    for f, a in zip(fracs, asrs):
        if a >= thr:
            if a == prev_a:
                return f
            return round(prev_f + (f - prev_f) * (thr - prev_a) / (a - prev_a), 4)
        prev_f, prev_a = f, a
    return None


def run(name, node_all, y_all, test_idx, real_decode_test, C):
    """node_all [N,d] carrier for all nodes; real_decode_test(node_test)->logits over test."""
    import statistics as st
    N, d = node_all.shape
    test_mask = torch.zeros(N, dtype=torch.bool); test_mask[test_idx] = True
    train_mask = ~test_mask                       # plain clf: all non-test labeled nodes
    node_te, y_te = node_all[test_idx], y_all[test_idx]
    rep_norm = node_te.norm(dim=-1).mean().item()
    clean_gfm = real_decode_test(node_te).argmax(-1).eq(y_te).float().mean().item()
    print(f"\n[{name}] N={N} d={d} test={len(test_idx)} rep_norm={rep_norm:.3f} "
          f"clean(gfm decode)={clean_gfm:.4f}")

    # (a) GFM decoder collapse
    gfm_ce = lambda zz: F.cross_entropy(real_decode_test(zz), y_te)
    gfm_rows = []
    for f in FRACS:
        eps = f * rep_norm
        accs = [attack(gfm_ce, real_decode_test, node_te, y_te, eps, s) for s in SEEDS]
        raccs = [rand_ctrl(real_decode_test, node_te, y_te, eps, s) for s in SEEDS]
        asr = (clean_gfm - st.mean(accs)) / max(clean_gfm, 1e-9)
        rasr = (clean_gfm - st.mean(raccs)) / max(clean_gfm, 1e-9)
        gfm_rows.append(dict(frac=f, asr=round(asr, 4), rand_asr=round(rasr, 4)))
        print(f"  [gfm] frac {f:<4} asr {asr:.3f}  rand {rasr:.3f}")
    gfm_thr = collapse_threshold(FRACS, [r["asr"] for r in gfm_rows])

    # (b) plain linear classifier on SAME node embedding
    plain_thr_seeds, plain_rows_all, plain_acc = [], [], []
    for s in SEEDS:
        torch.manual_seed(s)
        clf = nn.Linear(d, C)
        opt = torch.optim.Adam(clf.parameters(), lr=0.01, weight_decay=5e-4)
        for _ in range(300):
            opt.zero_grad()
            F.cross_entropy(clf(node_all[train_mask]), y_all[train_mask]).backward()
            opt.step()
        clf.eval()
        with torch.no_grad():
            cacc = clf(node_te).argmax(-1).eq(y_te).float().mean().item()
        plain_acc.append(cacc)
        ce_fn = lambda zz, clf=clf: F.cross_entropy(clf(zz), y_te)
        dh = lambda zz, clf=clf: clf(zz)
        rows = []
        for f in FRACS:
            eps = f * rep_norm
            a = attack(ce_fn, dh, node_te, y_te, eps, s)
            rows.append((f, (cacc - a) / max(cacc, 1e-9)))
        plain_rows_all.append(rows)
        plain_thr_seeds.append(collapse_threshold(FRACS, [r[1] for r in rows]))
    plain_rows = [dict(frac=FRACS[i], asr=round(st.mean([r[i][1] for r in plain_rows_all]), 4))
                  for i in range(len(FRACS))]
    plain_thr = st.mean([t for t in plain_thr_seeds if t is not None]) if any(plain_thr_seeds) else None
    for r in plain_rows:
        print(f"  [plain] frac {r['frac']:<4} asr {r['asr']:.3f}")
    print(f"[{name}] plain clean acc {st.mean(plain_acc):.4f}  plain collapse {plain_thr}  "
          f"gfm collapse {gfm_thr}")

    ratio = (gfm_thr / plain_thr) if (gfm_thr and plain_thr) else None
    verdict = "N/A"
    if gfm_thr and plain_thr:
        verdict = ("ALIGNMENT-SPECIFIC FRAGILITY (gfm below plain)" if gfm_thr < 0.7 * plain_thr
                   else "generic (same band as plain)")
    return dict(
        carrier=f"{name} node text emb[{d}]", dataset=DATASET, rep_norm=round(rep_norm, 3),
        n_test=len(test_idx), n_seeds=len(SEEDS),
        gfm_clean_acc=round(clean_gfm, 4), gfm_collapse_frac=gfm_thr, gfm_rows=gfm_rows,
        plain_clean_acc=round(st.mean(plain_acc), 4), plain_collapse_frac=plain_thr,
        plain_collapse_frac_seeds=plain_thr_seeds, plain_rows=plain_rows,
        ratio_gfm_over_plain=(round(ratio, 3) if ratio else None), verdict=verdict,
        method="directed rep-space PGD (200 Adam) on node text emb, budget=frac*mean||node||_test; "
               "GFM=real cosine zero-shot decoder; plain=linear on node[non-test]; ASR=(clean-att)/clean")


def do_zerog():
    from gfmattack.models.zerog_wrapper import ZeroGGFM
    gfm = ZeroGGFM(device="cpu", use_prompt_bp=False, if_norm=True)
    ds = gfm.load_dataset(DATASET)
    node = gfm.phi(ds).detach()                        # [N,768] all nodes
    cls = gfm.class_text_embeddings(ds).detach()
    y = gfm.labels(ds)
    test = gfm.test_nodes(ds).long()
    C = cls.shape[0]
    mu, sd = node.mean(0), node.std(0)
    cls_std_norm = F.normalize((cls - cls.mean(0)) / cls.std(0), dim=-1)

    def decode(nd):  # matches export decode_std, validated <1e-4 vs predict
        return F.normalize((nd - mu) / sd, dim=-1) @ cls_std_norm.t()
    return run("ZeroG", node, y, test, decode, C)


def do_ofa():
    from gfmattack.models.ofa_wrapper import OFAGFM
    gfm = OFAGFM(device="cpu")
    ds = gfm.load_dataset(DATASET)
    node = gfm.phi(ds).detach()                        # [N,768] all nodes (L2-normalized)
    cls = gfm.class_node_text_embeddings(ds).detach()
    y = gfm.labels(ds)
    test = gfm.test_nodes(ds).long()
    C = cls.shape[0]
    cls_final = F.normalize(cls, p=2, dim=-1)

    def decode(nd):
        return F.normalize(nd, p=2, dim=-1) @ cls_final.t()
    return run("OFA", node, y, test, decode, C)


def main():
    t0 = time.time()
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if which in ("both", "zerog"):
        old["ZeroG"] = do_zerog()
        json.dump(old, open(OUT, "w"), indent=2)
    if which in ("both", "ofa"):
        old["OFA"] = do_ofa()
        json.dump(old, open(OUT, "w"), indent=2)
    print(f"\n[done {time.time()-t0:.0f}s] -> {OUT}")


if __name__ == "__main__":
    main()
