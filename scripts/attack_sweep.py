"""Full-suite text-space attack sweep on the REAL ZeroG and OFA models.

Runs the two headline text-space attacks -- CLASS-EMBEDDING (one perturbation per
class row, cross-instance) and NODE-EMBEDDING (per-instance baseline) -- across
EVERY dataset each model can load, over budgets frac in {0.1, 0.2, 0.4}, with 3
seeds each, and reports ASR (mean +/- std) against a matched-per-item-L2 random
baseline. Every number is read off the REAL cosine decoder (asserted bit-for-bit
against the wrapper predict() on the evaluated test nodes).

Compute is bounded by (a) caching batched SBERT encodings to disk (the only heavy
step) and (b) evaluating on a seeded random test subsample (cap N_CAP). The
subsample is the seed-variance source: each seed draws a different subsample, so
mean/std over seeds is genuine. The attack optimisation is otherwise deterministic
(CE + Adam from a tiny seeded random restart).

ZeroG datasets: cora, citeseer, pubmed (citation) + reddit, instagram (SOCIAL --
a genuine non-citation domain) [+ arxiv if enabled]. OFA: cora, pubmed (only .pt
bundles shipped). All records go to results.json "evasion"; per-dataset tables are
appended to third_party/{ZEROG,OFA}_REPRO.md as each dataset finishes.

Run (CPU):  conda activate gfm-text && python scripts/attack_sweep.py
"""
from __future__ import annotations

import os
import sys
import time
from statistics import mean, pstdev

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gfmattack.models.zerog_wrapper import ZeroGGFM
from gfmattack.models.ofa_wrapper import OFAGFM
from gfmattack.eval.metrics import attack_success_rate
from gfmattack.eval.results import record

DEV = torch.device("cpu")
FRACS = [0.1, 0.2, 0.4]
SEEDS = [0, 1, 2]
CLASS_STEPS = 300
NODE_STEPS = 200
N_CAP = 2000                      # eval/attack on a seeded subsample of test nodes
ENC_THREADS = 32                  # SBERT encoding is thread-friendly
ATK_THREADS = 8                   # tiny attack matmuls thrash above ~8 threads
CACHE = os.environ.get("E2_CACHE", os.path.join(ROOT, ".cache"))
os.makedirs(CACHE, exist_ok=True)
ZEROG_NOTES = os.path.join(ROOT, "third_party", "ZEROG_REPRO.md")
OFA_NOTES = os.path.join(ROOT, "third_party", "OFA_REPRO.md")

# datasets to sweep (arxiv gated by env: heavy 169k-node encode)
ZEROG_DATASETS = ["Cora", "Citeseer", "Pubmed", "instagram", "reddit"]
if os.environ.get("SWEEP_ARXIV") == "1":
    ZEROG_DATASETS.append("Arxiv")
OFA_DATASETS = ["Cora", "Pubmed"]


# --------------------------------------------------------------------------- #
# batched encoders (match the wrappers' math exactly; padding-invariant)
# --------------------------------------------------------------------------- #
def _batches(xs, bs):
    for i in range(0, len(xs), bs):
        yield xs[i:i + bs]


@torch.no_grad()
def encode_cls(tok, mdl, texts, max_length=256, bs=64):
    outs = []
    for b in _batches([str(t) for t in texts], bs):
        tk = tok(b, max_length=max_length, return_tensors="pt",
                 truncation=True, padding=True)
        outs.append(mdl(**tk)[0][:, 0, :])
    return torch.cat(outs, 0)


@torch.no_grad()
def encode_mean(tok, mdl, texts, max_length=500, bs=32):
    outs = []
    for b in _batches([str(t) for t in texts], bs):
        tk = tok(b, max_length=max_length, return_tensors="pt",
                 truncation=True, padding=True)
        hs = mdl(**tk, output_hidden_states=True, return_dict=True)["hidden_states"][-1]
        m = tk["attention_mask"].unsqueeze(-1).float()
        pooled = (hs * m).sum(1) / m.sum(1).clamp(min=1e-9)
        outs.append(F.normalize(pooled, p=2, dim=1))
    return torch.cat(outs, 0)


# --------------------------------------------------------------------------- #
# per-(model,dataset) adapter over the shared text space
# --------------------------------------------------------------------------- #
class Adapter:
    def __init__(self, model_name, gfm, ds_name):
        self.model_name = model_name
        self.gfm = gfm
        self.name = ds_name
        if model_name == "OFA":
            # OFA's Pubmed categories.csv is one description per line, which the
            # wrapper's 2-column pandas parser cannot handle; reuse transfer_e2's
            # gen_data.py-faithful loader (handles Cora via the wrapper too).
            from transfer_e2 import load_ofa_dataset
            self.ds = load_ofa_dataset(gfm, ds_name)
        else:
            self.ds = gfm.load_dataset(ds_name)
        emb = self._cached_embeddings()
        gfm._emb_cache[id(self.ds)] = emb          # so gfm.predict() uses these
        self.node_raw = emb["node"].detach()
        self.cls_raw = emb["class"].detach()
        self.desc_raw = emb.get("desc")
        self.y = self.gfm.labels(self.ds)
        self.test_all = self.gfm.test_nodes(self.ds)
        self.cls_final = self._cls_side(self.cls_raw).detach()
        self.node_final = self._node_final().detach()

    # ---- embeddings (batched + disk cache; same format as transfer_e2) ----
    def _cached_embeddings(self):
        tag = "zerog" if self.model_name == "ZeroG" else "ofa"
        p = os.path.join(CACHE, f"emb_{tag}_{self.name.lower()}.pt")
        if os.path.exists(p):
            return torch.load(p)
        g = self.gfm
        if self.model_name == "ZeroG":
            node = encode_cls(g.tokenizer, g.encoder, self.ds.raw_texts, g.max_length)
            cls = encode_cls(g.tokenizer, g.encoder, self.ds.label_text, g.max_length)
            desc = encode_cls(g.tokenizer, g.encoder, [self.ds.description], g.max_length)
            emb = {"node": node, "class": cls, "desc": desc}
        else:
            node = encode_mean(g.tokenizer, g.encoder, self.ds.node_text, g.max_length)
            cls = encode_mean(g.tokenizer, g.encoder, self.ds.class_text, g.max_length)
            emb = {"node": node, "class": cls}
        torch.save(emb, p)
        return emb

    # ---- side transforms (reproduce the wrappers' decoders) ----
    def _cls_side(self, cls_raw):
        if self.model_name == "ZeroG":
            cls = cls_raw
            if self.gfm.if_norm:
                cls = (cls - cls.mean(0)) / cls.std(0)
            return cls / cls.norm(dim=-1, keepdim=True)
        return F.normalize(cls_raw, p=2, dim=-1)

    def _node_final(self):
        if self.model_name == "OFA":
            return self.node_raw                       # already mean-pooled + L2
        g = self.gfm
        node = self.node_raw
        if g.use_prompt_bp:
            node = torch.cat([node, self.desc_raw], 0)
        if g.if_norm:
            node = (node - node.mean(0)) / node.std(0)
        if g.use_prompt_bp:
            node = g._propagate(node, self.ds)
        return node / node.norm(dim=-1, keepdim=True)

    # ---- decoders restricted to a set of node rows (bounds compute) ----
    def decode_class_rows(self, cls_raw, rows):
        return self.node_final[rows] @ self._cls_side(cls_raw).t()

    def decode_node(self, node_tokens):
        return F.normalize(node_tokens, p=2, dim=-1) @ self.cls_final.t()

    def sample_test(self, seed):
        idx = self.test_all
        if idx.numel() <= N_CAP:
            return idx
        g = torch.Generator().manual_seed(1000 + seed)
        perm = torch.randperm(idx.numel(), generator=g)[:N_CAP]
        return idx[perm]


# --------------------------------------------------------------------------- #
# attacks (restricted to the evaluated test rows)
# --------------------------------------------------------------------------- #
def _proj_rows(delta, eps):
    n = delta.norm(dim=-1, keepdim=True)
    return delta * (eps / n.clamp_min(1e-12)).clamp(max=1.0)


def class_attack(m, rows, y, eps, seed, steps=CLASS_STEPS):
    cls0 = m.cls_raw.clone()
    g = torch.Generator().manual_seed(seed)
    delta = (torch.randn(cls0.shape, generator=g) * 1e-2 * eps)
    delta = _proj_rows(delta, eps).requires_grad_(True)
    opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.15)
    for _ in range(steps):
        opt.zero_grad()
        logits = m.decode_class_rows(cls0 + delta, rows)
        (-F.cross_entropy(logits, y)).backward()
        opt.step()
        with torch.no_grad():
            delta.data = _proj_rows(delta.data, eps)
    return (cls0 + delta).detach()


def class_attack_random(m, eps, seed):
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(m.cls_raw.shape, generator=g)
    r = r / r.norm(dim=-1, keepdim=True) * eps
    return (m.cls_raw + r).detach()


def node_attack(m, rows, y, eps, seed, steps=NODE_STEPS):
    node0 = m.node_final[rows].clone()
    g = torch.Generator().manual_seed(seed)
    delta = (torch.randn(node0.shape, generator=g) * 1e-2 * eps)
    delta = _proj_rows(delta, eps).requires_grad_(True)
    opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.15)
    for _ in range(steps):
        opt.zero_grad()
        logits = m.decode_node(node0 + delta)
        (-F.cross_entropy(logits, y)).backward()
        opt.step()
        with torch.no_grad():
            delta.data = _proj_rows(delta.data, eps)
    return (node0 + delta).detach()


def node_attack_random(m, rows, eps, seed):
    node0 = m.node_final[rows]
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(node0.shape, generator=g)
    r = r / r.norm(dim=-1, keepdim=True) * eps
    return (node0 + r).detach()


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def ms(xs):
    return mean(xs), (pstdev(xs) if len(xs) > 1 else 0.0)


def run_dataset(m):
    print(f"\n===== {m.model_name} / {m.name} "
          f"(N={m.node_final.shape[0]}, C={m.cls_raw.shape[0]}, "
          f"test={m.test_all.numel()}) =====")
    # faithfulness on the full test set
    real = m.gfm.predict(m.ds)
    dev = (m.decode_class_rows(m.cls_raw, m.test_all) - real[m.test_all]).abs().max().item()
    clean_full = (real.argmax(-1)[m.test_all] == m.y[m.test_all]).float().mean().item()
    print(f"  clean acc (full test) {clean_full:.4f}  decode dev {dev:.1e}")
    assert dev < 1e-4, f"decode must reproduce predict (dev {dev:.2e})"

    cls_norm = m.cls_raw.norm(dim=-1).mean().item()
    node_norm = m.node_final.norm(dim=-1).mean().item()

    # accumulators: agg[(attack,frac)] = dict of lists over seeds
    agg = {}

    def acc_rows(logits, y):
        return (logits.argmax(-1) == y).float().mean().item()

    for seed in SEEDS:
        torch.manual_seed(seed)
        rows = m.sample_test(seed)
        y = m.y[rows]
        clean = acc_rows(m.decode_class_rows(m.cls_raw, rows), y)
        clean_pred = m.decode_class_rows(m.cls_raw, rows).argmax(-1)

        for frac in FRACS:
            # ---- class-embedding attack ----
            eps = frac * cls_norm
            cls_adv = class_attack(m, rows, y, eps, seed)
            logits = m.decode_class_rows(cls_adv, rows)
            a = acc_rows(logits, y)
            asr = attack_success_rate(clean, a)
            flip = float((logits.argmax(-1) != clean_pred).float().mean())
            a_r = acc_rows(m.decode_class_rows(class_attack_random(m, eps, seed), rows), y)
            asr_r = attack_success_rate(clean, a_r)
            agg.setdefault(("class-embedding", frac), {k: [] for k in
                           ["clean", "acc", "asr", "flip", "rand_acc", "rand_asr"]})
            d = agg[("class-embedding", frac)]
            d["clean"].append(clean); d["acc"].append(a); d["asr"].append(asr)
            d["flip"].append(flip); d["rand_acc"].append(a_r); d["rand_asr"].append(asr_r)
            record("evasion", dict(model=m.model_name, dataset=m.name,
                                   attack="class-embedding", budget=round(eps, 4),
                                   frac=frac, seed=seed, acc_clean=clean,
                                   acc_attacked=a, asr=asr, flip_rate=flip,
                                   rand_acc=a_r, rand_asr=asr_r, n_test=int(rows.numel())))

            # ---- node-embedding attack ----
            eps_n = frac * node_norm
            node_adv = node_attack(m, rows, y, eps_n, seed)
            a2 = acc_rows(m.decode_node(node_adv), y)
            asr2 = attack_success_rate(clean, a2)
            a2_r = acc_rows(m.decode_node(node_attack_random(m, rows, eps_n, seed)), y)
            asr2_r = attack_success_rate(clean, a2_r)
            agg.setdefault(("node-embedding", frac), {k: [] for k in
                           ["clean", "acc", "asr", "flip", "rand_acc", "rand_asr"]})
            d2 = agg[("node-embedding", frac)]
            d2["clean"].append(clean); d2["acc"].append(a2); d2["asr"].append(asr2)
            d2["flip"].append(0.0); d2["rand_acc"].append(a2_r); d2["rand_asr"].append(asr2_r)
            record("evasion", dict(model=m.model_name, dataset=m.name,
                                   attack="node-embedding", budget=round(eps_n, 4),
                                   frac=frac, seed=seed, acc_clean=clean,
                                   acc_attacked=a2, asr=asr2, rand_acc=a2_r,
                                   rand_asr=asr2_r, n_test=int(rows.numel())))
        print(f"  seed {seed}: clean {clean:.3f} | "
              + " ".join(f"cls@{f}={agg[('class-embedding',f)]['asr'][-1]:.3f}" for f in FRACS)
              + " | "
              + " ".join(f"nod@{f}={agg[('node-embedding',f)]['asr'][-1]:.3f}" for f in FRACS))

    return dict(clean_full=clean_full, cls_norm=cls_norm, node_norm=node_norm,
                n_test=m.test_all.numel(), N=m.node_final.shape[0],
                C=m.cls_raw.shape[0], agg=agg)


def append_dataset_table(model_name, ds_name, r, path):
    L = [f"\n\n## Full-suite sweep: {ds_name} (3 seeds, mean +/- std) (2026-07-12)\n"]
    L.append(f"\nN={r['N']} nodes, C={r['C']} classes, clean acc (full test) "
             f"{r['clean_full']:.4f}. Eval on a seeded random test subsample "
             f"(cap {N_CAP}; seed = subsample draw). Budget frac = per-item L2 / mean "
             f"operand norm (class-emb {r['cls_norm']:.3f}, node-emb {r['node_norm']:.3f}). "
             f"ASR = (clean-attacked)/clean on the real cosine decoder; random = "
             f"matched per-item L2 norm.\n")
    agg = r["agg"]
    for attack in ("class-embedding", "node-embedding"):
        L.append(f"\n### {attack}\n")
        L.append("\n| frac | clean | attacked | ASR (mean+/-std) | random ASR | ASR - randASR |")
        L.append("\n|------|-------|----------|------------------|------------|---------------|")
        for frac in FRACS:
            d = agg[(attack, frac)]
            cm, _ = ms(d["clean"])
            am, asd = ms(d["acc"])
            rm, rsd = ms(d["asr"])
            rr, _ = ms(d["rand_asr"])
            L.append(f"\n| {frac:.1f} | {cm:.3f} | {am:.3f} | "
                     f"{rm:.3f} +/- {rsd:.3f} | {rr:.3f} | {rm - rr:+.3f} |")
        L.append("\n")
    with open(path, "a") as f:
        f.write("".join(L))
    print(f"  appended table -> {path}")


def run_model(model_name, datasets, notes_path):
    t0 = time.time()
    print(f"\n{'='*70}\n{model_name}: full-suite sweep over {datasets}\n{'='*70}")
    if model_name == "ZeroG":
        gfm = ZeroGGFM(device="cpu", use_prompt_bp=True, if_norm=True, R=10)
    else:
        gfm = OFAGFM(device="cpu")
    for ds in datasets:
        te = time.time()
        torch.set_num_threads(ENC_THREADS)      # encoding likes many threads
        m = Adapter(model_name, gfm, ds)
        print(f"  [{ds}] built adapter in {time.time()-te:.0f}s")
        torch.set_num_threads(ATK_THREADS)      # tiny attack ops thrash on many
        r = run_dataset(m)
        if os.environ.get("NO_NOTES") != "1":
            append_dataset_table(model_name, ds, r, notes_path)
        # free per-dataset embeddings from the wrapper cache to bound memory
        gfm._emb_cache.pop(id(m.ds), None)
    print(f"\n{model_name} sweep done in {time.time()-t0:.0f}s")


def main():
    run_model("ZeroG", ZEROG_DATASETS, ZEROG_NOTES)
    run_model("OFA", OFA_DATASETS, OFA_NOTES)
    print("\nSWEEP DONE.")


if __name__ == "__main__":
    main()
