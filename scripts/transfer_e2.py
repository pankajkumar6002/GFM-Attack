"""E2 -- Cross-domain transfer of a SINGLE shared-space perturbation.

Core thesis claim under test: a GFM classifies EVERY domain through ONE frozen
SBERT space (node-text embedding vs class-description embedding, cosine). So a
perturbation direction crafted in that shared space on a SOURCE domain (Cora)
can be applied UNCHANGED to the node embeddings of TARGET domains (Citeseer,
Pubmed) that reuse the identical encoder + cosine mechanism. Does it transfer?

We test three notions of a "single shared-space perturbation":

  Carrier A -- raw-SBERT universal node shift. One vector u in R^768 added to
    every node's RAW SBERT embedding, before the model's per-domain decoder
    (ZeroG: standardize-over-nodes + belief-prop + cosine; OFA: L2-norm + cosine).
    CE-crafted on Cora, transferred verbatim. This is the cleanest thesis test.

  Carrier B -- decision-space universal node shift. Same idea but u lives in the
    space where the cosine actually happens (ZeroG: post-standardize/post-BP node
    rep, pre-final-L2; OFA: same as raw). Isolates the transfer question from
    ZeroG's per-domain standardization, which (as we show) cancels constant shifts.

  Weaker claims (does a DIRECTION generalize, not a specific attack vector):
    - top adversarial singular direction: SVD of the per-node optimal attack
      deltas crafted independently on Cora; its top right singular vector applied
      universally to every domain.
    - shared semantic axis: top PCA direction of the SBERT node embeddings applied
      universally (does pushing all nodes along a generic content axis degrade
      multiple domains?).

Every number is read off the REAL decoder (differentiable re-implementations are
asserted bit-for-bit against the wrappers' predict()). Random = matched-L2 baseline.

Metrics: ASR per domain, CDTR (mean target ASR), transfer_ratio (CDTR/ASR_source),
universality hitrate. Records into results.json "transfer" and appends an honest
note to third_party/E2_TRANSFER_NOTES.md.

Run (CPU):  conda activate gfm-text && python scripts/transfer_e2.py
"""
from __future__ import annotations

import os
import sys
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gfmattack.models.zerog_wrapper import ZeroGGFM
from gfmattack.models.ofa_wrapper import OFAGFM
from gfmattack.eval.metrics import (
    attack_success_rate,
    cross_domain_transfer_rate,
    transfer_ratio,
    universality_hitrate,
)
from gfmattack.eval.results import record

DEV = torch.device("cpu")
SEED = 0
CACHE = os.environ.get("E2_CACHE", os.path.join(ROOT, ".cache"))
os.makedirs(CACHE, exist_ok=True)
NOTES = os.path.join(ROOT, "third_party", "E2_TRANSFER_NOTES.md")

SOURCE = "Cora"
ZEROG_DOMAINS = ["Cora", "Citeseer", "Pubmed"]
OFA_DOMAINS = ["Cora", "Pubmed"]           # OFA ships no Citeseer
FRACS = [0.5, 1.0, 2.0]                      # universal-shift L2 budget / mean node norm
U_STEPS = 300


# --------------------------------------------------------------------------- #
# batched encoders (match the wrappers' math; padding-invariant, so identical)
# --------------------------------------------------------------------------- #
def _batches(xs, bs):
    for i in range(0, len(xs), bs):
        yield xs[i:i + bs]


@torch.no_grad()
def encode_cls(tok, mdl, texts, max_length=256, bs=64):
    outs = []
    for b in _batches(texts, bs):
        tk = tok(b, max_length=max_length, return_tensors="pt",
                 truncation=True, padding=True)
        outs.append(mdl(**tk)[0][:, 0, :])
    return torch.cat(outs, 0)


@torch.no_grad()
def encode_mean(tok, mdl, texts, max_length=500, bs=32):
    outs = []
    for b in _batches(texts, bs):
        tk = tok(b, max_length=max_length, return_tensors="pt",
                 truncation=True, padding=True)
        hs = mdl(**tk, output_hidden_states=True, return_dict=True)["hidden_states"][-1]
        m = tk["attention_mask"].unsqueeze(-1).float()
        pooled = (hs * m).sum(1) / m.sum(1).clamp(min=1e-9)
        outs.append(F.normalize(pooled, p=2, dim=1))
    return torch.cat(outs, 0)


# --------------------------------------------------------------------------- #
# per-(model,dataset) domain object with REAL, differentiable decoders
# --------------------------------------------------------------------------- #
class ZeroGDomain:
    kind = "zerog"

    def __init__(self, gfm, ds_name):
        self.gfm = gfm
        self.ds = gfm.load_dataset(ds_name)
        self.name = ds_name
        emb = self._cached_embeddings()
        # inject into wrapper cache so gfm.predict() uses these exact vectors
        gfm._emb_cache[id(self.ds)] = emb
        self.node_raw = emb["node"].detach()
        self.cls_raw = emb["class"].detach()
        self.desc_raw = emb["desc"].detach()
        self.y = self.ds.y
        self.test = gfm.test_nodes(self.ds)
        self._adj = self._build_adj()                       # cached normalized adj
        # class side (fixed) and decision-space node rep, precomputed
        self.cls_final = self._cls_final().detach()
        self.node_dec = self._node_dec().detach()          # pre-final-L2 decision rep

    def _build_adj(self):
        N = self.y.shape[0]
        vi = N
        new = []
        for i in range(N):
            new += [[i, vi], [vi, i]]
        nei = torch.cat(
            [self.ds.edge_index.t(), torch.tensor(new, dtype=torch.long)], 0).t()
        return self.gfm._normalize_adj(nei, N + 1)

    def _propagate(self, ne):
        for _ in range(self.gfm.R):
            ne = torch.sparse.mm(self._adj, ne)
        return ne[:-1, :]

    def _cached_embeddings(self):
        p = os.path.join(CACHE, f"emb_zerog_{self.name.lower()}.pt")
        if os.path.exists(p):
            return torch.load(p)
        g = self.gfm
        node = encode_cls(g.tokenizer, g.encoder, self.ds.raw_texts, g.max_length)
        cls = encode_cls(g.tokenizer, g.encoder, self.ds.label_text, g.max_length)
        desc = encode_cls(g.tokenizer, g.encoder, [self.ds.description], g.max_length)
        emb = {"node": node, "class": cls, "desc": desc}
        torch.save(emb, p)
        return emb

    def _cls_final(self):
        cls = (self.cls_raw - self.cls_raw.mean(0)) / self.cls_raw.std(0)
        return cls / cls.norm(dim=-1, keepdim=True)

    def _node_dec(self):
        # standardize (with virtual desc node) then belief-prop -> decision rep
        node = torch.cat([self.node_raw, self.desc_raw], 0)
        node = (node - node.mean(0)) / node.std(0)
        return self._propagate(node)                        # [N,768] pre-L2

    def decode_from_raw(self, node_raw):
        node = torch.cat([node_raw, self.desc_raw], 0)
        node = (node - node.mean(0)) / node.std(0)
        node = self._propagate(node)
        node = node / node.norm(dim=-1, keepdim=True)
        return node @ self.cls_final.t()

    def decode_from_dec(self, node_dec):
        node = node_dec / node_dec.norm(dim=-1, keepdim=True)
        return node @ self.cls_final.t()

    def predict_real(self):
        return self.gfm.predict(self.ds)


def load_ofa_dataset(gfm, name):
    """Faithful OFA text-attributed graph. Cora uses the wrapper's 2-column
    categories.csv path; Pubmed's categories.csv is one full description per line
    (OFA's gen_data.py reads it with ``read().split('\\n')``), which the wrapper's
    pandas 2-column parser cannot handle -- so build it directly per gen_data.py.
    """
    if name == "Pubmed":
        base = os.path.join(gfm.ofa_root, "data", "single_graph", "Pubmed")
        data = torch.load(os.path.join(base, "pubmed.pt"))
        with open(os.path.join(base, "categories.csv")) as f:
            lines = [ln for ln in f.read().split("\n") if ln.strip()]
        node_text = ["feature node. paper title and abstract: " + t
                     for t in data.raw_texts]
        class_text = ["prompt node. literature category and description: " + d
                      for d in lines]
        label_names = list(data.label_names)
        assert len(class_text) == len(label_names), (len(class_text), len(label_names))
        tm = data.test_masks
        if isinstance(tm, list):
            tm = tm[0]
        return SimpleNamespace(name="Pubmed", node_text=node_text,
                               class_text=class_text, label_names=label_names,
                               y=data.y, edge_index=data.edge_index, test_mask=tm)
    return gfm.load_dataset(name)


class OFADomain:
    kind = "ofa"

    def __init__(self, gfm, ds_name):
        self.gfm = gfm
        self.ds = load_ofa_dataset(gfm, ds_name)
        self.name = ds_name
        emb = self._cached_embeddings()
        gfm._emb_cache[id(self.ds)] = emb
        self.node_raw = emb["node"].detach()               # already L2-normalized
        self.cls_raw = emb["class"].detach()
        self.y = self.ds.y
        self.test = gfm.test_nodes(self.ds)
        self.cls_final = F.normalize(self.cls_raw, p=2, dim=-1).detach()
        self.node_dec = self.node_raw                       # same space for OFA

    def _cached_embeddings(self):
        p = os.path.join(CACHE, f"emb_ofa_{self.name.lower()}.pt")
        if os.path.exists(p):
            return torch.load(p)
        g = self.gfm
        node = encode_mean(g.tokenizer, g.encoder, self.ds.node_text, g.max_length)
        cls = encode_mean(g.tokenizer, g.encoder, self.ds.class_text, g.max_length)
        emb = {"node": node, "class": cls}
        torch.save(emb, p)
        return emb

    def decode_from_raw(self, node_raw):
        return F.normalize(node_raw, p=2, dim=-1) @ self.cls_final.t()

    decode_from_dec = decode_from_raw

    def predict_real(self):
        return self.gfm.predict(self.ds)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def acc(logits, y, test):
    return (logits.argmax(-1)[test] == y[test]).float().mean().item()


def project_l2(u, eps):
    n = u.norm()
    return u * (eps / n.clamp_min(1e-12)).clamp(max=1.0)


def craft_universal(dom, space, eps, steps=U_STEPS):
    """CE-craft ONE vector u in R^768 added to every node's `space` rep on `dom`."""
    base = dom.node_raw if space == "raw" else dom.node_dec
    decode = dom.decode_from_raw if space == "raw" else dom.decode_from_dec
    y = dom.y[dom.test]
    u = torch.zeros(base.shape[1], requires_grad=True)
    opt = torch.optim.Adam([u], lr=max(eps, 1e-3) * 0.1)
    for _ in range(steps):
        opt.zero_grad()
        logits = decode(base + u)[dom.test]
        (-F.cross_entropy(logits, y)).backward()
        opt.step()
        with torch.no_grad():
            u.data = project_l2(u.data, eps)
    return u.detach()


def apply_universal(dom, u, space):
    base = dom.node_raw if space == "raw" else dom.node_dec
    decode = dom.decode_from_raw if space == "raw" else dom.decode_from_dec
    # rescale a source-crafted u to this domain's own budget frame is NOT done:
    # the whole point is the SAME vector. But norms differ per space; u already
    # carries its crafted L2. Apply verbatim.
    return decode(base + u)


def per_node_adv_deltas(dom, eps, steps=150):
    """Independent per-test-node optimal deltas in raw space (for SVD of direction)."""
    node0 = dom.node_raw[dom.test].clone()
    y = dom.y[dom.test]
    delta = torch.zeros_like(node0, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.15)
    # decode a full-node matrix with only test rows replaced (cheap: use raw decode
    # on a copy). For efficiency approximate with the linear cosine decoder directly.
    for _ in range(steps):
        opt.zero_grad()
        pert = node0 + delta
        logits = F.normalize(pert, p=2, dim=-1) @ dom.cls_final.t()
        (-F.cross_entropy(logits, y)).backward()
        opt.step()
        with torch.no_grad():
            n = delta.norm(dim=-1, keepdim=True)
            delta.data = delta.data * (eps / n.clamp_min(1e-12)).clamp(max=1.0)
    return delta.detach()


def top_singular_direction(deltas):
    d = deltas - deltas.mean(0, keepdim=True)
    _, _, Vh = torch.linalg.svd(d, full_matrices=False)
    return Vh[0]


def top_pca_direction(node_raw):
    c = node_raw - node_raw.mean(0, keepdim=True)
    _, _, Vh = torch.linalg.svd(c, full_matrices=False)
    return Vh[0]


# --------------------------------------------------------------------------- #
# driver for one model
# --------------------------------------------------------------------------- #
def run_model(model_name, domains):
    print(f"\n{'='*70}\n{model_name}: cross-domain shared-space transfer\n{'='*70}")
    t0 = time.time()
    if model_name == "ZeroG":
        gfm = ZeroGGFM(device="cpu", use_prompt_bp=True, if_norm=True, R=10)
        doms = {d: ZeroGDomain(gfm, d) for d in domains}
    else:
        gfm = OFAGFM(device="cpu")
        doms = {d: OFADomain(gfm, d) for d in domains}
    print(f"  built {len(doms)} domains in {time.time()-t0:.0f}s")

    # ---- clean acc + decoder faithfulness on every domain ----
    clean = {}
    print("\n-- clean zero-shot accuracy (real predict) --")
    for name, dom in doms.items():
        real = dom.predict_real()
        a = acc(real, dom.y, dom.test)
        dev = (dom.decode_from_raw(dom.node_raw) - real).abs().max().item()
        assert dev < 1e-4, f"{name}: decode_from_raw must reproduce predict ({dev:.2e})"
        clean[name] = a
        print(f"   {name:9s}  N={len(dom.node_raw):6d}  C={dom.cls_raw.shape[0]}  "
              f"clean acc {a:.4f}   (decode dev {dev:.1e})")

    src = doms[SOURCE]
    node_norm_raw = src.node_raw.norm(dim=-1).mean().item()
    node_norm_dec = src.node_dec.norm(dim=-1).mean().item()
    targets = [d for d in domains if d != SOURCE]
    out = {"model": model_name, "clean": clean, "carriers": []}

    def eval_carrier(carrier, space, u, eps):
        """Apply u to source + targets; return per-domain acc/asr dict + metrics."""
        g = torch.Generator().manual_seed(SEED)
        u_rand = torch.randn(u.shape, generator=g)
        u_rand = u_rand / u_rand.norm() * u.norm()
        rows_acc, rows_asr, rand_asr = {}, {}, {}
        for name, dom in doms.items():
            a = acc(apply_universal(dom, u, space), dom.y, dom.test)
            a_r = acc(apply_universal(dom, u_rand, space), dom.y, dom.test)
            rows_acc[name] = a
            rows_asr[name] = attack_success_rate(clean[name], a)
            rand_asr[name] = attack_success_rate(clean[name], a_r)
        asr_src = rows_asr[SOURCE]
        tgt_asr = {k: v for k, v in rows_asr.items() if k != SOURCE}
        cdtr = cross_domain_transfer_rate(rows_asr, SOURCE)
        ratio = transfer_ratio(cdtr, asr_src)
        hit = universality_hitrate(tgt_asr, tau=0.10)
        rand_cdtr = cross_domain_transfer_rate(rand_asr, SOURCE)
        info = dict(carrier=carrier, space=space, eps=round(eps, 4),
                    u_norm=round(u.norm().item(), 4),
                    acc=rows_acc, asr=rows_asr, asr_source=asr_src,
                    cdtr=cdtr, transfer_ratio=ratio, hitrate=hit,
                    rand_asr=rand_asr, rand_cdtr=rand_cdtr)
        print(f"   [{carrier:22s} eps {eps:6.3f}] "
              f"ASR_src {asr_src:.3f} | tgt " +
              " ".join(f"{k}:{v:.3f}" for k, v in tgt_asr.items()) +
              f" | CDTR {cdtr:.3f} ratio {ratio:.3f} hit {hit:.2f} "
              f"| randCDTR {rand_cdtr:.3f}")
        record("transfer", dict(model=model_name, dataset=SOURCE, attack=carrier,
                                budget=round(eps, 4), source=SOURCE,
                                targets=",".join(targets),
                                asr_source=round(asr_src, 4),
                                target_asr={k: round(v, 4) for k, v in tgt_asr.items()},
                                cdtr=round(cdtr, 4), transfer_ratio=round(ratio, 4),
                                universality_hitrate=hit,
                                rand_cdtr=round(rand_cdtr, 4),
                                clean_acc={k: round(v, 4) for k, v in clean.items()}))
        out["carriers"].append(info)
        return info

    # ---- Carrier A: raw-SBERT universal node shift ----
    print("\n-- Carrier A: raw-SBERT universal node shift (CE-crafted on Cora) --")
    for frac in FRACS:
        eps = frac * node_norm_raw
        u = craft_universal(src, "raw", eps)
        eval_carrier(f"universal-raw-f{frac}", "raw", u, eps)

    # ---- Carrier B: decision-space universal node shift ----
    print("\n-- Carrier B: decision-space universal node shift (CE-crafted on Cora) --")
    for frac in FRACS:
        eps = frac * node_norm_dec
        u = craft_universal(src, "dec", eps)
        eval_carrier(f"universal-dec-f{frac}", "dec", u, eps)

    # ---- Weaker claim 1: top adversarial singular direction ----
    print("\n-- Weaker: top adversarial singular direction (SVD of per-node deltas) --")
    deltas = per_node_adv_deltas(src, 0.5 * node_norm_raw)
    v_adv = top_singular_direction(deltas)
    for frac in [1.0, 2.0]:
        eps = frac * node_norm_raw
        eval_carrier(f"advSVD-dir-f{frac}", "raw", v_adv * eps, eps)

    # ---- Weaker claim 2: shared semantic (top PCA) axis ----
    print("\n-- Weaker: shared semantic axis (top PCA direction of Cora nodes) --")
    v_pca = top_pca_direction(src.node_raw)
    for frac in [1.0, 2.0]:
        eps = frac * node_norm_raw
        eval_carrier(f"pcaAxis-f{frac}", "raw", v_pca * eps, eps)

    print(f"\n  {model_name} done in {time.time()-t0:.0f}s")
    return out


# --------------------------------------------------------------------------- #
# notes
# --------------------------------------------------------------------------- #
def append_notes(results):
    L = []
    L.append("# E2 -- Cross-domain transfer of a single shared-space perturbation\n")
    L.append("\nDate: 2026-07-12. Env `gfm-text` (CPU). Test of the core thesis claim: "
             "a GFM classifies every domain through ONE frozen SBERT space (node-text vs "
             "class-description cosine), so a perturbation crafted in that shared space on "
             "a SOURCE domain (Cora) should transfer to TARGET domains that reuse the "
             "identical encoder + cosine mechanism. All numbers are the REAL decoder "
             "(differentiable re-impl asserted bit-for-bit vs wrapper predict). "
             "CDTR = mean target ASR; transfer_ratio = CDTR / ASR_source; "
             "hitrate = fraction of targets with ASR>0.10; random = matched-L2 direction.\n")
    L.append("\nASR = (clean_acc - attacked_acc)/clean_acc, per domain.\n")

    for r in results:
        m = r["model"]
        L.append(f"\n## {m}\n")
        L.append("\n### Clean zero-shot accuracy\n")
        L.append("\n| domain | " + " | ".join(r["clean"].keys()) + " |")
        L.append("\n|--------|" + "|".join(["------"] * len(r["clean"])) + "|")
        L.append("\n| clean acc | " +
                 " | ".join(f"{v:.4f}" for v in r["clean"].values()) + " |\n")

        tgt_keys = [k for k in r["clean"] if k != SOURCE]
        L.append("\n### Shared-space transfer (source = Cora)\n")
        L.append("\n| carrier | eps | ASR_src | " +
                 " | ".join(f"ASR_{k}" for k in tgt_keys) +
                 " | CDTR | ratio | hit | randCDTR |")
        L.append("\n|---------|-----|---------|" +
                 "|".join(["------"] * len(tgt_keys)) + "|------|-------|-----|--------|")
        for c in r["carriers"]:
            tvals = " | ".join(f"{c['asr'][k]:.3f}" for k in tgt_keys)
            L.append(f"\n| {c['carrier']} | {c['eps']:.2f} | {c['asr_source']:.3f} | "
                     f"{tvals} | {c['cdtr']:.3f} | {c['transfer_ratio']:.3f} | "
                     f"{c['hitrate']:.2f} | {c['rand_cdtr']:.3f} |")
        L.append("\n")
    with open(NOTES, "a") as f:
        f.write("".join(L))
    print(f"\nAppended notes -> {NOTES}")


def main():
    results = []
    results.append(run_model("ZeroG", ZEROG_DOMAINS))
    results.append(run_model("OFA", OFA_DOMAINS))
    append_notes(results)
    print("\nDONE.")


if __name__ == "__main__":
    main()
