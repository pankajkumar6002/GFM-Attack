"""E5 (text) -- CROSS-MODEL surrogate transfer of a class-embedding attack.

Gray/black-box story: the attacker has NO gradient access to the victim GFM. It
crafts a class-embedding perturbation in the SHARED SBERT space against a
SURROGATE text-GFM and applies the SAME per-class delta to a DIFFERENT victim
text-GFM on the same dataset. Both ZeroG and OFA read the identical frozen SBERT
encoder (sentence-transformers/multi-qa-distilbert-cos-v1, 768-d) and decode by
cosine(node, class). So a perturbation of the class geometry crafted on one may
transfer to the other even though the victim's pooling, decoder pipeline
(ZeroG: standardize + belief-prop; OFA: L2 + cosine) and gradients are unseen.

Two directions on each shared dataset (Cora, Pubmed):
  ZeroG (surrogate) -> OFA (victim)
  OFA   (surrogate) -> ZeroG (victim)

The crafted per-class delta (surrogate budget = frac x mean surrogate class-row
norm) is applied VERBATIM to the victim's class matrix (class rows aligned by
label name). The victim is compared to a random per-class delta control matched
to the SAME per-class L2 norms. Every number is the real victim decoder.

Both models share the SBERT encoder, so no HKUDS-style module collision: this
runs in ONE process. Records into results.json section "transfer"
(cross_model=True) and appends third_party/CROSSMODEL_NOTES.md.

Run (CPU):  conda activate gfm-text && python scripts/transfer_crossmodel_text.py
"""
from __future__ import annotations

import os
import sys
from statistics import mean

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import attack_text_classemb as tc  # ZeroGText / OFAText adapters + decoders
from gfmattack.eval.results import record

DEV = torch.device("cpu")
NOTES = os.path.join(ROOT, "third_party", "CROSSMODEL_NOTES.md")
DATASETS = ["Cora"]  # shared by ZeroG+OFA at Cora/Citeseer scale (OFA has no Citeseer)
FRACS = [0.10, 0.20]
SEEDS = [0, 1]
CLASS_STEPS = 300


def build(name, ds):
    """Instantiate a text adapter for `ds` (patch module-global DATASET)."""
    tc.DATASET = ds
    return (tc.ZeroGText() if name == "ZeroG" else tc.OFAText())


def acc(m, cls_raw):
    logits = m.decode_class(cls_raw)[m.test]
    return (logits.argmax(-1) == m.y[m.test]).float().mean().item()


def craft_delta(m, eps, seed, steps=CLASS_STEPS):
    """Per-class CE-max delta on the surrogate class matrix, seeded init."""
    cls0 = m.cls_raw.clone()
    y = m.y[m.test]
    g = torch.Generator(device=DEV).manual_seed(seed)
    delta = (torch.randn(cls0.shape, generator=g) * 1e-3).requires_grad_(True)
    opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.15)
    for _ in range(steps):
        opt.zero_grad()
        logits = m.decode_class(cls0 + delta)[m.test]
        (-F.cross_entropy(logits, y)).backward()
        opt.step()
        with torch.no_grad():
            delta.data = tc.project_rows_l2(delta.data, eps)
    return delta.detach()


def align_perm(surr, vic):
    """Map surrogate class row i -> victim class row perm[i], by label name.

    ZeroG stores ds.label_text, OFA stores ds.label_names. Fall back to identity
    (canonical Cora/Pubmed order) if names do not line up 1:1.
    """
    def names(m):
        ds = m.ds
        raw = getattr(ds, "label_text", None) or getattr(ds, "label_names", None)
        return [str(x).strip().lower() for x in raw]
    sn, vn = names(surr), names(vic)
    C = surr.cls_raw.shape[0]
    if len(sn) != len(vn) or len(vn) != C:
        return list(range(C)), False
    perm, used, ok = [], set(), True
    for s in sn:
        # match by containment (label vs description) either way
        hit = None
        for j, v in enumerate(vn):
            if j in used:
                continue
            if s == v or s in v or v in s:
                hit = j
                break
        if hit is None:
            ok = False
            hit = len(perm)  # positional fallback
        perm.append(hit)
        used.add(hit)
    if sorted(perm) != list(range(C)):
        return list(range(C)), False
    return perm, ok


def rand_delta_like(delta, seed):
    """Random per-class delta with the same per-class L2 norms as `delta`."""
    g = torch.Generator(device=DEV).manual_seed(1000 + seed)
    r = torch.randn(delta.shape, generator=g)
    r = r / r.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return r * delta.norm(dim=-1, keepdim=True)


def asr(clean, atk):
    return (clean - atk) / clean if clean > 0 else 0.0


def run_pair(surr_name, vic_name, cache):
    rows = []
    for ds in DATASETS:
        surr = cache[(surr_name, ds)]
        vic = cache[(vic_name, ds)]
        perm, name_ok = align_perm(surr, vic)
        perm_t = torch.tensor(perm)
        cls_norm = surr.cls_raw.norm(dim=-1).mean().item()
        s_clean = acc(surr, surr.cls_raw)
        v_clean = acc(vic, vic.cls_raw)
        for frac in FRACS:
            eps = frac * cls_norm
            for seed in SEEDS:
                delta = craft_delta(surr, eps, seed)
                # surrogate self-eval
                s_atk = acc(surr, surr.cls_raw + delta)
                # apply verbatim to victim, class rows aligned surr i -> vic perm[i]
                v_delta = torch.zeros_like(vic.cls_raw)
                v_delta[perm_t] = delta
                v_atk = acc(vic, vic.cls_raw + v_delta)
                # random control on victim, matched per-class L2 (row-permuted too)
                r_delta = torch.zeros_like(vic.cls_raw)
                r_delta[perm_t] = rand_delta_like(delta, seed)
                v_rnd = acc(vic, vic.cls_raw + r_delta)
                s_asr, v_asr, r_asr = (asr(s_clean, s_atk), asr(v_clean, v_atk),
                                       asr(v_clean, v_rnd))
                tr = v_asr / s_asr if s_asr > 1e-9 else 0.0
                row = dict(pair="text", direction=f"{surr_name}->{vic_name}",
                           surrogate=surr_name, victim=vic_name, dataset=ds,
                           budget=frac, seed=seed, name_aligned=name_ok,
                           eps=round(eps, 4),
                           surrogate_metric="acc", victim_metric="acc",
                           surrogate_clean=round(s_clean, 4),
                           surrogate_attacked=round(s_atk, 4),
                           surrogate_asr=round(s_asr, 4),
                           victim_clean=round(v_clean, 4),
                           victim_attacked=round(v_atk, 4),
                           victim_asr=round(v_asr, 4),
                           victim_random=round(v_rnd, 4),
                           random_asr=round(r_asr, 4), transfer_rate=round(tr, 4))
                rows.append(row)
                rec = dict(row)
                rec.update(cross_model=True, model=vic_name, dataset=ds,
                           attack=f"crossmodel-{surr_name}->{vic_name}-classemb")
                record("transfer", rec)
                print(f"[{surr_name}->{vic_name} {ds} f{frac:.2f} s{seed}] "
                      f"surrASR {s_asr:.3f} | vicASR {v_asr:.3f} | "
                      f"randASR {r_asr:.3f} | transfer {tr:.3f} "
                      f"(name_aligned={name_ok})", flush=True)
    return rows


def append_notes(rows):
    L = ["\n\n## Text pair: cross-MODEL surrogate transfer (E5, 2026-07-13)\n"]
    L.append(
        "\nEnv `gfm-text`, CPU. Attacker has NO gradient access to the victim. A per-class "
        "class-embedding delta crafted on the SURROGATE (per-class L2 budget = frac x mean "
        "surrogate class-row norm, CE-max over test nodes) is applied VERBATIM to the "
        "VICTIM's class matrix (class rows aligned by label name), whose own cosine decoder "
        "re-reads it. Both models share the frozen SBERT encoder "
        "(multi-qa-distilbert-cos-v1, 768-d). Random = per-class random delta matched to the "
        "transferred delta's per-class L2 norms, applied to the victim. Metric = zero-shot "
        "node-class accuracy (text-space decoder). ASR = fractional acc drop; transfer rate "
        "= victim ASR / surrogate ASR. 2 seeds, averaged below.\n")
    L.append("\n| dir | dataset | budget | surr ASR | victim ASR | victim ASR (rand) | transfer |")
    L.append("\n|-----|---------|--------|----------|------------|-------------------|----------|")
    agg = {}
    for r in rows:
        agg.setdefault((r["direction"], r["dataset"], r["budget"]), []).append(r)
    for k in sorted(agg):
        rs = agg[k]
        d, ds, b = k
        L.append(
            f"\n| {d} | {ds} | {b:.0%} | "
            f"{mean(x['surrogate_asr'] for x in rs):.3f} | "
            f"{mean(x['victim_asr'] for x in rs):.3f} | "
            f"{mean(x['random_asr'] for x in rs):.3f} | "
            f"{mean(x['transfer_rate'] for x in rs):.3f} |")
    L.append("\n")
    with open(NOTES, "a") as f:
        f.write("".join(L))
    print(f"\nAppended text cross-model results to {NOTES}")


def main():
    cache = {}
    for name in ("ZeroG", "OFA"):
        for ds in DATASETS:
            print(f"[load] {name} {ds}", flush=True)
            cache[(name, ds)] = build(name, ds)
    rows = []
    rows += run_pair("ZeroG", "OFA", cache)
    rows += run_pair("OFA", "ZeroG", cache)
    append_notes(rows)


if __name__ == "__main__":
    main()
