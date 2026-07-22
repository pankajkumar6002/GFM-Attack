"""E2-SOCIAL -- REAL cross-domain-family transfer: citation -> social.

The existing E2 (transfer_e2.py) crafts a single shared-space perturbation on Cora
and transfers it to Citeseer/Pubmed -- all CITATION graphs. One can object that
"cross-domain" there is really citation->citation (near-neighbour). This script
answers that objection directly: it crafts the SAME shared-space perturbation on
Cora (citation) and transfers it, UNCHANGED, to reddit and instagram -- ZeroG's two
SOCIAL-network datasets (binary user classification: popular/normal, commercial/
normal). That is a genuine domain-FAMILY gap (citation -> social), not a texture swap.

Only ZeroG ships social-domain data; OFA ships no social graph, so this is a
ZeroG-only test (stated as such). Source = Cora, targets = {reddit, instagram}.
All numbers are read off the REAL ZeroG cosine decoder (bit-for-bit vs predict()).
Random = matched-L2 direction. Reuses the crafting/eval machinery of transfer_e2.

Run (CPU):  conda activate gfm-text && python scripts/transfer_e2_social.py
"""
from __future__ import annotations

import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from gfmattack.models.zerog_wrapper import ZeroGGFM
from gfmattack.eval.metrics import (
    attack_success_rate,
    cross_domain_transfer_rate,
    transfer_ratio,
    universality_hitrate,
)
from gfmattack.eval.results import record
import transfer_e2 as E2   # ZeroGDomain, craft_universal, apply_universal, etc.

torch.set_num_threads(8)   # tiny crafting matmuls thrash on many threads; embeddings are cached
SOURCE = "Cora"
TARGETS = ["reddit", "instagram"]
DOMAINS = [SOURCE] + TARGETS
FRACS = [0.5, 1.0, 2.0]
SEED = 0
NOTES = os.path.join(ROOT, "third_party", "E2_TRANSFER_NOTES.md")


def acc(logits, y, test):
    return (logits.argmax(-1)[test] == y[test]).float().mean().item()


def main():
    t0 = time.time()
    print("=" * 70)
    print("E2-SOCIAL: citation (Cora) -> social (reddit, instagram) [ZeroG]")
    print("=" * 70)
    gfm = ZeroGGFM(device="cpu", use_prompt_bp=True, if_norm=True, R=10)
    doms = {}
    for d in DOMAINS:
        te = time.time()
        doms[d] = E2.ZeroGDomain(gfm, d)
        print(f"  built {d} in {time.time()-te:.0f}s "
              f"(N={len(doms[d].node_raw)}, C={doms[d].cls_raw.shape[0]})")

    # clean acc + decoder faithfulness
    clean = {}
    print("\n-- clean zero-shot accuracy (real predict) --")
    for name, dom in doms.items():
        real = dom.predict_real()
        a = acc(real, dom.y, dom.test)
        dev = (dom.decode_from_raw(dom.node_raw) - real).abs().max().item()
        assert dev < 1e-4, f"{name}: decode dev {dev:.2e}"
        clean[name] = a
        print(f"   {name:10s} N={len(dom.node_raw):6d} C={dom.cls_raw.shape[0]} "
              f"clean {a:.4f} (dev {dev:.1e})")

    src = doms[SOURCE]
    nn_raw = src.node_raw.norm(dim=-1).mean().item()
    nn_dec = src.node_dec.norm(dim=-1).mean().item()
    carriers = []

    def eval_carrier(carrier, space, u, eps):
        g = torch.Generator().manual_seed(SEED)
        u_rand = torch.randn(u.shape, generator=g)
        u_rand = u_rand / u_rand.norm() * u.norm()
        asr, rand_asr, accs = {}, {}, {}
        for name, dom in doms.items():
            a = acc(E2.apply_universal(dom, u, space), dom.y, dom.test)
            a_r = acc(E2.apply_universal(dom, u_rand, space), dom.y, dom.test)
            accs[name] = a
            asr[name] = attack_success_rate(clean[name], a)
            rand_asr[name] = attack_success_rate(clean[name], a_r)
        asr_src = asr[SOURCE]
        tgt_asr = {k: v for k, v in asr.items() if k != SOURCE}
        cdtr = cross_domain_transfer_rate(asr, SOURCE)
        ratio = transfer_ratio(cdtr, asr_src)
        hit = universality_hitrate(tgt_asr, tau=0.10)
        rand_cdtr = cross_domain_transfer_rate(rand_asr, SOURCE)
        info = dict(carrier=carrier, space=space, eps=round(eps, 4),
                    asr=asr, asr_source=asr_src, cdtr=cdtr,
                    transfer_ratio=ratio, hitrate=hit, rand_asr=rand_asr,
                    rand_cdtr=rand_cdtr)
        print(f"   [{carrier:20s} eps {eps:6.3f}] ASR_src {asr_src:.3f} | " +
              " ".join(f"{k}:{v:.3f}(rnd {rand_asr[k]:.3f})" for k, v in tgt_asr.items()) +
              f" | CDTR {cdtr:.3f} ratio {ratio:.3f} hit {hit:.2f} randCDTR {rand_cdtr:.3f}")
        record("transfer", dict(model="ZeroG", dataset=SOURCE,
                                attack=f"social-{carrier}", budget=round(eps, 4),
                                source=SOURCE, targets=",".join(TARGETS),
                                domain_gap="citation->social",
                                asr_source=round(asr_src, 4),
                                target_asr={k: round(v, 4) for k, v in tgt_asr.items()},
                                cdtr=round(cdtr, 4), transfer_ratio=round(ratio, 4),
                                universality_hitrate=hit, rand_cdtr=round(rand_cdtr, 4),
                                clean_acc={k: round(v, 4) for k, v in clean.items()}))
        carriers.append(info)
        return info

    print("\n-- Carrier A: raw-SBERT universal node shift (CE-crafted on Cora) --")
    for frac in FRACS:
        eps = frac * nn_raw
        eval_carrier(f"A-raw-f{frac}", "raw", E2.craft_universal(src, "raw", eps), eps)

    print("\n-- Carrier B: decision-space universal node shift (CE-crafted on Cora) --")
    for frac in FRACS:
        eps = frac * nn_dec
        eval_carrier(f"B-dec-f{frac}", "dec", E2.craft_universal(src, "dec", eps), eps)

    print("\n-- Weaker: top adversarial singular direction (SVD of per-node deltas) --")
    deltas = E2.per_node_adv_deltas(src, 0.5 * nn_raw)
    v_adv = E2.top_singular_direction(deltas)
    for frac in [1.0, 2.0]:
        eps = frac * nn_raw
        eval_carrier(f"advSVD-f{frac}", "raw", v_adv * eps, eps)

    print("\n-- Weaker: shared semantic axis (top PCA direction of Cora nodes) --")
    v_pca = E2.top_pca_direction(src.node_raw)
    for frac in [1.0, 2.0]:
        eps = frac * nn_raw
        eval_carrier(f"pcaAxis-f{frac}", "raw", v_pca * eps, eps)

    append_notes(clean, carriers)
    print(f"\nDONE in {time.time()-t0:.0f}s")


def append_notes(clean, carriers):
    L = ["\n\n## REAL cross-domain-FAMILY transfer: citation -> social (ZeroG, 2026-07-12)\n"]
    L.append(
        "\nAddresses the objection that the earlier E2 is citation-only "
        "(Cora->Citeseer->Pubmed, all citation graphs). Here the SAME shared-space "
        "perturbation is CE-crafted on Cora (citation) and applied UNCHANGED to "
        "reddit and instagram -- ZeroG's SOCIAL-network datasets (binary user "
        "classification). This is a genuine domain-FAMILY gap. OFA ships no social "
        "graph, so this is ZeroG-only. All numbers are the real cosine decoder; "
        "random = matched-L2 direction. CDTR = mean target ASR; transfer_ratio = "
        "CDTR / ASR_source; hit = fraction of targets with ASR>0.10.\n")
    L.append("\n### Clean zero-shot accuracy\n")
    L.append("\n| " + " | ".join(clean.keys()) + " |")
    L.append("\n|" + "|".join(["------"] * len(clean)) + "|")
    L.append("\n| " + " | ".join(f"{v:.4f}" for v in clean.values()) + " |\n")
    L.append("\n### Citation -> social transfer (source = Cora)\n")
    L.append("\n| carrier | eps | ASR_Cora | ASR_reddit | ASR_instagram | "
             "CDTR | ratio | hit | randCDTR |")
    L.append("\n|---------|-----|----------|------------|---------------|"
             "------|-------|-----|--------|")
    for c in carriers:
        L.append(f"\n| {c['carrier']} | {c['eps']:.2f} | {c['asr_source']:.3f} | "
                 f"{c['asr']['reddit']:.3f} | {c['asr']['instagram']:.3f} | "
                 f"{c['cdtr']:.3f} | {c['transfer_ratio']:.3f} | {c['hitrate']:.2f} | "
                 f"{c['rand_cdtr']:.3f} |")
    L.append("\n")
    with open(NOTES, "a") as f:
        f.write("".join(L))
    print(f"Appended notes -> {NOTES}")


if __name__ == "__main__":
    main()
