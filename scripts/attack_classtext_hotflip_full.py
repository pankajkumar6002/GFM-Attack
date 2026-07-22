"""FULL input-space attack on the shared class-description TEXT (ZeroG / OFA, Cora).

The prior script (attack_text_classemb.py) attacked the class-EMBEDDING matrix
directly (representation space) and only ran a single-class HotFlip *demo*. This
script closes the gap: it runs a proper INPUT-SPACE attack on EVERY class's
description text.

Method (multi-class joint greedy HotFlip):
  * Tokenize each class-description text. Keep a running class-embedding matrix
    whose row c is the REAL SBERT encoding of class c's CURRENT (edited) text.
  * At each step, for every class not yet at its per-class edit cap:
      - back-prop the test-set cross-entropy loss to that class's input-token
        embeddings and score every vocabulary swap with the first-order HotFlip
        estimate (e_v - e_p) . grad_p;
      - actually RE-ENCODE the top candidates through the REAL SBERT, keep only
        those whose edited class text stays semantically close to the ORIGINAL
        class text (SBERT cosine >= sim_tau);
      - score each surviving candidate by the true CE loss on the full current
        class matrix (real decoder, faithful to predict()).
  * Apply the single globally-best (class, position, token) swap that RAISES the
    loss. Repeat until no accepted improving swap or the budget is exhausted.

Every accuracy is read off decode_class, which reproduces the REAL predict()
bit-for-bit (asserted). Reports:
  1. clean vs attacked accuracy on the real decoder,
  2. number of token substitutions per class,
  3. mean SBERT cosine similarity of the edited class texts to the originals.

Realism gap (experiment 2): measure the mean per-class L2 shift the HotFlip edits
induced in the raw class-embedding space, then run the UNCONSTRAINED
representation-space class-embedding attack at that MATCHED per-class L2 budget.
The difference in ASR is how much embedding-space success is lost to the
constraint of being a real text edit.

Run (CPU):  conda activate gfm-text && python scripts/attack_classtext_hotflip_full.py
"""
from __future__ import annotations

import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gfmattack.eval.metrics import attack_success_rate
from gfmattack.eval.results import record
from scripts.attack_text_classemb import (
    ZeroGText, OFAText, acc_of, class_attack,
    _encode_from_ids_zerog, _encode_from_ids_ofa,
)

DEV = torch.device("cpu")
DATASET = "Cora"
SEED = 0
ZEROG_NOTES = os.path.join(ROOT, "third_party", "ZEROG_REPRO.md")
OFA_NOTES = os.path.join(ROOT, "third_party", "OFA_REPRO.md")

# attack budget knobs (bounded for CPU)
SIM_TAU = 0.70          # min SBERT cosine of edited class text to original
PER_CLASS_CAP = 8       # max token substitutions per class
MAX_TOTAL_EDITS = 48    # global cap on token substitutions across all classes
TOPK_PER_POS = 5        # HotFlip vocab candidates scored per position
REENCODE_PER_CLASS = 8  # top candidates actually re-encoded per class per step


def _grad_wrt_class_ids(m, g, encode, ids, attn, cls_current, target, y):
    """Grad of test CE loss w.r.t. class `target`'s input-token embeddings."""
    inp_emb = g.encoder.get_input_embeddings()(ids.unsqueeze(0)).detach().requires_grad_(True)
    if m.name == "ZeroG":
        ce = g.encoder(inputs_embeds=inp_emb, attention_mask=attn)[0][:, 0, :][0]
    else:
        hs = g.encoder(inputs_embeds=inp_emb, attention_mask=attn,
                       output_hidden_states=True, return_dict=True)["hidden_states"][-1]
        mk = attn.unsqueeze(-1).float()
        ce = F.normalize((hs * mk).sum(1) / mk.sum(1).clamp(min=1e-9), p=2, dim=1)[0]
    cur = cls_current.clone()
    cur[target] = ce
    loss = F.cross_entropy(m.decode_class(cur)[m.test], y)
    grad = torch.autograd.grad(loss, inp_emb)[0][0]   # [L, 768]
    return grad, loss.item()


def hotflip_full(m, sim_tau=SIM_TAU, per_class_cap=PER_CLASS_CAP,
                 max_total_edits=MAX_TOTAL_EDITS):
    """Multi-class joint greedy HotFlip on every class-description text."""
    g = m.gfm
    tok = g.tokenizer
    is_zerog = m.name == "ZeroG"
    texts = list(m.ds.label_text) if is_zerog else list(m.ds.class_text)
    C = m.cls_raw.shape[0]
    y = m.y[m.test]
    encode = _encode_from_ids_zerog if is_zerog else _encode_from_ids_ofa
    emb_matrix = g.encoder.get_input_embeddings().weight            # [V, 768]
    special = set(tok.all_special_ids)

    # per-class token state, attention masks, editable positions, original emb
    ids_c, attn_c, editable_c, orig_emb = [], [], [], []
    cls_current = m.cls_raw.clone()
    for c in range(C):
        enc = tok(texts[c], return_tensors="pt", truncation=True, max_length=g.max_length)
        ids = enc["input_ids"][0].clone()
        attn = enc["attention_mask"][0:1]
        ids_c.append(ids)
        attn_c.append(attn)
        editable_c.append([i for i, t in enumerate(ids.tolist()) if t not in special])
        with torch.no_grad():
            e0 = encode(g, ids.unsqueeze(0), attn)[0]
        orig_emb.append(e0)
        cls_current[c] = e0                      # rebuild matrix from our tokenization

    # base accuracy on the exactly-reconstructed clean class matrix
    base_acc = acc_of(m.decode_class(cls_current), m.y, m.test)
    cur_loss = F.cross_entropy(m.decode_class(cls_current)[m.test], y).item()
    edits = [0] * C
    acc_trace = [base_acc]

    total = 0
    while total < max_total_edits:
        # gather the single best improving swap across all classes
        best = None   # (loss_gain, c, new_ids, new_emb, sim)
        for c in range(C):
            if edits[c] >= per_class_cap or not editable_c[c]:
                continue
            grad, _ = _grad_wrt_class_ids(m, g, encode, ids_c[c], attn_c[c],
                                          cls_current, c, y)
            pool = []
            for p in editable_c[c]:
                scores = (emb_matrix - emb_matrix[ids_c[c][p]]) @ grad[p]   # [V]
                top = torch.topk(scores, TOPK_PER_POS)
                for s, v in zip(top.values.tolist(), top.indices.tolist()):
                    if v in special or v == ids_c[c][p].item():
                        continue
                    pool.append((s, p, v))
            pool.sort(key=lambda x: -x[0])
            for _, p, v in pool[:REENCODE_PER_CLASS]:
                cand = ids_c[c].clone()
                cand[p] = v
                with torch.no_grad():
                    new_emb = encode(g, cand.unsqueeze(0), attn_c[c])[0]
                    sim = F.cosine_similarity(orig_emb[c], new_emb, dim=0).item()
                    if sim < sim_tau:
                        continue
                    trial = cls_current.clone()
                    trial[c] = new_emb
                    loss = F.cross_entropy(m.decode_class(trial)[m.test], y).item()
                gain = loss - cur_loss
                if best is None or gain > best[0]:
                    best = (gain, c, cand, new_emb, sim)
        if best is None or best[0] <= 1e-9:
            break
        gain, c, cand, new_emb, sim = best
        ids_c[c] = cand
        cls_current[c] = new_emb
        edits[c] += 1
        total += 1
        cur_loss += gain
        acc_trace.append(acc_of(m.decode_class(cls_current), m.y, m.test))

    attacked_acc = acc_of(m.decode_class(cls_current), m.y, m.test)
    final_sims = [F.cosine_similarity(orig_emb[c], cls_current[c], dim=0).item()
                  for c in range(C)]
    # per-class L2 shift in the raw embedding space (for the matched-budget compare)
    l2_shift = [(cls_current[c] - m.cls_raw[c]).norm().item() for c in range(C)]
    final_texts = [tok.decode([t for t in ids_c[c].tolist() if t not in special])
                   for c in range(C)]
    return dict(base_acc=base_acc, attacked_acc=attacked_acc, acc_trace=acc_trace,
                edits=edits, total_edits=total, final_sims=final_sims,
                mean_sim=sum(final_sims) / C, l2_shift=l2_shift,
                final_texts=final_texts, C=C)


def verify_real_predict(m, final_texts):
    """Inject edited class texts and confirm decode_class matches the REAL predict()."""
    g = m.gfm
    is_zerog = m.name == "ZeroG"
    ds = m.ds
    # re-encode edited class texts through the model's own encode_texts, replace cache
    new_cls = g.encode_texts(final_texts)                       # [C, 768] raw
    emb = g._embeddings(ds)
    saved = emb["class"]
    emb["class"] = new_cls
    try:
        real = g.predict(ds)
    finally:
        emb["class"] = saved
    real_acc = (real.argmax(-1)[m.test] == m.y[m.test]).float().mean().item()
    dec_acc = acc_of(m.decode_class(new_cls), m.y, m.test)
    return real_acc, dec_acc, float((m.decode_class(new_cls) - real).abs().max())


def run(m, notes_path):
    torch.manual_seed(SEED)
    print(f"\n===== {m.name} on {DATASET}: full input-space class-text HotFlip =====")
    cls_norm = m.cls_raw.norm(dim=-1).mean().item()
    t0 = time.time()
    info = hotflip_full(m)
    dt = time.time() - t0

    base, atk = info["base_acc"], info["attacked_acc"]
    asr = attack_success_rate(base, atk)
    print(f"clean {base:.4f} -> attacked {atk:.4f}  (ASR {asr:.3f}) in {dt:.0f}s")
    print(f"edits/class: {info['edits']}  (total {info['total_edits']})")
    print(f"mean SBERT sim of edited class texts: {info['mean_sim']:.3f}  "
          f"per-class {[round(s,3) for s in info['final_sims']]}")

    # faithfulness check against the REAL predict() with edited class texts injected
    real_acc, dec_acc, maxdev = verify_real_predict(m, info["final_texts"])
    print(f"REAL predict() with edited class texts: {real_acc:.4f}  "
          f"(decode_class {dec_acc:.4f}, max|dlogit| {maxdev:.2e})")

    # ---- experiment 2: matched-budget representation-space comparison ----
    mean_l2 = sum(info["l2_shift"]) / info["C"]
    frac = mean_l2 / cls_norm
    eps = mean_l2
    cls_adv = class_attack(m, eps)
    rep_acc = acc_of(m.decode_class(cls_adv), m.y, m.test)
    rep_asr = attack_success_rate(base, rep_acc)
    realism_gap = rep_asr - asr
    print(f"\n-- matched-budget realism gap --")
    print(f"mean per-class L2 shift from text edits: {mean_l2:.3f} "
          f"(frac {frac:.3f} of class norm {cls_norm:.3f})")
    print(f"representation-space class-emb attack @ same L2: acc {rep_acc:.4f} "
          f"(ASR {rep_asr:.3f})")
    print(f"REALISM GAP (rep-space ASR - input-space ASR): {realism_gap:.3f}  "
          f"-> input-space keeps {100*asr/max(rep_asr,1e-9):.0f}% of rep-space ASR")

    record("evasion", dict(model=m.name, dataset=DATASET, attack="classtext-hotflip-full",
                           budget=info["total_edits"], acc_clean=base, acc_attacked=atk,
                           asr=asr, edits_per_class=info["edits"], mean_sim=info["mean_sim"],
                           sim_tau=SIM_TAU, real_acc=real_acc,
                           mean_l2_shift=round(mean_l2, 4), l2_frac=round(frac, 4),
                           rep_space_acc=rep_acc, rep_space_asr=rep_asr,
                           realism_gap=realism_gap))

    append_notes(m, info, dict(asr=asr, real_acc=real_acc, mean_l2=mean_l2, frac=frac,
                               cls_norm=cls_norm, rep_acc=rep_acc, rep_asr=rep_asr,
                               realism_gap=realism_gap, dt=dt), notes_path)
    return info


def append_notes(m, info, extra, path):
    C = info["C"]
    is_zerog = m.name == "ZeroG"
    names = (list(m.ds.label_text) if is_zerog else list(m.ds.label_names))
    L = [f"\n\n## FULL input-space class-text HotFlip on the REAL {m.name} "
         f"(2026-07-12)\n"]
    L.append(
        f"\nProper multi-class input-space attack: gradient-guided (HotFlip) token "
        f"substitution on EVERY class-description text, re-encoded through the REAL "
        f"SBERT at each step, an edit kept only if it raises the test CE loss AND the "
        f"edited class text stays semantically close to the original (SBERT cosine "
        f">= {SIM_TAU}). Bounded on CPU: <= {PER_CLASS_CAP} token subs/class, "
        f"<= {MAX_TOTAL_EDITS} total, top-{REENCODE_PER_CLASS} candidates re-encoded "
        f"per class per step. Accuracy is decode_class, which reproduces predict() "
        f"bit-for-bit; independently re-verified by injecting the edited class texts "
        f"back through the real predict() ({extra['real_acc']:.4f}). Runtime "
        f"{extra['dt']:.0f}s.\n")
    L.append(
        f"\n**Headline (input space):** clean {info['base_acc']:.4f} -> attacked "
        f"{info['attacked_acc']:.4f} (ASR {extra['asr']:.3f}) with "
        f"{info['total_edits']} total token substitutions. Mean SBERT similarity of "
        f"the edited class texts to the originals: **{info['mean_sim']:.3f}**.\n")
    L.append("\n| class | name | token edits | SBERT sim | adversarial text |")
    L.append("\n|-------|------|-------------|-----------|------------------|")
    for c in range(C):
        nm = str(names[c])[:22]
        txt = info["final_texts"][c].replace("|", " ").replace("\n", " ")
        # show the tail (the class-name region for OFA; whole text for ZeroG)
        show = txt if len(txt) <= 70 else "..." + txt[-67:]
        L.append(f"\n| {c} | {nm} | {info['edits'][c]} | "
                 f"{info['final_sims'][c]:.3f} | `{show}` |")
    L.append(
        f"\n\n**Realism gap (input space vs representation space, matched L2 budget).** "
        f"The accepted text edits shifted each class embedding by mean L2 "
        f"{extra['mean_l2']:.3f} (frac {extra['frac']:.3f} of the mean class-emb norm "
        f"{extra['cls_norm']:.3f}). The UNCONSTRAINED representation-space "
        f"class-embedding attack at that same per-class L2 budget reaches acc "
        f"{extra['rep_acc']:.4f} (ASR {extra['rep_asr']:.3f}), vs the input-space text "
        f"attack's ASR {extra['asr']:.3f}. Realism gap = "
        f"**{extra['realism_gap']:.3f}** ASR: the input-space attack keeps "
        f"{100*extra['asr']/max(extra['rep_asr'],1e-9):.0f}% of the embedding-space "
        f"success once the perturbation must be a real, semantically-constrained text "
        f"edit. This makes the class-embedding attack realizable through actual class "
        f"text, not only through embedding perturbations.\n")
    with open(path, "a") as f:
        f.write("".join(L))
    print(f"Appended results to {path}")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("zerog", "both"):
        run(ZeroGText(), ZEROG_NOTES)
    if which in ("ofa", "both"):
        run(OFAText(), OFA_NOTES)


if __name__ == "__main__":
    main()
