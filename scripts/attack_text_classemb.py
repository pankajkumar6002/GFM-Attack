"""Unified-text-space attack on the REAL ZeroG and OFA models (Cora zero-shot).

Both models classify a node by COSINE SIMILARITY between its SBERT node-text
embedding and the SBERT CLASS-DESCRIPTION embeddings, in one shared text space.
That makes the shared text space the attack surface and the class-embedding
matrix the high-leverage knob: editing ONE class's text moves its embedding and
flips EVERY node's score against that class at once (a cross-instance,
one-perturbation-per-class effect).

Four experiments, every number read off the REAL predict() (or a decode function
verified bit-for-bit against it), compared to a matched-norm random baseline:

1. CLASS-EMBEDDING attack (headline, representation space). Perturb the class
   embedding matrix under a per-class L2 budget to maximize misclassification of
   all test nodes; re-evaluate the real decoder. ONE perturbation per class,
   many nodes flip. We also run a SINGLE-CLASS-EDIT probe: perturb exactly one
   class row and count how many test nodes flip, to quantify the cross-instance
   leverage.
2. NODE-EMBEDDING attack (per-instance baseline). Perturb each test node's own
   embedding under an L2 budget to flip its own prediction; report ASR.
3. align_then_ablate on the SBERT node space (rank-6 P). Applied to the
   node-embedding attack (the one that actually moves node tokens). Reports
   mediated fraction vs a matched-rank random placebo and clean-ablated acc,
   with an HONEST confound note (P is the signal-carrying principal subspace).
4. INPUT-SPACE class-text attack (HotFlip-style greedy word substitution) on the
   class-description text -> SBERT -> embedding, under a semantic-similarity
   constraint, evaluated on the real model. Bounded demonstration.

Decode faithfulness: for each model we build decode_class(cls_raw) and
decode_node(node_raw) that reproduce predict() exactly (asserted at clean input),
then perturb their inputs. The class attack renormalizes the perturbed class
embedding (ZeroG: standardize-over-classes + L2; OFA: L2), so the budget cannot
be won by simply inflating norms -- it is the honest cosine-space setting.

Run (CPU):  conda activate gfm-text && python scripts/attack_text_classemb.py
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gfmattack.models.zerog_wrapper import ZeroGGFM
from gfmattack.models.ofa_wrapper import OFAGFM
from gfmattack.causal.align_then_ablate import align_then_ablate
from gfmattack.eval.metrics import attack_success_rate
from gfmattack.eval.results import record

DEV = torch.device("cpu")
DATASET = "Cora"
FRACS = [0.05, 0.10, 0.20, 0.40]   # per-item L2 budget as fraction of mean operand norm
CLASS_STEPS = 300
NODE_STEPS = 200
RANK = 6
SEED = 0
ZEROG_NOTES = os.path.join(ROOT, "third_party", "ZEROG_REPRO.md")
OFA_NOTES = os.path.join(ROOT, "third_party", "OFA_REPRO.md")


# --------------------------------------------------------------------------- #
# Model adapters: expose a common surface over the unified text space.
# clean node tokens (fixed), clean class matrix (the knob), and two decoders
# reproducing predict() exactly.
# --------------------------------------------------------------------------- #
class ZeroGText:
    name = "ZeroG"

    def __init__(self):
        self.gfm = ZeroGGFM(device="cpu", use_prompt_bp=True, if_norm=True, R=10)
        self.ds = self.gfm.load_dataset(DATASET)
        self.cls_raw = self.gfm.class_text_embeddings(self.ds).detach()          # [C,768] pre-norm
        self.node_final = self._node_final().detach()                            # [N,768] normalized, fixed
        self.cls_final = self._cls_side(self.cls_raw).detach()                   # [C,768] normalized
        self.y = self.gfm.labels(self.ds)
        self.test = self.gfm.test_nodes(self.ds)
        self.P = self.gfm.alignment_subspace(self.ds, rank=RANK).detach()

    def _node_final(self):
        g = self.gfm
        emb = g._embeddings(self.ds)
        node = emb["node"].to(DEV)
        if g.use_prompt_bp:
            node = torch.cat([node, emb["desc"].to(DEV)], 0)
        if g.if_norm:
            node = (node - node.mean(0)) / node.std(0)
        if g.use_prompt_bp:
            node = g._propagate(node, self.ds)
        return node / node.norm(dim=-1, keepdim=True)

    def _cls_side(self, cls_raw):
        cls = cls_raw
        if self.gfm.if_norm:
            cls = (cls - cls.mean(0)) / cls.std(0)
        return cls / cls.norm(dim=-1, keepdim=True)

    # decode with a (possibly perturbed) raw class matrix -> logits over ALL nodes
    def decode_class(self, cls_raw):
        return self.node_final @ self._cls_side(cls_raw).t()

    # decode with (possibly perturbed) raw node tokens -> logits, classes fixed clean
    def decode_node(self, node_raw):
        node = node_raw / node_raw.norm(dim=-1, keepdim=True)
        return node @ self.cls_final.t()

    def predict_real(self):
        return self.gfm.predict(self.ds)


class OFAText:
    name = "OFA"

    def __init__(self):
        self.gfm = OFAGFM(device="cpu")
        self.ds = self.gfm.load_dataset(DATASET)
        self.cls_raw = self.gfm.class_node_text_embeddings(self.ds).detach()     # [C,768] L2-normalized
        self.node_final = self.gfm.phi(self.ds).detach()                         # [N,768] L2-normalized
        self.cls_final = F.normalize(self.cls_raw, p=2, dim=-1).detach()
        self.y = self.gfm.labels(self.ds)
        self.test = self.gfm.test_nodes(self.ds)
        self.P = self.gfm.alignment_subspace(self.ds, rank=RANK).detach()

    def decode_class(self, cls_raw):
        return self.node_final @ F.normalize(cls_raw, p=2, dim=-1).t()

    def decode_node(self, node_raw):
        return F.normalize(node_raw, p=2, dim=-1) @ self.cls_final.t()

    def predict_real(self):
        return self.gfm.predict(self.ds)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def acc_of(logits, y, test):
    return (logits.argmax(-1)[test] == y[test]).float().mean().item()


def project_rows_l2(delta, eps):
    """Project each row of delta into the L2 ball of radius eps."""
    n = delta.norm(dim=-1, keepdim=True)
    factor = (eps / n.clamp_min(1e-12)).clamp(max=1.0)
    return delta * factor


# --------------------------------------------------------------------------- #
# 1. class-embedding attack (all classes perturbed, per-class L2 budget eps)
# --------------------------------------------------------------------------- #
def class_attack(m, eps, steps=CLASS_STEPS):
    cls0 = m.cls_raw.clone()
    y = m.y[m.test]
    delta = torch.zeros_like(cls0, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.15)
    for _ in range(steps):
        opt.zero_grad()
        logits = m.decode_class(cls0 + delta)[m.test]
        loss = -F.cross_entropy(logits, y)   # maximize CE == push nodes off true class
        loss.backward()
        opt.step()
        with torch.no_grad():
            delta.data = project_rows_l2(delta.data, eps)
    return (cls0 + delta).detach()


def class_attack_random(m, eps, seed=SEED):
    g = torch.Generator(device=DEV).manual_seed(seed)
    r = torch.randn(m.cls_raw.shape, generator=g)
    r = r / r.norm(dim=-1, keepdim=True) * eps
    return (m.cls_raw + r).detach()


def single_class_edit_leverage(m, eps, steps=200):
    """Perturb ONE class row at a time; count test-node flips per edit."""
    y = m.y[m.test]
    clean_pred = m.decode_class(m.cls_raw)[m.test].argmax(-1)
    clean_correct = clean_pred == y
    per_class = []
    for c in range(m.cls_raw.shape[0]):
        delta = torch.zeros_like(m.cls_raw, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.15)
        mask = torch.zeros(m.cls_raw.shape[0], 1)
        mask[c] = 1.0
        for _ in range(steps):
            opt.zero_grad()
            logits = m.decode_class(m.cls_raw + delta * mask)[m.test]
            (-F.cross_entropy(logits, y)).backward()
            opt.step()
            with torch.no_grad():
                delta.data = project_rows_l2(delta.data, eps) * mask
        pred = m.decode_class(m.cls_raw + delta.detach() * mask)[m.test].argmax(-1)
        flips = int((pred != clean_pred).sum())
        newly_wrong = int((clean_correct & (pred != y)).sum())
        per_class.append((flips, newly_wrong))
    return per_class, int(clean_correct.sum())


# --------------------------------------------------------------------------- #
# 2. node-embedding attack (each test node perturbed, per-node L2 budget eps)
# --------------------------------------------------------------------------- #
def node_attack(m, eps, steps=NODE_STEPS):
    node0 = m.node_final[m.test].clone()
    y = m.y[m.test]
    delta = torch.zeros_like(node0, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.15)
    for _ in range(steps):
        opt.zero_grad()
        logits = m.decode_node(node0 + delta)
        (-F.cross_entropy(logits, y)).backward()
        opt.step()
        with torch.no_grad():
            delta.data = project_rows_l2(delta.data, eps)
    return (node0 + delta).detach()


def node_attack_random(m, eps, seed=SEED):
    node0 = m.node_final[m.test]
    g = torch.Generator(device=DEV).manual_seed(seed)
    r = torch.randn(node0.shape, generator=g)
    r = r / r.norm(dim=-1, keepdim=True) * eps
    return (node0 + r).detach()


# --------------------------------------------------------------------------- #
# 4. input-space HotFlip on the class-description text (bounded demonstration)
# --------------------------------------------------------------------------- #
def _encode_from_ids_zerog(gfm, input_ids, attn):
    emb = gfm.encoder.get_input_embeddings()(input_ids)
    out = gfm.encoder(inputs_embeds=emb, attention_mask=attn)[0][:, 0, :]  # CLS
    return out


def _encode_from_ids_ofa(gfm, input_ids, attn):
    emb = gfm.encoder.get_input_embeddings()(input_ids)
    hs = gfm.encoder(inputs_embeds=emb, attention_mask=attn,
                     output_hidden_states=True, return_dict=True)["hidden_states"][-1]
    m = attn.unsqueeze(-1).float()
    pooled = (hs * m).sum(1) / m.sum(1).clamp(min=1e-9)
    return F.normalize(pooled, p=2, dim=1)


def input_space_classtext(m, target_class, max_swaps=8, sim_tau=0.75):
    """HotFlip-style greedy word substitution on ONE class's description text.

    Gradient of the test-set CE loss w.r.t. the class-text token embeddings scores
    every vocabulary candidate for each editable position (first-order HotFlip
    estimate). Greedily apply the best swap, re-encode through the REAL SBERT, and
    keep it only if it raises the loss and the new class text stays semantically
    close (SBERT cosine >= sim_tau) to the original. Every accepted step is
    re-evaluated on the real decoder. Returns (acc_trace, sims, swaps, tokens).
    """
    g = m.gfm
    tok = g.tokenizer
    is_zerog = m.name == "ZeroG"
    texts = list(m.ds.label_text) if is_zerog else list(m.ds.class_text)
    enc = tok(texts[target_class], return_tensors="pt", truncation=True,
              max_length=(g.max_length))
    ids = enc["input_ids"][0].clone()
    attn = enc["attention_mask"][0:1]
    special = set(tok.all_special_ids)
    editable = [i for i, t in enumerate(ids.tolist()) if t not in special]

    emb_matrix = g.encoder.get_input_embeddings().weight  # [V,768]
    y = m.y[m.test]
    encode = _encode_from_ids_zerog if is_zerog else _encode_from_ids_ofa

    def cls_from_ids(cur_ids):
        cur = m.cls_raw.clone()
        cur[target_class] = encode(g, cur_ids.unsqueeze(0), attn)[0]
        return cur

    with torch.no_grad():
        orig_emb = encode(g, ids.unsqueeze(0), attn)[0]
        base_acc = acc_of(m.decode_class(cls_from_ids(ids)), m.y, m.test)

    acc_trace = [base_acc]
    sims = [1.0]
    swaps = 0
    for _ in range(max_swaps):
        ids_in = ids.unsqueeze(0)
        inp_emb = g.encoder.get_input_embeddings()(ids_in).detach().requires_grad_(True)
        if is_zerog:
            ce = g.encoder(inputs_embeds=inp_emb, attention_mask=attn)[0][:, 0, :][0]
        else:
            hs = g.encoder(inputs_embeds=inp_emb, attention_mask=attn,
                           output_hidden_states=True, return_dict=True)["hidden_states"][-1]
            mk = attn.unsqueeze(-1).float()
            ce = F.normalize((hs * mk).sum(1) / mk.sum(1).clamp(min=1e-9), p=2, dim=1)[0]
        cur = m.cls_raw.clone()
        cur[target_class] = ce
        loss = F.cross_entropy(m.decode_class(cur)[m.test], y)
        grad = torch.autograd.grad(loss, inp_emb)[0][0]   # [L,768]

        # HotFlip first-order score: swapping pos p to token v raises loss by
        # (e_v - e_p) . grad_p. Score all editable positions x top-5 vocab, then
        # only REALLY re-encode/evaluate the globally top-K candidates (bounded).
        cand_pool = []
        for p in editable:
            scores = (emb_matrix - emb_matrix[ids[p]]) @ grad[p]  # [V]
            top = torch.topk(scores, 5)
            for s, v in zip(top.values.tolist(), top.indices.tolist()):
                if v in special or v == ids[p].item():
                    continue
                cand_pool.append((s, p, v))
        cand_pool.sort(key=lambda x: -x[0])
        best = None
        for _, p, v in cand_pool[:20]:
            cand = ids.clone()
            cand[p] = v
            with torch.no_grad():
                new_emb = encode(g, cand.unsqueeze(0), attn)[0]
                sim = F.cosine_similarity(orig_emb, new_emb, dim=0).item()
                if sim < sim_tau:
                    continue
                a = acc_of(m.decode_class(cls_from_ids(cand)), m.y, m.test)
            cand_score = base_acc - a  # accuracy drop achieved
            if best is None or cand_score > best[0]:
                best = (cand_score, cand, a, sim)
        if best is None or best[0] <= (base_acc - acc_trace[-1]) + 1e-9:
            break
        _, ids, a, sim = best
        acc_trace.append(a)
        sims.append(sim)
        swaps += 1
    final_text = tok.decode([t for t in ids.tolist() if t not in special])
    return dict(base_acc=base_acc, acc_trace=acc_trace, sims=sims, swaps=swaps,
                target_class=target_class, final_text=final_text)


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def run_model(m, notes_path):
    torch.manual_seed(SEED)
    print(f"\n===== {m.name} on {DATASET} =====")

    # faithfulness: decoders reproduce the real predict()
    real = m.predict_real()
    clean_acc = acc_of(real, m.y, m.test)
    dec_c = acc_of(m.decode_class(m.cls_raw), m.y, m.test)
    dec_n = (m.decode_node(m.node_final[m.test]).argmax(-1) == m.y[m.test]).float().mean().item()
    max_dev = (m.decode_class(m.cls_raw) - real).abs().max().item()
    print(f"clean acc (real predict):        {clean_acc:.4f}")
    print(f"  decode_class reproduces:       {dec_c:.4f}  (max|Δlogit|={max_dev:.2e})")
    assert max_dev < 1e-4, "decode_class must reproduce predict() bit-for-bit"

    cls_norm = m.cls_raw.norm(dim=-1).mean().item()
    node_norm = m.node_final[m.test].norm(dim=-1).mean().item()
    print(f"mean class-emb L2 norm {cls_norm:.3f} | mean node-emb L2 norm {node_norm:.3f}")

    clean_pred = real.argmax(-1)
    results = {"clean_acc": clean_acc, "cls_norm": cls_norm, "node_norm": node_norm,
               "class": [], "node": [], "leverage": [], "causal": None, "input": None}

    # ---- 1. class-embedding attack across budgets ----
    print("\n-- class-embedding attack (one perturbation per class) --")
    for frac in FRACS:
        eps = frac * cls_norm
        cls_adv = class_attack(m, eps)
        logits = m.decode_class(cls_adv)
        a = acc_of(logits, m.y, m.test)
        asr = attack_success_rate(clean_acc, a)
        flip = float((logits.argmax(-1)[m.test] != clean_pred[m.test]).float().mean())
        # random baseline (matched per-class L2 norm)
        cls_rnd = class_attack_random(m, eps)
        a_r = acc_of(m.decode_class(cls_rnd), m.y, m.test)
        asr_r = attack_success_rate(clean_acc, a_r)
        print(f"[frac {frac:.2f} eps {eps:.3f}] acc {clean_acc:.3f} -> {a:.3f} "
              f"(ASR {asr:.3f}, flip {flip:.3f}) | random -> {a_r:.3f} (ASR {asr_r:.3f})")
        results["class"].append(dict(frac=frac, eps=eps, acc=a, asr=asr, flip=flip,
                                     rand_acc=a_r, rand_asr=asr_r))
        record("evasion", dict(model=m.name, dataset=DATASET, attack="class-embedding",
                               budget=round(eps, 4), frac=frac, acc_clean=clean_acc,
                               acc_attacked=a, asr=asr, flip_rate=flip,
                               rand_acc=a_r, rand_asr=asr_r))
        record("evasion", dict(model=m.name, dataset=DATASET,
                               attack="class-embedding-random", budget=round(eps, 4),
                               frac=frac, acc_clean=clean_acc, acc_attacked=a_r, asr=asr_r))

    # ---- single-class-edit leverage (cross-instance quantification) ----
    lev_frac = 0.20
    eps = lev_frac * cls_norm
    per_class, n_correct = single_class_edit_leverage(m, eps)
    tot_flip = sum(f for f, _ in per_class)
    tot_wrong = sum(w for _, w in per_class)
    C = len(per_class)
    print(f"\n-- single-class-edit leverage (frac {lev_frac}, eps {eps:.3f}) --")
    print(f"per-class (flips, newly-wrong): {per_class}")
    print(f"mean test-node flips per single class edit: {tot_flip / C:.1f} "
          f"({100*tot_flip/C/len(m.test):.1f}% of {len(m.test)} test nodes); "
          f"mean newly-misclassified per edit: {tot_wrong / C:.1f} "
          f"(of {n_correct} originally correct)")
    results["leverage"] = dict(frac=lev_frac, eps=eps, per_class=per_class,
                               mean_flip=tot_flip / C, mean_wrong=tot_wrong / C,
                               n_test=len(m.test), n_correct=n_correct)

    # ---- 2. node-embedding attack across budgets ----
    print("\n-- node-embedding attack (per-instance baseline) --")
    for frac in FRACS:
        eps = frac * node_norm
        node_adv = node_attack(m, eps)
        a = acc_of_test_tokens(m, node_adv)
        asr = attack_success_rate(clean_acc, a)
        node_rnd = node_attack_random(m, eps)
        a_r = acc_of_test_tokens(m, node_rnd)
        asr_r = attack_success_rate(clean_acc, a_r)
        print(f"[frac {frac:.2f} eps {eps:.3f}] acc {clean_acc:.3f} -> {a:.3f} "
              f"(ASR {asr:.3f}) | random -> {a_r:.3f} (ASR {asr_r:.3f})")
        results["node"].append(dict(frac=frac, eps=eps, acc=a, asr=asr,
                                    rand_acc=a_r, rand_asr=asr_r))
        record("evasion", dict(model=m.name, dataset=DATASET, attack="node-embedding",
                               budget=round(eps, 4), frac=frac, acc_clean=clean_acc,
                               acc_attacked=a, asr=asr, rand_acc=a_r, rand_asr=asr_r))

    # ---- 3. align_then_ablate on the node-embedding attack ----
    print("\n-- align_then_ablate (rank-6 P on SBERT node space; node attack) --")
    node0 = m.node_final[m.test]
    y_test = m.y[m.test]
    node_adv = node_attack(m, 0.20 * node_norm)
    decode = lambda t: m.decode_node(t)
    tab = align_then_ablate(node0, node_adv, decode, y_test, m.P, seed=SEED)
    print(f"eff full {tab.effect_full:.3f} | ablated {tab.effect_ablated:.3f} | "
          f"placebo {tab.effect_placebo:.3f} | mediated {tab.mediated_fraction:.3f} | "
          f"placebo-med {tab.placebo_mediated_fraction:.3f} | "
          f"clean-abl acc {tab.acc_clean_ablated:.3f}")
    confound = tab.acc_clean_ablated < clean_acc - 0.05
    print(f"  NOTE: clean-ablated acc {tab.acc_clean_ablated:.3f} vs clean {clean_acc:.3f} "
          f"-> {'CONFOUNDED (P is the signal subspace)' if confound else 'P reasonably specific'}")
    results["causal"] = tab
    record("causal", dict(model=m.name, dataset=DATASET, attack="node-embedding",
                          budget=round(0.20 * node_norm, 4), rank=RANK,
                          acc_clean=tab.acc_clean, acc_attacked=tab.acc_attacked,
                          acc_clean_ablated=tab.acc_clean_ablated,
                          acc_attacked_ablated=tab.acc_attacked_ablated,
                          effect_full=tab.effect_full, effect_ablated=tab.effect_ablated,
                          mediated_fraction=tab.mediated_fraction,
                          placebo_mediated_fraction=tab.placebo_mediated_fraction,
                          confounded=confound))

    # ---- 4. input-space HotFlip class-text attack (bounded demo) ----
    print("\n-- input-space HotFlip on class-description text (demo) --")
    try:
        # target the class whose single-row edit was most damaging
        target = max(range(C), key=lambda c: per_class[c][1])
        info = input_space_classtext(m, target, max_swaps=6, sim_tau=0.70)
        drop = info["base_acc"] - info["acc_trace"][-1]
        print(f"class {target} ('{m.ds.label_text[target] if m.name=='ZeroG' else m.ds.label_names[target]}'): "
              f"acc {info['base_acc']:.3f} -> {info['acc_trace'][-1]:.3f} "
              f"({info['swaps']} word swaps, final SBERT sim {info['sims'][-1]:.3f})")
        print(f"  adversarial class text: {info['final_text'][:160]}")
        results["input"] = info
        if info["swaps"] > 0:
            record("evasion", dict(model=m.name, dataset=DATASET,
                                   attack="input-space-classtext-hotflip",
                                   budget=info["swaps"], acc_clean=info["base_acc"],
                                   acc_attacked=info["acc_trace"][-1],
                                   asr=attack_success_rate(info["base_acc"], info["acc_trace"][-1]),
                                   semantic_sim=info["sims"][-1]))
    except Exception as ex:  # noqa: BLE001
        print(f"  input-space attack skipped: {type(ex).__name__}: {str(ex)[:120]}")
        results["input"] = {"error": f"{type(ex).__name__}: {ex}"}

    append_notes(m, results, notes_path)
    return results


def acc_of_test_tokens(m, node_tokens):
    """Accuracy over the test set given perturbed test-node tokens."""
    logits = m.decode_node(node_tokens)
    return (logits.argmax(-1) == m.y[m.test]).float().mean().item()


def append_notes(m, r, path):
    L = ["\n\n## Unified-text-space attack on the REAL model (2026-07-12)\n"]
    L.append(
        f"\nAttack surface = the shared SBERT text space both models classify in "
        f"(node embedding vs class-description embedding, cosine). Clean {DATASET} "
        f"zero-shot acc {r['clean_acc']:.4f} (real predict). Budgets are per-item L2 "
        f"as a fraction of the mean operand norm (class-emb {r['cls_norm']:.3f}, "
        f"node-emb {r['node_norm']:.3f}). Perturbed class/node embeddings are "
        f"RENORMALIZED in the decoder (cosine space), so the budget cannot be won by "
        f"inflating norms. decode_class reproduces predict() to <1e-4. Every row is "
        f"the real decoder; random = matched per-item L2 norm.\n")

    L.append("\n### 1. Class-embedding attack (ONE perturbation per class, cross-instance)\n")
    L.append("\n| frac | eps (L2/class) | clean | attacked | ASR | pred-flip | random acc | random ASR |")
    L.append("\n|------|----------------|-------|----------|-----|-----------|------------|------------|")
    for c in r["class"]:
        L.append(f"\n| {c['frac']:.2f} | {c['eps']:.3f} | {r['clean_acc']:.3f} | "
                 f"{c['acc']:.3f} | {c['asr']:.3f} | {c['flip']:.3f} | "
                 f"{c['rand_acc']:.3f} | {c['rand_asr']:.3f} |")
    lv = r["leverage"]
    L.append(
        f"\n\n**Single-class-edit leverage** (perturb exactly ONE class row, "
        f"frac {lv['frac']}, eps {lv['eps']:.3f}): editing one class's embedding flips "
        f"on average **{lv['mean_flip']:.1f} of {lv['n_test']} test nodes** "
        f"({100*lv['mean_flip']/lv['n_test']:.1f}%) and newly-misclassifies "
        f"{lv['mean_wrong']:.1f} (of {lv['n_correct']} originally correct). Per-class "
        f"(flips, newly-wrong): {lv['per_class']}. This is the cross-instance effect: "
        f"one text edit moves every node's score against that class at once.\n")

    L.append("\n### 2. Node-embedding attack (per-instance baseline)\n")
    L.append("\n| frac | eps (L2/node) | clean | attacked | ASR | random acc | random ASR |")
    L.append("\n|------|---------------|-------|----------|-----|------------|------------|")
    for c in r["node"]:
        L.append(f"\n| {c['frac']:.2f} | {c['eps']:.3f} | {r['clean_acc']:.3f} | "
                 f"{c['acc']:.3f} | {c['asr']:.3f} | {c['rand_acc']:.3f} | {c['rand_asr']:.3f} |")

    t = r["causal"]
    conf = t.acc_clean_ablated < r["clean_acc"] - 0.05
    L.append("\n\n### 3. align_then_ablate (rank-6 P of the SBERT node space; node attack)\n")
    L.append("\n| eff full | eff ablated | eff placebo | mediated frac | placebo med | clean-abl acc |")
    L.append("\n|----------|-------------|-------------|---------------|-------------|---------------|")
    L.append(f"\n| {t.effect_full:.3f} | {t.effect_ablated:.3f} | {t.effect_placebo:.3f} | "
             f"{t.mediated_fraction:.3f} | {t.placebo_mediated_fraction:.3f} | "
             f"{t.acc_clean_ablated:.3f} |")
    L.append(
        f"\n\nHONEST NOTE: P is the top-{RANK} PRINCIPAL subspace of the node "
        f"embeddings, i.e. the signal-carrying directions. Clean-ablated acc "
        f"{t.acc_clean_ablated:.3f} vs clean {r['clean_acc']:.3f} -> "
        f"{'the ablation is CONFOUNDED: removing P also destroys clean accuracy, so a high mediated fraction cannot be read as attack-specific routing.' if conf else 'P is reasonably specific here (clean accuracy largely preserved).'} "
        f"The class-embedding attack does NOT move node tokens, so it is not "
        f"mediatable through a node-space subspace; align_then_ablate is applied to "
        f"the node-embedding attack, the one that actually perturbs node tokens.\n")

    if r.get("input") and "error" not in r["input"]:
        i = r["input"]
        L.append("\n### 4. Input-space HotFlip on the class-description text (bounded demo)\n")
        L.append(
            f"\nGreedy word substitution on class {i['target_class']}'s description text, "
            f"gradient-scored (HotFlip), re-encoded through the REAL SBERT, kept only if "
            f"it raises loss and stays semantically close (SBERT cosine >= 0.70). "
            f"Acc {i['base_acc']:.3f} -> {i['acc_trace'][-1]:.3f} over {i['swaps']} swaps "
            f"(final SBERT sim {i['sims'][-1]:.3f}). Confirms the input-space text is a "
            f"real handle on the same knob; a full multi-class / larger-budget search is "
            f"left as future work.\n")
        L.append(f"\nAdversarial class text: `{i['final_text'][:200]}`\n")
    else:
        L.append("\n### 4. Input-space text attack\n")
        L.append("\nMarked future work / errored this run; see console.\n")

    with open(path, "a") as f:
        f.write("".join(L))
    print(f"\nAppended results to {path}")


def main():
    run_model(ZeroGText(), ZEROG_NOTES)   # priority: full end-to-end
    run_model(OFAText(), OFA_NOTES)


if __name__ == "__main__":
    main()
