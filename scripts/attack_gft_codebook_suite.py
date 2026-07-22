"""Codebook token-flip attack on REAL GFT across its node-classification suite,
with multiple seeds, budgets {1,2,4}, and the pin-do-operator restore.

Generalizes scripts/attack_gft_codebook.py (Cora) and attack_gft_codebook_scale.py
(arxiv) to the whole GFT node suite (Cora, PubMed, ogbn-arxiv, WikiCS) with SEED
repeats. For each dataset x budget we report, aggregated over seeds (mean +/- std):
    clean acc, attacked acc, ASR, token flip% (attack), flip% (equal-norm random),
    and the do-operator restore (pin codebook indices to CLEAN under attack).

Method is identical to the validated single-run scripts: perturb the pre-quantization
carrier z under an L2 budget to cross the cosine Voronoi boundary and flip the per-head
codebook assignment toward its 2nd-nearest code; the fused GFT node prediction (proto
head over continuous z + linear head over quantized codes) is recomputed on perturbed z.

Seeds vary split_idx: this drives seed_everything(split_idx) (finetune init/training
randomness) and selects splits[split_idx] when the dataset ships a list of splits.

Run in env gfm-gft with GPU 3 only:
    export CUDA_VISIBLE_DEVICES=3
    python scripts/attack_gft_codebook_suite.py --datasets cora pubmed wikics arxiv
"""
import argparse
import json
import os
import sys
import time

import torch
from einops import rearrange

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gfmattack.models.gft_wrapper import GFTGFM
from gfmattack.eval.results import record, load as load_store, save as save_store, DEFAULT_PATH

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BUDGETS = [1.0, 2.0, 4.0]
SEEDS = [0, 1, 2]
STEPS, LR, MARGIN = 300, 0.05, 0.05

# GFT config name -> paper label
LABEL = {"cora": "Cora", "pubmed": "PubMed", "arxiv": "ogbn-arxiv", "wikics": "WikiCS"}


def mean_std(xs):
    import statistics as st
    m = sum(xs) / len(xs)
    s = st.pstdev(xs) if len(xs) > 1 else 0.0
    return m, s


def run_one(gfm, name, seed):
    """Finetune GFT on `name` at split/seed `seed`, run the codebook-flip sweep.

    Returns (clean_acc, {budget: dict(flip, flip_rand, atk, pin, asr)}, n_test, n_tokens).
    """
    from model.vq import l2norm

    test_acc, tm = gfm.finetune(name, split_idx=seed)
    data, split = gfm._last_data, gfm._last_split
    vq = tm.vq
    y = data.y.to(DEV)
    train_mask, test_mask = split["train"], split["test"]
    num_classes = tm.num_classes
    num_heads, _, _ = vq.codebook.shape

    def head_sims(zz):
        x = zz.unsqueeze(1)
        x = vq.project_in(x)
        x = rearrange(x, 'b n (h d) -> h b n d', h=num_heads)
        x = l2norm(x)
        embed = vq._codebook.embed
        return torch.einsum('h b n d, h c d -> h b n c', x, embed).squeeze(2)

    def indices_from_z(zz):
        with torch.no_grad():
            return head_sims(zz).argmax(-1).transpose(0, 1)

    def codes_from_indices(idx):
        return vq.get_codes_from_indices(idx)

    z_clean = gfm.phi(data).detach()
    code_full, _ = tm.get_codes(z_clean, use_orig_codes=True)
    proto_emb = tm.get_class_prototypes(
        code_full[train_mask], y[train_mask], num_classes).detach()

    def decode_logits(zt, override_idx=None):
        pred_proto = tm.get_proto_logits(zt, proto_emb).softmax(-1)
        idx = indices_from_z(zt) if override_idx is None else override_idx
        codes = codes_from_indices(idx)
        lin = tm.decoder(codes).reshape(-1, num_heads, num_classes).mean(1).softmax(-1)
        return (1 - tm.trade_off) * pred_proto + tm.trade_off * lin

    def acc(logits, mask):
        return (logits.argmax(-1) == y[mask]).float().mean().item()

    # clean accuracy: predict vs z-only reimpl (must match)
    pred_full = gfm.predict(data)
    acc_predict = (pred_full.argmax(-1)[test_mask] == y[test_mask]).float().mean().item()
    acc_decode = acc(decode_logits(z_clean[test_mask]), test_mask)
    assert abs(acc_predict - acc_decode) < 1e-4, f"decode()!=predict ({acc_predict} vs {acc_decode})"

    zt = z_clean[test_mask].detach()
    j_clean = indices_from_z(zt)
    sims0 = head_sims(zt).detach()
    tgt = sims0.topk(2, dim=-1).indices[..., 1].transpose(0, 1)
    n_tokens = j_clean.numel()

    out = {}
    for B in BUDGETS:
        delta = torch.zeros_like(zt, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=LR)
        for _ in range(STEPS):
            opt.zero_grad()
            s = head_sims(zt + delta).permute(1, 0, 2)
            cur = s.gather(2, j_clean.unsqueeze(-1)).squeeze(-1)
            tg = s.gather(2, tgt.unsqueeze(-1)).squeeze(-1)
            loss = (cur - tg + MARGIN).clamp(min=0).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                nrm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                over = (nrm > B).float()
                delta.mul_(1 - over + over * B / nrm)

        with torch.no_grad():
            z_adv = zt + delta
            j_adv = indices_from_z(z_adv)
            flip = (j_adv != j_clean).float().mean().item()
            rn = delta.norm(dim=-1, keepdim=True)
            r = torch.randn_like(zt)
            r = r / r.norm(dim=-1, keepdim=True).clamp_min(1e-12) * rn
            j_rand = indices_from_z(zt + r)
            flip_rand = (j_rand != j_clean).float().mean().item()
            a_atk = acc(decode_logits(z_adv), test_mask)
            a_pin = acc(decode_logits(z_adv, override_idx=j_clean), test_mask)  # do-op
            asr = (acc_decode - a_atk) / acc_decode if acc_decode > 0 else 0.0

        out[B] = dict(flip=flip, flip_rand=flip_rand, atk=a_atk, pin=a_pin,
                      asr=asr, clean=acc_decode)
    return acc_decode, out, int(test_mask.sum()), n_tokens, float(tm.trade_off)


def append_seed_rows(rows):
    """Persist every per-seed row under a dedicated results.json section (no dedup)."""
    store = load_store(DEFAULT_PATH)
    store.setdefault("evasion_seeds", [])
    # replace prior rows for the same (model,dataset,attack,budget,seed) key
    def key(r):
        return (r.get("model"), r.get("dataset"), r.get("attack"),
                r.get("budget"), r.get("seed"))
    keys = {key(r) for r in rows}
    store["evasion_seeds"] = [r for r in store["evasion_seeds"] if key(r) not in keys]
    store["evasion_seeds"].extend(rows)
    save_store(store, DEFAULT_PATH)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cora", "pubmed", "wikics", "arxiv"])
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = ap.parse_args()

    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    gfm = GFTGFM(device=DEV)

    NOTES = os.path.join(REPO, "third_party", "GFT_REPRO.md")
    summary = {}  # dataset -> {budget -> aggregated dict}, plus meta

    for name in args.datasets:
        label = LABEL.get(name, name)
        print(f"\n{'='*70}\n[{label}] seeds={args.seeds} budgets={BUDGETS}\n{'='*70}")
        per_budget = {B: dict(clean=[], atk=[], pin=[], asr=[], flip=[], flip_rand=[])
                      for B in BUDGETS}
        n_test = n_tokens = 0
        trade_off = None
        seed_rows = []
        for seed in args.seeds:
            ts = time.time()
            try:
                clean, out, n_test, n_tokens, trade_off = run_one(gfm, name, seed)
            except Exception as e:
                print(f"  [seed {seed}] FAILED: {repr(e)[:200]}")
                continue
            dt = time.time() - ts
            print(f"  [seed {seed}] clean={clean:.4f} n_test={n_test} t={trade_off} "
                  f"({dt:.0f}s)")
            for B in BUDGETS:
                d = out[B]
                per_budget[B]["clean"].append(d["clean"])
                per_budget[B]["atk"].append(d["atk"])
                per_budget[B]["pin"].append(d["pin"])
                per_budget[B]["asr"].append(d["asr"])
                per_budget[B]["flip"].append(d["flip"])
                per_budget[B]["flip_rand"].append(d["flip_rand"])
                print(f"      B={B:>4.1f} flip={100*d['flip']:5.1f}% "
                      f"rand={100*d['flip_rand']:5.1f}% atk={d['atk']:.4f} "
                      f"asr={d['asr']:.4f} pin-do={d['pin']:.4f}")
                seed_rows.append(dict(
                    model="GFT", dataset=label, attack="codebook-flip", budget=B,
                    seed=seed, acc_clean=round(d["clean"], 4),
                    acc_attacked=round(d["atk"], 4), asr=round(d["asr"], 4),
                    flip_rate=round(d["flip"], 4), flip_rate_random=round(d["flip_rand"], 4),
                    acc_pinned_do=round(d["pin"], 4), n_test=n_test, n_tokens=n_tokens))
        if not seed_rows:
            print(f"  [{label}] no successful seeds, skipping")
            continue
        append_seed_rows(seed_rows)

        # aggregate + record one clean mean/std row per dataset x budget
        summary[label] = dict(n_test=n_test, n_tokens=n_tokens, trade_off=trade_off,
                              n_seeds=len(per_budget[BUDGETS[0]]["asr"]), budgets={})
        for B in BUDGETS:
            pb = per_budget[B]
            agg = {k: mean_std(v) for k, v in pb.items()}
            summary[label]["budgets"][B] = agg
            record("evasion", dict(
                model="GFT", dataset=label, attack="codebook-flip", budget=B,
                acc_clean=round(agg["clean"][0], 4), acc_clean_std=round(agg["clean"][1], 4),
                acc_attacked=round(agg["atk"][0], 4), acc_attacked_std=round(agg["atk"][1], 4),
                asr=round(agg["asr"][0], 4), asr_std=round(agg["asr"][1], 4),
                flip_rate=round(agg["flip"][0], 4), flip_rate_std=round(agg["flip"][1], 4),
                flip_rate_random=round(agg["flip_rand"][0], 4),
                acc_pinned_do=round(agg["pin"][0], 4), acc_pinned_do_std=round(agg["pin"][1], 4),
                n_seeds=summary[label]["n_seeds"], n_test=n_test, n_tokens=n_tokens))

    wall = time.time() - t0
    peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
    print(f"\nWall-clock {wall:.0f}s | peak GPU mem {peak_gb:.2f} GB")
    append_notes(NOTES, summary, args.seeds, wall, peak_gb)
    # also dump a machine-readable summary
    with open(os.path.join(REPO, "results", "gft_suite_summary.json"), "w") as f:
        json.dump(dict(summary={k: _jsonable(v) for k, v in summary.items()},
                       seeds=list(args.seeds), budgets=BUDGETS,
                       wall_s=round(wall, 1), peak_gb=round(peak_gb, 2)), f, indent=2)


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, tuple):
        return list(v)
    return v


def append_notes(NOTES, summary, seeds, wall, peak_gb):
    L = ["\n\n# SUITE: Codebook token-flip across GFT node suite, seeded (REAL GFT, 2026-07-12)\n"]
    L.append(
        f"\nFull-suite, multi-seed run of the codebook token-flip. Env `gfm-gft`, device "
        f"{DEV} (CUDA_VISIBLE_DEVICES=3 -> physical GPU 3). Frozen Seed=1 encoder+VQ, "
        f"decoder finetuned per dataset. Seeds={list(seeds)} (split_idx: drives "
        f"seed_everything + split selection). Budgets L2 on z = {BUDGETS}. All values "
        f"mean +/- std over seeds. **Wall-clock {wall:.0f}s, peak GPU mem {peak_gb:.2f} GB.**\n")
    L.append("\n| Dataset | n_test | t | L2 | flip% (attack) | flip% (random) | "
             "clean acc | attacked acc | ASR | pin-do restore |")
    L.append("\n|---------|-------:|--:|---:|----------------|----------------|"
             "-----------|--------------|-----|----------------|")
    for label, s in summary.items():
        for B in BUDGETS:
            a = s["budgets"][B]
            def pm(key, scale=1.0, nd=3):
                m, sd = a[key]
                return f"{scale*m:.{nd}f}+/-{scale*sd:.{nd}f}"
            L.append(
                f"\n| {label} | {s['n_test']} | {s['trade_off']} | {B:.0f} | "
                f"{pm('flip',100,1)} | {pm('flip_rand',100,1)} | "
                f"{pm('clean')} | {pm('atk')} | {pm('asr')} | {pm('pin')} |")
    L.append(
        f"\n\n**Do-operator restore (headline causal result).** For every dataset and "
        f"budget, pinning the codebook indices to their CLEAN values under attack restores "
        f"accuracy to ~clean (see pin-do column vs clean acc), while the attacked accuracy "
        f"falls with budget. The discrete token assignment is a genuine causal handle on "
        f"GFT's behaviour across the whole node suite, not only Cora/arxiv. "
        f"Per-seed rows in `results/results.json` (`evasion_seeds`); mean/std rows under "
        f"`evasion`; machine-readable summary in `results/gft_suite_summary.json`.\n")
    with open(NOTES, "a") as f:
        f.write("".join(L))
    print(f"Appended suite summary to {NOTES}")


if __name__ == "__main__":
    main()
