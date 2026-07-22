"""ADAPTIVE-attack stress test of the GFT codebook defenses.

Counterpart to scripts/adaptive_defense_graphany.py, but for GFT's DISCRETE codebook carrier.
Reviewer: "adaptive numbers for GFT defenses are absent (Table 7 is GraphAny only)." Here we
take the GFT inference-time defenses (C2 randomized smoothing on z, C3 standardization) and
build an attacker that KNOWS the defense and differentiates / averages through it, holding the
SAME attack surface and budget so undefended | static | adaptive are directly comparable.

  representation z  = GFT's continuous carrier [n_test, 768] (pre-quantization SAGE embedding)
  readout           = fused decode(z) = (1-t) proto(z) + t decoder(codes(z))  (== wrapper.predict)
  attack            = codebook-flip PGD (margin hinge on cosine sims, push z past the Voronoi
                      boundary toward the 2nd-nearest code), L2 budget B on z. This is the
                      paper's GFT attack (ASR ~0.50 at B=4).

C3 standardize: ADAPTIVE attack runs the flip on standardize(z+delta) -- the sims the argmax
  reads are computed AFTER standardization, so the attacker accounts for the mean/std map the
  non-adaptive attack ignored. Differentiable (pure torch), no straight-through needed because
  the loss is on the CONTINUOUS sims, not the argmax.

C2 smoothing: ADAPTIVE attack is EOT (expectation over transformations): each step averages the
  flip-margin gradient over K Gaussian noise draws on z at the defense sigma, so the perturbation
  is optimized against the smoothed (majority-vote-over-noise) decision, not one clean pass.
  The smoothed readout's argmax is non-differentiable, so EOT on the underlying cosine-sim margin
  is the straight-through surrogate for the codebook argmax.

Margin hardening (C1): NOT re-run here. It is a joint encoder+codebook retrain that already
  BACKFIRES under the STATIC attacker (RGFM_NOTES E7: ASR@B=4 0.461 -> 0.589). An adaptive
  attacker can only do >= the static attack, so the adaptive number is >= the static number,
  which is already worse than undefended. The adaptive question is moot; we report the static
  backfire and say so.

Self-contained: loads scratch/scratch_gft_cora.pt (no GFT repo / no torch_geometric). Runs in
base env (torch 2.11) on GPU. Writes to results/defense_extra.json (NEVER results/results.json).

Run:  python scripts/adaptive_defense_gft.py
"""
import json
import os
import sys
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from rgfm_remote_runner import GFTReadout
from gfmattack.defenses import smoothing as sm
from gfmattack.defenses.normalize import standardize

BUNDLE = os.path.join(ROOT, "scratch", "scratch_gft_cora.pt")
OUT = os.path.join(ROOT, "results", "defense_extra.json")

ATTACK_B = 4.0            # headline codebook-flip L2 budget on z (undefended ASR ~0.50)
STEPS = 200
LR = 0.05
MARGIN = 0.05
SIGMAS = [0.25, 0.5]
EOT_K = 16               # noise draws averaged per gradient step (EOT)
N_VOTE = 500            # smoothing MC votes for eval
SEEDS = [0, 1, 2]
# C1 margin-hardening static reference (RGFM_NOTES E7, real GFT joint retrain, Cora, B=4):
C1_STATIC = dict(undefended=0.4611, static_defended=0.5886)


def flip_attack(ro, z, budget, steps, lr, margin, transform=None, eot_sigma=None, eot_k=1,
                gen=None):
    """Codebook-flip PGD on z, L2 ball. transform() applied before sims for a defense-aware
    attack; eot_sigma adds K Gaussian draws per step (EOT through the smoothing)."""
    z = z.detach()
    with torch.no_grad():
        base = transform(z) if transform is not None else z
        s0 = ro.sims(base)                                    # [H,N,K]
        j_clean = s0.argmax(-1).transpose(0, 1)               # [N,H]
        tgt = s0.topk(2, dim=-1).indices[..., 1].transpose(0, 1)
    delta = 1e-3 * torch.randn(z.shape, generator=gen, device=z.device)
    delta.requires_grad_(True)
    opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = 0.0
        for _k in range(eot_k):
            inp = z + delta
            if eot_sigma is not None:
                inp = inp + eot_sigma * torch.randn(z.shape, generator=gen, device=z.device)
            if transform is not None:
                inp = transform(inp)
            s = ro.sims(inp).permute(1, 0, 2)                 # [N,H,K]
            cur = s.gather(2, j_clean.unsqueeze(-1)).squeeze(-1)
            tg = s.gather(2, tgt.unsqueeze(-1)).squeeze(-1)
            loss = loss + (cur - tg + margin).clamp(min=0).mean()
        (loss / eot_k).backward()
        opt.step()
        with torch.no_grad():
            n = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            over = (n > budget).float()
            delta.mul_(1 - over + over * budget / n)
    return (z + delta).detach()


def acc(pred, y):
    return (pred == y).float().mean().item()


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    print(f"[env] device={dev} torch={torch.__version__} gpu={gpu}")
    b = torch.load(BUNDLE, map_location="cpu")
    ro = GFTReadout(b, dev)
    z = b["z"].to(dev)
    y = b["y"].to(dev)
    test = b["test_mask"].to(dev)
    z_test, y_test = z[test], y[test]
    C = ro.C
    clean = acc(ro.predict(z_test).argmax(-1), y_test)
    print(f"[data] gft/cora N_test={z_test.shape[0]} d={z_test.shape[1]} C={C} heads={ro.H} "
          f"clean={clean:.4f} B={ATTACK_B}")

    # accumulate per-defense lists across seeds
    acc_und, acc_std_static, acc_std_adp = [], [], []
    clean_std_l = []
    sm_static = {s: [] for s in SIGMAS}
    sm_adp = {s: [] for s in SIGMAS}
    sm_clean = {s: [] for s in SIGMAS}

    for seed in SEEDS:
        t0 = time.time()
        gen = torch.Generator(device=dev).manual_seed(seed)
        torch.manual_seed(seed)

        # ---- undefended attack ----
        z_und = flip_attack(ro, z_test, ATTACK_B, STEPS, LR, MARGIN, gen=gen)
        a_und = acc(ro.predict(z_und).argmax(-1), y_test)
        acc_und.append(a_und)

        # ---- C3 standardize ----
        clean_std = acc(ro.predict(standardize(z_test)).argmax(-1), y_test)
        clean_std_l.append(clean_std)
        a_static = acc(ro.predict(standardize(z_und)).argmax(-1), y_test)   # non-adaptive pert
        acc_std_static.append(a_static)
        z_adp = flip_attack(ro, z_test, ATTACK_B, STEPS, LR, MARGIN, transform=standardize, gen=gen)
        a_adp = acc(ro.predict(standardize(z_adp)).argmax(-1), y_test)
        acc_std_adp.append(a_adp)

        # ---- C2 smoothing (EOT) ----
        for sigma in SIGMAS:
            cs = acc(sm.smoothed_predict(ro.predict, z_test, sigma, C, n=N_VOTE), y_test)
            sm_clean[sigma].append(cs)
            ss = acc(sm.smoothed_predict(ro.predict, z_und, sigma, C, n=N_VOTE), y_test)  # static
            sm_static[sigma].append(ss)
            z_eot = flip_attack(ro, z_test, ATTACK_B, STEPS, LR, MARGIN,
                                eot_sigma=sigma, eot_k=EOT_K, gen=gen)
            sa = acc(sm.smoothed_predict(ro.predict, z_eot, sigma, C, n=N_VOTE), y_test)
            sm_adp[sigma].append(sa)
        print(f"[seed {seed}] und_acc {a_und:.4f} | std static {a_static:.4f} adp {a_adp:.4f} "
              f"| sm0.5 static {sm_static[0.5][-1]:.4f} adp {sm_adp[0.5][-1]:.4f} "
              f"({time.time()-t0:.0f}s)")

    # ---- ASR = 1 - attacked_acc / clean_acc_with_that_defense (mean +/- std over seeds) ----
    def ms(a):
        t = torch.tensor(a)
        return t.mean().item(), t.std(unbiased=False).item()

    def asr_ms(atk_list, clean_val):
        r = [1 - a / clean_val for a in atk_list]
        return ms(r)

    und_m, und_s = ms(acc_und)
    asr_und_m, asr_und_s = asr_ms(acc_und, clean)

    cstd_m, _ = ms(clean_std_l)
    asr_std_stat = asr_ms(acc_std_static, cstd_m)
    asr_std_adp = asr_ms(acc_std_adp, cstd_m)

    rows = []
    rows.append(dict(defense="standardize", clean_def=round(cstd_m, 4),
                     asr_undefended=[round(asr_und_m, 4), round(asr_und_s, 4)],
                     asr_static=[round(asr_std_stat[0], 4), round(asr_std_stat[1], 4)],
                     asr_adaptive=[round(asr_std_adp[0], 4), round(asr_std_adp[1], 4)]))
    for sigma in SIGMAS:
        cs_m, _ = ms(sm_clean[sigma])
        a_stat = asr_ms(sm_static[sigma], cs_m)
        a_adp = asr_ms(sm_adp[sigma], cs_m)
        rows.append(dict(defense=f"smoothing(sigma={sigma})", clean_def=round(cs_m, 4),
                         asr_undefended=[round(asr_und_m, 4), round(asr_und_s, 4)],
                         asr_static=[round(a_stat[0], 4), round(a_stat[1], 4)],
                         asr_adaptive=[round(a_adp[0], 4), round(a_adp[1], 4)], eot_k=EOT_K))
    # C1 margin (static reference, adaptive moot)
    c1_asr_static = 1 - C1_STATIC["static_defended"] / 1.0  # placeholder; store raw ASR values
    rows.append(dict(defense="margin-hardening(C1)", clean_def=None,
                     asr_undefended=[C1_STATIC["undefended"], 0.0],
                     asr_static=[C1_STATIC["static_defended"], 0.0],
                     asr_adaptive="moot (>= static; C1 already backfires statically)",
                     note="joint retrain, RGFM_NOTES E7, not re-run"))

    result = dict(
        meta=dict(model="GFT", dataset="Cora", carrier="codebook (z 768d)",
                  attack="codebook-flip PGD", budget_L2=ATTACK_B, steps=STEPS, eot_k=EOT_K,
                  n_vote=N_VOTE, seeds=SEEDS, device=dev, gpu=gpu,
                  clean_acc=round(clean, 4),
                  undefended_attacked_acc=[round(und_m, 4), round(und_s, 4)]),
        rows=rows)

    write_extra("gft_adaptive_defense", result)
    print("\n=== GFT adaptive-defense table (ASR mean +/- std over 3 seeds) ===")
    print(f"undefended ASR = {asr_und_m:.3f} +/- {asr_und_s:.3f}  (clean {clean:.3f})")
    for r in rows:
        if r["defense"].startswith("margin"):
            print(f"  {r['defense']:<22} static {r['asr_static'][0]:.3f}  adaptive {r['asr_adaptive']}")
            continue
        print(f"  {r['defense']:<22} clean {r['clean_def']:.3f} | static "
              f"{r['asr_static'][0]:.3f}+/-{r['asr_static'][1]:.3f} | adaptive "
              f"{r['asr_adaptive'][0]:.3f}+/-{r['asr_adaptive'][1]:.3f}")
    print(f"\n[done] appended to {OUT}")


def write_extra(key, obj):
    data = {}
    if os.path.exists(OUT):
        try:
            with open(OUT) as f:
                data = json.load(f)
        except Exception:
            data = {}
    data[key] = obj
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(data, f, indent=2)


if __name__ == "__main__":
    main()
