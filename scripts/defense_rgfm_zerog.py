"""R-GFM defenses (E10) on the REAL ZeroG model, Cora.

Representation = ZeroG's SBERT node-text embeddings `phi` [n_test, 768] (the shared,
content-invariant text space it classifies in). Readout = cosine similarity to the SBERT
class-description embeddings (ZeroG's zero-shot decoder). We use the pure Sent-BERT
similarity path (no prompt/BP), so the readout is a clean function repr -> logits.

ZeroG standardizes node/class embeddings before the cosine (its native C3, the E2 finding).
We expose that toggle: readout_vanilla = cosine WITHOUT standardization (the OFA-like,
cause-3-exposed version); readout_std = standardize then cosine (ZeroG's default, == predict).

Defenses (training-free, on the representation before the readout):
  C2 randomized smoothing (gfmattack.defenses.smoothing): Gaussian noise on the node
     embeddings, majority vote + Cohen et al. certified L2 radius (representation space).
  C3 standardization (gfmattack.defenses.normalize.standardize): ZeroG's native normalization;
     we measure the ASR it removes by ablating it.

Attack = our node-embedding PGD (per-node L2 ball) on the SBERT node embeddings.

Run:  conda activate gfm-text && python scripts/defense_rgfm_zerog.py
"""
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gfmattack.models.zerog_wrapper import ZeroGGFM
from gfmattack.defenses import smoothing as sm
from gfmattack.defenses.normalize import standardize
from gfmattack.eval.results import record

NOTES = os.path.join(ROOT, "third_party", "RGFM_NOTES.md")
DATASET = "Cora"
SIGMAS = [0.1, 0.25, 0.5]
N0, N = 100, 1000         # cosine readout is a cheap matmul; keep full n on CPU
SEED = 0
ATTACK_FRAC = 0.20        # per-node L2 budget as fraction of mean node-emb norm


def main():
    torch.manual_seed(SEED)
    t0 = time.time()
    gfm = ZeroGGFM(device="cpu", use_prompt_bp=False, if_norm=True)
    ds = gfm.load_dataset(DATASET)
    node = gfm.phi(ds).detach()                    # [N, 768] raw SBERT node embeddings
    cls = gfm.class_text_embeddings(ds).detach()   # [C, 768] raw SBERT class embeddings
    y = gfm.labels(ds)
    test = gfm.test_nodes(ds).long()
    C = cls.shape[0]

    R = node[test].clone()                         # representation the attack moves
    yt = y[test]

    # class side used by both readouts (standardized-then-L2 for std, plain L2 for vanilla)
    cls_std = (cls - cls.mean(0)) / cls.std(0)
    cls_std = F.normalize(cls_std, dim=-1)
    cls_van = F.normalize(cls, dim=-1)

    def readout_std(r):                            # ZeroG default (== predict), C3 ON
        rn = (r - r.mean(0)) / r.std(0)
        return F.normalize(rn, dim=-1) @ cls_std.t()

    def readout_vanilla(r):                        # cause-3 exposed: cosine WITHOUT standardize
        return F.normalize(r, dim=-1) @ cls_van.t()

    def acc(logits):
        return (logits.argmax(-1) == yt).float().mean().item()

    # ---- clean acc: readout_std must match wrapper.predict (Sent-BERT baseline) ----
    clean_std = acc(readout_std(R))
    pred = gfm.predict(ds)
    clean_predict = (pred.argmax(-1)[test] == yt).float().mean().item()
    max_dev = (readout_std(R) - pred[test]).abs().max().item()
    clean_van = acc(readout_vanilla(R))
    print(f"[clean] readout_std={clean_std:.4f} predict={clean_predict:.4f} "
          f"(max|dlogit|={max_dev:.2e}) | vanilla(no-std)={clean_van:.4f}  n_test={len(test)} C={C}")
    assert max_dev < 1e-4, "readout_std must reproduce predict()"

    node_norm = R.norm(dim=-1).mean().item()
    eps = ATTACK_FRAC * node_norm

    def node_attack(base_readout):
        delta = torch.zeros_like(R, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=max(eps, 1e-3) * 0.15)
        for _ in range(200):
            opt.zero_grad()
            (-F.cross_entropy(base_readout(R + delta), yt)).backward()
            opt.step()
            with torch.no_grad():
                n = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                delta.mul_((eps / n).clamp(max=1.0))
        return (R + delta).detach()

    # ---- attack against the DEFAULT (standardized) readout -> the base predictor ----
    R_adv = node_attack(readout_std)
    atk_l2 = (R_adv - R).norm(dim=-1).mean().item()
    atk_std = acc(readout_std(R_adv))
    asr_vanilla = 1 - atk_std / clean_std if clean_std > 0 else 0.0
    print(f"[attack] per-node L2 eps={eps:.3f} (frac {ATTACK_FRAC} of node norm {node_norm:.3f}): "
          f"clean {clean_std:.4f} -> attacked {atk_std:.4f} (ASR {asr_vanilla:.3f})\n")

    rows = []
    # ---- C2 randomized smoothing on the node embeddings (base = standardized readout) ----
    for sigma in SIGMAS:
        ts = time.time()
        cs = (sm.smoothed_predict(readout_std, R, sigma, C, n=N) == yt).float().mean().item()
        as_ = (sm.smoothed_predict(readout_std, R_adv, sigma, C, n=N) == yt).float().mean().item()
        cert = sm.certify(readout_std, R, sigma, C, n0=N0, n=N, alpha=0.001)
        certified = cert.prediction != sm.ABSTAIN
        pct_cert = certified.float().mean().item()
        rad_mean = cert.radius[certified].mean().item() if certified.any() else 0.0
        asr_s = 1 - as_ / cs if cs > 0 else 0.0
        cost = clean_std - cs
        name = f"smoothing(sigma={sigma})"
        rows.append((name, cs, as_, asr_s, cost, rad_mean, pct_cert))
        print(f"[C2 {name}] clean {cs:.4f} atk {as_:.4f} ASR {asr_s:.3f} cost {cost:+.4f} | "
              f"cert-rad {rad_mean:.3f} pct-cert {pct_cert:.3f} ({time.time()-ts:.0f}s)")
        record("defense", dict(
            model="ZeroG", dataset=DATASET, defense=name, attack=name,
            clean_acc=round(cs, 4), asr_defended=round(asr_s, 4),
            asr_undefended=round(asr_vanilla, 4), clean_cost=round(cost, 4),
            certified_radius_mean=round(rad_mean, 4), pct_certified=round(pct_cert, 4),
            attack_l2=round(atk_l2, 4), n0=N0, n=N))

    # ---- C3 standardization: ablate ZeroG's native normalization ----
    # undefended-here = attack crafted vs the un-standardized (exposed) readout.
    R_adv_van = node_attack(readout_vanilla)
    atk_van_novn = acc(readout_vanilla(R_adv_van))
    asr_novn = 1 - atk_van_novn / clean_van if clean_van > 0 else 0.0  # no-standardize ASR
    # defended = same attack budget, standardized readout re-measured on its own attack
    atk_std_def = acc(readout_std(R_adv))
    asr_std_def = 1 - atk_std_def / clean_std if clean_std > 0 else 0.0
    cost_std = clean_van - clean_std  # standardize vs no-standardize clean cost (may be negative = gain)
    rows.append(("standardize", clean_std, atk_std_def, asr_std_def, cost_std, None, None))
    print(f"\n[C3 standardize] with-std clean {clean_std:.4f} atk {atk_std_def:.4f} ASR {asr_std_def:.3f}"
          f" | no-std (exposed) clean {clean_van:.4f} atk {atk_van_novn:.4f} ASR {asr_novn:.3f}"
          f" | clean gain from std {(-cost_std):+.4f}")
    record("defense", dict(
        model="ZeroG", dataset=DATASET, defense="standardize", attack="standardize",
        clean_acc=round(clean_std, 4), asr_defended=round(asr_std_def, 4),
        asr_undefended=round(asr_novn, 4), clean_cost=round(cost_std, 4),
        clean_acc_no_std=round(clean_van, 4)))

    append_notes(clean_std, clean_van, atk_std, asr_vanilla, eps, atk_l2,
                 asr_novn, atk_van_novn, rows)
    print(f"\nTotal {time.time()-t0:.0f}s")


def append_notes(clean_std, clean_van, atk_std, asr_v, eps, atk_l2,
                 asr_novn, atk_novn, rows):
    L = []
    L.append(f"\n## ZeroG -- node-embedding PGD on SBERT space (per-node L2 eps={eps:.3f}, "
             f"mean L2 {atk_l2:.3f})\n")
    L.append(f"\nRepresentation phi = SBERT node-text embeddings [n_test, 768]. Readout = cosine "
             f"to SBERT class embeddings. ZeroG standardizes before the cosine (its native C3, the "
             f"E2 finding); readout_std reproduces predict() (Sent-BERT baseline, clean "
             f"{clean_std:.3f}). Undefended (standardized): clean {clean_std:.3f} -> attacked "
             f"{atk_std:.3f} (ASR {asr_v:.3f}).\n")
    L.append(f"\nC3 ablation: with ZeroG's standardization REMOVED (cause-3 exposed, cosine only), "
             f"clean {clean_van:.3f}, attacked {atk_novn:.3f}, ASR {asr_novn:.3f}. Standardization "
             f"is a real robustness knob here.\n")
    L.append("\n| defense | clean acc | attacked acc | ASR (defended) | ASR (undefended) | "
             "clean-acc cost | cert radius (mean) | % certified |")
    L.append("\n|---------|-----------|--------------|----------------|------------------|"
             "----------------|--------------------|-------------|")
    for name, ca, aa, asr, cost, rad, pct in rows:
        rads = f"{rad:.3f}" if rad is not None else "--"
        pcts = f"{pct:.3f}" if pct is not None else "--"
        # undefended column: for standardize row show the no-standardize ASR
        und = asr_novn if name == "standardize" else asr_v
        L.append(f"\n| {name} | {ca:.3f} | {aa:.3f} | {asr:.3f} | {und:.3f} | {cost:+.3f} | "
                 f"{rads} | {pcts} |")
    L.append("\n")
    with open(NOTES, "a") as f:
        f.write("".join(L))
    print(f"Appended results to {NOTES}")


if __name__ == "__main__":
    main()
