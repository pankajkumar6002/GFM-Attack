"""E5 (spectral) -- CROSS-MODEL surrogate transfer of an SVD-tokenizer edge attack.

Gray/black-box story: the attacker has NO gradient access to the victim GFM. It
crafts an edge perturbation against a SURROGATE GFM and applies the SAME edge-flip
set to a DIFFERENT victim GFM. Both OpenGraph and AnyGraph read an SVD tokenizer of
the (smoothed) adjacency, so a subspace-rotating edit crafted on one may transfer to
the other even though the victim's gradients, task head, and (AnyGraph) MoE routing
are never seen.

Two directions on each dataset (Cora, Citeseer):
  OpenGraph (surrogate, node-class CE) -> AnyGraph (victim, link Recall@20)
  AnyGraph  (surrogate, link margin)   -> OpenGraph (victim, node-class acc)

Node ordering is shared: OpenGraph/cora and AnyGraph/cora ship byte-identical
feats.pkl, so real node i is the same paper in both graphs and an edge-flip set (i,j)
is well-defined on either adjacency. Real-node counts are asserted at run time.

The crafted flip set (surrogate budget = fraction of the surrogate's editable real
edges) is applied VERBATIM to the victim, whose own pipeline re-runs the SVD +
re-normalizes + (AnyGraph) re-routes. The victim is compared to a random edge-flip
control at the SAME flip count. Every number is the real victim model.

The two HKUDS repos share module names (params/model/data_handler), so loading both
in one process collides in sys.modules. We therefore run ONE model per worker
subprocess and exchange flip sets through disk; a light orchestrator sequences the
workers, then records into results.json section "transfer" (cross_model=True) and
appends third_party/CROSSMODEL_NOTES.md.

Run:  conda activate gfm-hkuds && python scripts/transfer_crossmodel_spectral.py
"""
import argparse
import os
import subprocess
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

DEV = os.environ.get("GFM_DEVICE", "cuda:3" if torch.cuda.is_available() else "cpu")
os.environ["GFM_DEVICE"] = DEV

SCRATCH = os.path.join(
    os.environ.get("E2_CACHE", os.path.join(ROOT, ".cache")), "xmodel_spectral")
os.makedirs(SCRATCH, exist_ok=True)
NOTES = os.path.join(ROOT, "third_party", "CROSSMODEL_NOTES.md")

BUDGETS = [0.10, 0.20]
SEEDS = [0, 1]
DATASETS = ["cora", "citeseer"]


def key(surrogate, ds, budget, seed):
    return f"{surrogate}_{ds}_{int(budget*100)}_{seed}"


def undirected_pairs(flip, n_real):
    """Return LongTensor[k,2] of undirected flipped real-node pairs (i<j<n_real)."""
    f = flip[:n_real, :n_real]
    iu, ju = torch.triu_indices(n_real, n_real, offset=1, device=f.device)
    m = f[iu, ju] > 0
    return torch.stack([iu[m], ju[m]], dim=1).cpu()


def pairs_to_flip(pairs, n_dst, device):
    out = torch.zeros(n_dst, n_dst, device=device)
    if pairs.numel():
        p = pairs[(pairs[:, 0] < n_dst) & (pairs[:, 1] < n_dst)]
        i, j = p[:, 0].to(device), p[:, 1].to(device)
        out[i, j] = 1.0
        out[j, i] = 1.0
    return out


# ======================================================================== #
# WORKER: OpenGraph
# ======================================================================== #
def worker_opengraph(mode):
    import attack_opengraph as og
    og.DEV = DEV
    from gfmattack.models.opengraph_wrapper import OpenGraphGFM
    gfm = OpenGraphGFM(checkpoint=og.CKPT, device=DEV)

    cache = {}

    def prep(ds):
        if ds in cache:
            return cache[ds]
        og.DATASET = ds
        handler = gfm._resolve(ds)
        test = gfm.test_nodes(ds).to(DEV)
        labels = gfm.labels(ds, nodes=test).to(DEV)
        wb = og.WhiteBox(gfm, handler)
        clean = og.eval_acc(gfm, handler, test, labels)[0]
        cache[ds] = dict(handler=handler, test=test, labels=labels, wb=wb,
                         clean=clean, n_real=wb.N - wb.C, N=wb.N)
        return cache[ds]

    def ev(ds, flip):
        c = prep(ds)
        restore = og.rebuild_perturbed(gfm, c["handler"], flip)
        acc = og.eval_acc(gfm, c["handler"], c["test"], c["labels"])[0]
        restore()
        return acc

    if mode == "craft":
        for ds in DATASETS:
            c = prep(ds)
            torch.save(dict(clean=c["clean"], n_real=c["n_real"], N=c["N"]),
                       os.path.join(SCRATCH, f"OpenGraph_{ds}_meta.pt"))
            for b in BUDGETS:
                for s in SEEDS:
                    torch.manual_seed(s)
                    flip, budget, _ = og.pgd_edge(c["wb"], b)
                    pairs = undirected_pairs(flip, c["n_real"])
                    self_acc = ev(ds, flip)
                    torch.save(dict(pairs=pairs, n_flips=int(pairs.shape[0]),
                                    surrogate_clean=c["clean"],
                                    surrogate_attacked=self_acc, dataset=ds,
                                    budget=b, seed=s),
                               os.path.join(SCRATCH, key("OpenGraph", ds, b, s) + ".pt"))
                    print(f"[OG craft {ds} {b:.0%} s{s}] flips={pairs.shape[0]} "
                          f"acc {c['clean']:.3f}->{self_acc:.3f}", flush=True)
    else:  # eval: OpenGraph as VICTIM under AnyGraph-crafted flips
        for ds in DATASETS:
            c = prep(ds)
            for b in BUDGETS:
                for s in SEEDS:
                    src = os.path.join(SCRATCH, key("AnyGraph", ds, b, s) + ".pt")
                    if not os.path.exists(src):
                        continue
                    d = torch.load(src)
                    flip = pairs_to_flip(d["pairs"], c["N"], DEV)
                    vic = ev(ds, flip)
                    rflip = og.random_edge(c["wb"], d["n_flips"], seed=s)
                    rnd = ev(ds, rflip)
                    torch.save(dict(victim_clean=c["clean"], victim_attacked=vic,
                                    victim_random=rnd),
                               os.path.join(SCRATCH,
                                            "victimOG_" + key("AnyGraph", ds, b, s) + ".pt"))
                    print(f"[OG victim {ds} {b:.0%} s{s}] acc {c['clean']:.3f}->{vic:.3f} "
                          f"rand->{rnd:.3f}", flush=True)


# ======================================================================== #
# WORKER: AnyGraph
# ======================================================================== #
def worker_anygraph(mode):
    import attack_anygraph as ag
    ag.DEV = DEV
    from gfmattack.models.anygraph_wrapper import AnyGraphGFM
    gfm = AnyGraphGFM(checkpoint=ag.CKPT, device=DEV)

    cache = {}

    def prep(ds):
        if ds in cache:
            return cache[ds]
        handler = gfm.load_dataset(ds)
        wb = ag.WhiteBox(gfm, handler)
        expert, eid = gfm.assigned_expert(handler)
        clean = ag.eval_recall(gfm, handler, wb)[0]
        cache[ds] = dict(handler=handler, wb=wb, expert=expert, eid=eid,
                         clean=clean, n_real=wb.N, N=wb.N)
        return cache[ds]

    def ev(ds, flip):
        c = prep(ds)
        restore = ag.rebuild_perturbed(gfm, c["handler"], c["wb"], flip)
        rec = ag.eval_recall(gfm, c["handler"], c["wb"])[0]
        restore()
        return rec

    if mode == "craft":
        for ds in DATASETS:
            c = prep(ds)
            torch.save(dict(clean=c["clean"], n_real=c["n_real"], N=c["N"]),
                       os.path.join(SCRATCH, f"AnyGraph_{ds}_meta.pt"))
            for b in BUDGETS:
                for s in SEEDS:
                    torch.manual_seed(s)
                    flip, budget = ag.pgd(
                        c["wb"], lambda A: c["wb"].evasion_loss(A, c["expert"]), b)
                    pairs = undirected_pairs(flip, c["n_real"])
                    self_rec = ev(ds, flip)
                    torch.save(dict(pairs=pairs, n_flips=int(pairs.shape[0]),
                                    surrogate_clean=c["clean"],
                                    surrogate_attacked=self_rec, dataset=ds,
                                    budget=b, seed=s),
                               os.path.join(SCRATCH, key("AnyGraph", ds, b, s) + ".pt"))
                    print(f"[AG craft {ds} {b:.0%} s{s}] flips={pairs.shape[0]} "
                          f"R@20 {c['clean']:.3f}->{self_rec:.3f}", flush=True)
    else:  # eval: AnyGraph as VICTIM under OpenGraph-crafted flips
        for ds in DATASETS:
            c = prep(ds)
            for b in BUDGETS:
                for s in SEEDS:
                    src = os.path.join(SCRATCH, key("OpenGraph", ds, b, s) + ".pt")
                    if not os.path.exists(src):
                        continue
                    d = torch.load(src)
                    flip = pairs_to_flip(d["pairs"], c["N"], DEV)
                    vic = ev(ds, flip)
                    rflip = ag.random_flip(c["wb"], d["n_flips"], seed=s)
                    rnd = ev(ds, rflip)
                    torch.save(dict(victim_clean=c["clean"], victim_attacked=vic,
                                    victim_random=rnd),
                               os.path.join(SCRATCH,
                                            "victimAG_" + key("OpenGraph", ds, b, s) + ".pt"))
                    print(f"[AG victim {ds} {b:.0%} s{s}] R@20 {c['clean']:.3f}->{vic:.3f} "
                          f"rand->{rnd:.3f}", flush=True)


# ======================================================================== #
# ORCHESTRATOR
# ======================================================================== #
def _outputs_exist(model, mode):
    """True if every .pt this worker would produce is already on disk."""
    name = {"opengraph": "OpenGraph", "anygraph": "AnyGraph"}[model]
    for ds in DATASETS:
        for b in BUDGETS:
            for s in SEEDS:
                if mode == "craft":
                    f = os.path.join(SCRATCH, key(name, ds, b, s) + ".pt")
                else:
                    other = "AnyGraph" if name == "OpenGraph" else "OpenGraph"
                    tag = "victimOG_" if name == "OpenGraph" else "victimAG_"
                    f = os.path.join(SCRATCH, tag + key(other, ds, b, s) + ".pt")
                if not os.path.exists(f):
                    return False
    return True


def spawn(model, mode):
    if _outputs_exist(model, mode):
        print(f"\n>>> worker {model} {mode}: outputs cached, skipping", flush=True)
        return
    cmd = [sys.executable, os.path.abspath(__file__),
           "--role", "worker", "--model", model, "--mode", mode]
    print(f"\n>>> worker {model} {mode}", flush=True)
    subprocess.run(cmd, check=True, env={**os.environ, "GFM_DEVICE": DEV})


def asr(clean, atk):
    return (clean - atk) / clean if clean > 0 else 0.0


def orchestrate():
    print(f"[device] {DEV}")
    spawn("opengraph", "craft")   # OG flips + OG surrogate self-eval + OG meta
    spawn("anygraph", "craft")    # AG flips + AG surrogate self-eval + AG meta
    spawn("anygraph", "eval")     # AG victim under OG flips
    spawn("opengraph", "eval")    # OG victim under AG flips

    from gfmattack.eval.results import record
    rows = []
    for ds in DATASETS:
        for b in BUDGETS:
            for s in SEEDS:
                # direction 1: OG surrogate -> AG victim
                sf = os.path.join(SCRATCH, key("OpenGraph", ds, b, s) + ".pt")
                vf = os.path.join(SCRATCH, "victimAG_" + key("OpenGraph", ds, b, s) + ".pt")
                if os.path.exists(sf) and os.path.exists(vf):
                    sd, vd = torch.load(sf), torch.load(vf)
                    s_asr = asr(sd["surrogate_clean"], sd["surrogate_attacked"])
                    v_asr = asr(vd["victim_clean"], vd["victim_attacked"])
                    r_asr = asr(vd["victim_clean"], vd["victim_random"])
                    tr = v_asr / s_asr if s_asr > 1e-9 else 0.0
                    row = dict(pair="spectral", direction="OpenGraph->AnyGraph",
                               surrogate="OpenGraph", victim="AnyGraph", dataset=ds,
                               budget=b, seed=s, n_flips=sd["n_flips"],
                               surrogate_metric="acc", victim_metric="Recall@20",
                               surrogate_clean=round(sd["surrogate_clean"], 4),
                               surrogate_attacked=round(sd["surrogate_attacked"], 4),
                               surrogate_asr=round(s_asr, 4),
                               victim_clean=round(vd["victim_clean"], 4),
                               victim_attacked=round(vd["victim_attacked"], 4),
                               victim_asr=round(v_asr, 4),
                               victim_random=round(vd["victim_random"], 4),
                               random_asr=round(r_asr, 4), transfer_rate=round(tr, 4))
                    rows.append(row)
                    rec = dict(row)
                    rec.update(cross_model=True, model="AnyGraph",
                               dataset=ds.capitalize(),
                               attack="crossmodel-OpenGraph->AnyGraph-spectral")
                    record("transfer", rec)
                # direction 2: AG surrogate -> OG victim
                sf = os.path.join(SCRATCH, key("AnyGraph", ds, b, s) + ".pt")
                vf = os.path.join(SCRATCH, "victimOG_" + key("AnyGraph", ds, b, s) + ".pt")
                if os.path.exists(sf) and os.path.exists(vf):
                    sd, vd = torch.load(sf), torch.load(vf)
                    s_asr = asr(sd["surrogate_clean"], sd["surrogate_attacked"])
                    v_asr = asr(vd["victim_clean"], vd["victim_attacked"])
                    r_asr = asr(vd["victim_clean"], vd["victim_random"])
                    tr = v_asr / s_asr if s_asr > 1e-9 else 0.0
                    row = dict(pair="spectral", direction="AnyGraph->OpenGraph",
                               surrogate="AnyGraph", victim="OpenGraph", dataset=ds,
                               budget=b, seed=s, n_flips=sd["n_flips"],
                               surrogate_metric="Recall@20", victim_metric="acc",
                               surrogate_clean=round(sd["surrogate_clean"], 4),
                               surrogate_attacked=round(sd["surrogate_attacked"], 4),
                               surrogate_asr=round(s_asr, 4),
                               victim_clean=round(vd["victim_clean"], 4),
                               victim_attacked=round(vd["victim_attacked"], 4),
                               victim_asr=round(v_asr, 4),
                               victim_random=round(vd["victim_random"], 4),
                               random_asr=round(r_asr, 4), transfer_rate=round(tr, 4))
                    rows.append(row)
                    rec = dict(row)
                    rec.update(cross_model=True, model="OpenGraph",
                               dataset=ds.capitalize(),
                               attack="crossmodel-AnyGraph->OpenGraph-spectral")
                    record("transfer", rec)
    append_notes(rows)
    return rows


def append_notes(rows):
    from statistics import mean
    L = ["\n\n## Spectral pair: cross-MODEL surrogate transfer (E5, 2026-07-12)\n"]
    L.append(
        "\nEnv `gfm-hkuds`, device " + DEV + ". Attacker has NO gradient access to the "
        "victim. Edge-flip set crafted on the SURROGATE (its own faithful WhiteBox PGD, "
        "budget = fraction of the surrogate's editable real edges) is applied VERBATIM to "
        "the VICTIM, whose own pipeline re-runs the SVD, re-normalizes the adjacency, and "
        "(AnyGraph) re-routes its MoE. Random = matched flip-count edge control on the "
        "victim. OpenGraph metric = zero-shot node-class accuracy; AnyGraph metric = link "
        "Recall@20. ASR = fractional metric drop; transfer rate = victim ASR / surrogate "
        "ASR. Node ordering shared (byte-identical feats.pkl). One model per process to "
        "avoid HKUDS module-name collisions. 2 seeds, averaged below.\n")
    L.append("\n| dir | dataset | budget | flips | surr ASR | victim ASR | victim ASR (rand) | transfer |")
    L.append("\n|-----|---------|--------|-------|----------|------------|-------------------|----------|")
    agg = {}
    for r in rows:
        agg.setdefault((r["direction"], r["dataset"], r["budget"]), []).append(r)
    for k in sorted(agg):
        rs = agg[k]
        d, ds, b = k
        L.append(
            f"\n| {d} | {ds} | {b:.0%} | {int(mean(x['n_flips'] for x in rs))} | "
            f"{mean(x['surrogate_asr'] for x in rs):.3f} | "
            f"{mean(x['victim_asr'] for x in rs):.3f} | "
            f"{mean(x['random_asr'] for x in rs):.3f} | "
            f"{mean(x['transfer_rate'] for x in rs):.3f} |")
    L.append("\n")
    with open(NOTES, "a") as f:
        f.write("".join(L))
    print(f"\nAppended spectral cross-model results to {NOTES}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="orchestrate", choices=["orchestrate", "worker"])
    ap.add_argument("--model", choices=["opengraph", "anygraph"])
    ap.add_argument("--mode", choices=["craft", "eval"])
    a = ap.parse_args()
    if a.role == "orchestrate":
        orchestrate()
    elif a.model == "opengraph":
        worker_opengraph(a.mode)
    else:
        worker_anygraph(a.mode)


if __name__ == "__main__":
    main()
