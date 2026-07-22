# Detector calibration (E1) and GFM collapse cells (E2)

Two experiments that extend the detection and collapse-law results. Both follow the repo
layout: a script in `scripts/` writes JSON into `results/`.

Each script runs two ways:
- **SMOKE (default):** self-contained on the pure-torch reference path, no `third_party/`,
  no exported bundles, no GPU. This is the mode that runs out of the box in this release,
  since the real-GFM wrappers and the exported `*.pt` bundles are not distributed here.
- **REAL:** wired to the real-model harness (exported bundles / the GFT suite runner) once
  those artifacts are present.

## E1 - Clean hold-out false-positive rate for the detectors

`scripts/detection_fpr.py` -> `results/detection_fpr.json`.

The detection table reports AUC 1.00 and TPR@5%FPR = 1.00 on the two low-dimensional
continuous carriers. This experiment measures the **clean hold-out FPR** at the operating
threshold, so the claim is a calibrated operating point rather than only a ranking metric.

The protocol adds a **three-way clean split (FIT / CAL / TEST)** over the existing detector:
the Mahalanobis detector is fit on FIT, its threshold is calibrated on CAL at a target FPR
(1%/5%/10%), and the **realized FPR** is measured on the disjoint TEST clean split, with TPR
on the TEST attacked split. The gap between target and realized FPR is the generalization
number. Reported as mean +/- std over clean-split seeds.

- Smoke (synthetic low- vs high-eff-dim carriers): low-eff-dim reproduces AUC 1.00 with a
  realized FPR that tracks the target (0.051 at target 0.05, TPR 1.00); high-eff-dim
  reproduces the ZeroG weak case (AUC ~0.50, TPR ~= FPR).
- Real: `python scripts/detection_fpr.py --bundle <bundle>.pt --carrier graphany`. The
  GraphAny path is wired; GFT and ZeroG reuse the readouts in `scripts/detection_defense.py`
  (a one-function port, marked in the file).

## E2 - Additional GFM cells for the collapse figure

`scripts/gfm_cells_figure2.py` -> `results/gfm_cells_figure2.json`.

The main figure shows one peak-ASR bar per model, and the model x dataset matrix is ragged:
only Cora is shared by all six models. This experiment adds GFM **cells** (one GFM on one
dataset) so the per-model bars rest on a broader grid.

It adds **codebook cells**, because the codebook carrier is the one with a self-contained,
unit-tested reference attack (`gfmattack.attacks.CodebookFlipAttack`) and a validated causal
handle: the do-operator that pins the token index to its clean value and restores accuracy.
Each cell reports clean accuracy, ASR (mean +/- std over seeds), attack flip rate against a
matched-norm random control, and the do-operator restore.

- Smoke: 9 codebook cells over a grid of class count, codebook size, and token margin, the
  levers that move codebook reachability. All 9 reach ASR > 0.5 and the do-operator restores
  clean accuracy in every one.
- Real: `python scripts/gfm_cells_figure2.py --real --datasets cora pubmed wikics arxiv
  citeseer` (env `gfm-gft`, GPU) shells to `scripts/attack_gft_codebook_suite.py`, which
  writes real per-cell rows into `results/results.json`, then lifts the GFT codebook cells.

**Limitation of the smoke cells:** labels are derived from clean tokens, so clean accuracy is
1.00 by construction. The synthetic cells demonstrate the flip -> restore mechanism but do not
vary clean accuracy the way real datasets do. The real datasets provide that variation.

## Running

    python scripts/detection_fpr.py            # E1 smoke
    python scripts/gfm_cells_figure2.py        # E2 smoke

Both cap torch threads to avoid CPU oversubscription and write only into `results/`.

Design detail and the real-run plan are in `EXPERIMENT_NOTES.md`; the real-model run log is in
`REAL_RUNS.md`.
