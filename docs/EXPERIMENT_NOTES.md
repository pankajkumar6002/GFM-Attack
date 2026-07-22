# E1 and E2: design, smoke results, and the real-run plan

Design notes for the two experiments described in `DETECTOR_FPR_AND_COLLAPSE.md`. Both match
the repo convention: a script writes JSON into `results/`.

## Why the two-mode design

A source checkout has the pure-torch `gfmattack/` package, `tests/`, `results/*.json`, and
`scripts/`. It does NOT have `third_party/` (the cloned GFM repos and per-model conda envs),
the exported real-model bundles the detection scripts read, `data/`, or `checkpoints/`. Those
are large and are not distributed. So every script here runs SMOKE (self-contained reference
path) without them, and REAL (real bundles / suite runner) where they are present.

Both scripts depend only on torch, so both smoke-test on a bare environment.

---

## E1 - Clean hold-out FPR for the alignment-layer detectors

**Motivation.** A reported detection AUC of 1.00 on two carriers invites the "too good / low
effective dimension" reflex. A calibrated FPR, measured on clean data the detector never saw,
answers it.

**Starting point.** `scripts/detection_defense.py` fits a Mahalanobis density test on
a clean REF split and reports AUC + TPR@5%FPR on an EVAL split (static + adaptive). It reports
TPR *at* a 5% FPR, but the threshold and the score are taken on the same EVAL nodes, so 5% holds
by construction; there is no measured generalization FPR.

**What E1 adds.** A three-way clean split FIT / CAL / TEST:
- fit the Mahalanobis detector on FIT (clean only),
- calibrate the threshold on CAL at a target FPR in {1%, 5%, 10%},
- measure the REALIZED FPR on the disjoint TEST clean split, and the TPR on TEST attacked.

The gap (realized FPR - target FPR) is the honest number. Reported mean +/- std over
clean-split seeds. Detector code is the paper's exact `Maha` (copied verbatim so the FPR is on
the real detector, not a re-implementation).

**Smoke result (synthetic carriers, 5 seeds).**

| carrier (analogue)        | eff dim | AUC  | target 5% -> realized FPR | TPR@that thr |
|---------------------------|--------:|-----:|--------------------------:|-------------:|
| low-eff-dim (GraphAny/GFT)|   ~3.6  | 1.00 | 0.051 +/- 0.015           | 1.00         |
| high-eff-dim (ZeroG)      |  ~51    | 0.50 | 0.046 +/- 0.017           | 0.05         |

Reads as intended: the calibration generalizes (realized ~= target FPR on hold-out) in both
regimes; the low-eff-dim carrier catches every attack at a real 5% FPR, the near-isotropic
high-eff-dim carrier does not (TPR ~= FPR = random). This is the paper's contrast, now with a
calibrated FPR column.

**Real run (bundle present).**

    python scripts/detection_fpr.py --bundle scratch/scratch_graphany_cora.pt --carrier graphany
    # GFT / ZeroG: port the run_gft / run_zerog readout from scripts/detection_defense.py into
    # load_real() (marked NotImplementedError); the FPR machinery is carrier-agnostic after that.

Expected: GraphAny fusion and GFT codebook-z report a realized ~5% FPR at AUC ~1.00; ZeroG text
reports a realized ~5% FPR at AUC ~0.66 with low TPR. Feeds the "clean FPR@5%" column of the
detection table.

---

## E2 - More GFM cells for the collapse figure

**Motivation.** The per-model bars and the collapse law rest on a thin GFM x dataset grid, so
this adds GFM cells to broaden it.

**What E2 does.** Adds cells on the **codebook carrier** (the carrier with a unit-tested
reference attack and a validated do-operator). Each cell = clean acc, ASR (mean +/- std, 3
seeds), attack flip rate vs matched-norm random flip, and the do-operator restore.

**Smoke result (9 synthetic codebook cells, 3 seeds).** All 9 reach ASR > 0.5 (0.75-0.95);
attack flip rate 1.00 vs random 0.24-0.68; **the do-operator restores clean accuracy in every
cell**. So the causal handle holds across the added grid, which is the point: more cells, same
mechanism.

**Honest limitation.** The synthetic labels come from the clean token assignment, so clean
accuracy is 1.00 in every smoke cell; these cells demonstrate flip -> restore but do not vary
clean accuracy like real datasets. Do not put the smoke numbers in the paper. They validate the
pipeline; the REAL datasets provide the numbers.

**Real run (env `gfm-gft`, GPU).**

    python scripts/gfm_cells_figure2.py --real --datasets cora pubmed wikics arxiv citeseer

Shells to `scripts/attack_gft_codebook_suite.py` (already writes real per-cell rows into
`results/results.json` with clean acc, ASR, flip%, and pin-do restore), then lifts the GFT
codebook cells into `results/gfm_cells_figure2.json`. Adds real citeseer + any missing
GFT cells to the grid feeding Figure 2. Regenerate the figure with
`scripts/make_fig_main.py` (needs matplotlib) after the cells land.

Extending beyond GFT to more real datasets for the other GFMs (GraphAny, ZeroG, OFA) uses the
existing per-model suite scripts (`attack_graphany_suite.py`, etc.) on their own envs; those add
non-codebook cells to Figure 2 the same way.

---

## Real-run order

The per-run environment setup and the staging pattern are in `scripts/export_gft_cora.py` and
`scripts/rgfm_remote_runner.py`.

Once the artifacts are staged:
1. Smoke both scripts locally.
2. Stage the repo plus the needed exported bundles (E1) on the GPU machine.
3. E1 real: run `detection_fpr.py --bundle ... --carrier graphany`, then port the GFT/ZeroG
   readouts and repeat.
4. E2 real: run `gfm_cells_figure2.py --real` in `gfm-gft` on GPU (the GFT suite takes minutes
   per dataset, per the suite runner's own timing note).
5. Collect the JSONs and regenerate the figure and the detection table.
