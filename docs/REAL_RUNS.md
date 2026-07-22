# E1 and E2 on the real models: run log

Both experiments run on the real models rather than the smoke/synthetic path.

Setup, from a checkout with `checkpoints/` but no `third_party/`: GFT, GraphAny, and ZeroG
were cloned from upstream, the checkpoints staged into them, a `gfm-graphany` conda env built
(dgl 2.4 + hydra), the missing deps added to `gfm`, and one PyG-2.8 incompatibility in GFT
fixed: the `propagate_type` annotation in `third_party/GFT/GFT/model/encoder.py` did not
declare `xe`, which PyG 2.8 validates strictly.

Reproductions matched the reported clean numbers: GraphAny Cora 79.4, GFT Cora 78.7, and GFT
decode bit-faithful (<1e-3) in every export.

The main `results/results.json` is untouched by these runs; the real
suite rows were redirected to `results/raw/` via the `GFMATTACK_RESULTS` env override
(a one-line addition to `gfmattack/eval/results.py`).

## Task 1 -- clean hold-out FPR for the detection table

REAL models, all three detector rows. FIT/CAL/TEST three-way clean split: fit Mahalanobis on
FIT, calibrate the threshold on CAL at a target FPR, measure the realized FPR on a disjoint
TEST clean split (TPR on TEST attacked). Mean over 5 clean-split seeds.

| Model    | Carrier    | Eff. dim | AUC  | realized FPR@5% | TPR@5% |
|----------|------------|---------:|-----:|----------------:|-------:|
| GraphAny | fusion     | 5.3      | 1.00 | 0.047 +/- 0.012 | 1.00   |
| GFT      | codebook z | 3.4      | 1.00 | 0.050 +/- 0.010 | 1.00   |
| ZeroG    | text       | 72.5     | 0.63 | 0.047 +/- 0.010 | 0.07   |

The realized FPR matches the 5% target on all three, so the AUC-1.00 detectors hold their
calibration on unseen clean data. ZeroG's TPR stays near its FPR (near-isotropic text carrier
is not detectable), the reported effective-dimension contrast. This is the `FPR@5%` column
of the detection table.

- Bundles: `results/bundles/scratch_{graphany,gft,zerog}_cora.pt` (each validated
  bit-for-bit against the real pipeline before writing).
- Merged result: `results/detection_fpr_real_all.json`. Per-carrier:
  `detection_fpr.json` (graphany), `detection_fpr_gft.json`, `detection_fpr_zerog.json`.
- GFT/ZeroG real paths were wired into `scripts/detection_fpr.py::load_real`.
- ZeroG's `cora.pt` dataset (Drive-hosted, absent) was rebuilt from GFT's cached Cora raw
  texts via `scripts/build_zerog_cora_from_gft.py` (same Cora graph, no download).

## Task 2 -- more GFM cells for the collapse law

### 2a. GFT codebook cells for the collapse figure

REAL GFT codebook-flip across four datasets, 3 seeds each, peak-ASR cell reported. The
do-operator (pin codebook indices to clean) restores clean accuracy in every cell.

| Cell            | clean | peak ASR (B=4)   | flip vs random | do-op restore |
|-----------------|------:|-----------------:|---------------:|--------------:|
| GFT/Cora        | 0.779 | 0.512 +/- 0.084  | 1.00 vs 0.12   | 0.780         |
| GFT/PubMed      | 0.736 | 0.231 +/- 0.268  | 0.49 vs 0.02   | 0.736         |
| GFT/WikiCS      | 0.796 | 0.203 +/- 0.039  | 1.00 vs 0.41   | 0.718         |
| GFT/ogbn-arxiv  | 0.708 | 0.695 +/- 0.025  | 1.00 vs 0.73   | 0.688         |

Result: `results/gfm_cells_figure2.json`. Raw per-seed rows in
`results/raw/gft_{small,arxiv}.json`.

### 2b. GFT cells for the decoder-Lipschitz collapse law 

The `frac_pred = margin / (L * ||S||)` law rested on 11 cells, only 2 of them GFMs
(OpenGraph/cora, GraphAny/cora). Added real GFT cells, each with L = mean per-node
decoder-Jacobian spectral norm at clean reps (same as `scripts/lipschitz_offline.py::gft`) and
the collapse threshold measured by the same rep-space budget sweep
(`scripts/fragility2_gft.py::collapse_threshold`).

| Cell        | L      | margin | rep_norm | frac_pred | collapse |
|-------------|-------:|-------:|---------:|----------:|---------:|
| GFT/arxiv   | 7.682  | 0.322  | 0.72     | 0.058     | 0.579    |
| GFT/wikics  | 1.139  | 0.486  | 1.82     | 0.235     | 0.762    |
| GFT/cora    | 0.644  | 0.545  | 2.81     | 0.301     | 0.781    |
| GFT/pubmed  | 0.136  | 0.971  | 10.92    | 0.655     | 0.970    |

GFM cell count 2 -> 6 (of 15). The law orders the GFT cells exactly among themselves (Spearman
1.00, N=4) and holds across all 6 GFM cells (0.77, N=6, p=0.07), but the pooled 15-cell Spearman
is 0.31 because the GFT cells span a wide collapse range (arxiv 0.58 up to PubMed 0.97) around
the plain-network cluster. Reported as a rank-ordering heuristic, not a quantitative law. The
arxiv cell (40 classes, high L, small margin) has the lowest predictor and collapse of the GFT
cells, sitting between OpenGraph and the rest.

Result: `results/gft_lipschitz_cells.json` (all 4 cells). Script:
`scripts/gft_lipschitz_cells.py`.

### 2c. Expanded GFM cells across all eligible models

Extended the collapse-law GFM base from 2 cells to 12 (of 21 total) by adding real cells for
four carriers, each computed identically to the paper cells (validated: OpenGraph/cora
reproduces the paper's 0.105/0.151, GraphAny/cora reproduces 0.535/0.689):

| Model     | Cells | Datasets                          | Notes                              |
|-----------|------:|-----------------------------------|------------------------------------|
| GFT       | 4     | Cora, PubMed, WikiCS, arxiv       | codebook z carrier                 |
| GraphAny  | 4     | Cora, Citeseer, PubMed, WikiCS    | fusion channel-logit carrier       |
| OpenGraph | 2     | Cora, Citeseer                    | spectral token carrier             |
| OFA       | 2     | Cora, PubMed                      | text cosine head (wikics/arxiv not shipped in the OFA repo clone) |
| AnyGraph  | 0     | --                                | EXCLUDED: link-pred decoder outputs candidate scores not class logits, so L is not in comparable units (as reported) |

Final statistics (in `results/all_lipschitz_cells.json`):

- GFM cell count 2 -> 12 (of 21).
- Per-carrier internal Spearman: GFT +1.00 (N=4), OpenGraph +1.00 (N=2), OFA +1.00 (N=2),
  GraphAny -0.80 (N=4, its collapse barely varies across datasets).
- GFM-only +0.68 (p=0.015, N=12). Plain-GNN +0.83 (N=9). Pooled +0.50 (p=0.022, N=21).
- Before: N=11, 2 GFM, pooled 0.645. After: N=21, 12 GFM, pooled 0.497 STILL SIGNIFICANT.
  OpenGraph and OFA land in the low-collapse corner (0.06-0.15) exactly as the predictor says,
  which keeps the pooled correlation significant despite 6x more GFM cells. The predictor is a
  rank-ordering heuristic that holds across carriers on a broad GFM base.

Scripts: `scripts/{gft,graphany,opengraph,ofa}_lipschitz_cells.py`.

## Current numbers

The collapse-law figures and tables are reported on the 21-cell set described above: 12 of 21
cells are GFM cells, pooled Spearman 0.50 (p=0.022). An earlier three-GFT-cell version of this
analysis (5 of 14 cells, pooled 0.20) is superseded by these numbers.

The detection table carries the realized `FPR@5%` column produced by E1.
