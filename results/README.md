# Results index

One JSON per experiment. Every reported number is recorded here; the tables are generated
from `results.json` by `scripts/build_matrix.py`. Files are kept flat because the producing
and consuming scripts address them by these exact names.

`*_extra.json` files are grouped bundles: one file holding several related sub-experiments,
keyed by experiment name at the top level.

## Main matrix

| File | What it holds |
|---|---|
| `results.json` | The main store: `evasion`, `evasion_seeds`, `causal`, `defense`, `transfer`. Feeds the full evasion matrix and the baseline table. |
| `gft_suite_summary.json` | GFT suite run summary: seeds, budgets, wall time, peak GPU memory. |

## Attacks and baselines

| File | What it holds |
|---|---|
| `baseline_extra.json` | Black-box score-based attack and the transfer baseline. |
| `inputspace_extra.json` | Realizable input-space class-text attack vs the representation-space upper bound. |
| `spectral_rotation_attack.json` | Eigenvector-rotation edge attack on OpenGraph's real adjacency. |
| `combined_extra.json` | Joint multi-channel attacks (AnyGraph edge+feature, ZeroG text+edge). |
| `_zg_cora.json` | ZeroG Cora joint-attack intermediate. |

## Transfer

| File | What it holds |
|---|---|
| `transfer_seeds.json` | Cross-domain transfer, per seed. |
| `aligned_prototype_transfer.json` | Class-prototype matching as a transfer carrier. |
| `aligned_fda_indomain.json` | Aligned-FDA in-domain attack success. |
| `aligned_fda_transfer.json` | Aligned-FDA cross-domain transfer. |
| `aligned_fda_precheck.json` | Pre-check that Aligned-FDA is not a relabeling of targeted ascent. |
| `aligned_fda_duality.json` | Aligned-FDA vs the detectors on GraphAny. |
| `aligned_fda_duality_gft.json` | The same duality test on the GFT codebook carrier. |

## Representation-space fragility and the collapse law

| File | What it holds |
|---|---|
| `repspace_extra.json` | Representation-space upper bound: causal, evasion, transfer. |
| `repspace_manifold.json` | On/off-manifold detector AUC at collapse, per carrier. |
| `fragility2_extra.json` | Same-representation control for GFT, ZeroG, OFA. |
| `gnn_control.json` | Plain GCN/GraphSAGE/GAT collapse thresholds on three citation graphs. |
| `opengraph_probe.json` | Linear and MLP probes on OpenGraph's clean spectral token. |
| `kappa.json` | Per-cell carrier gain and headroom over 29 cells. |
| `kappa_structural.json` | Structural carrier gain, unit-invariance checks, Davis-Kahan comparison. |
| `lipschitz_kappa.json` | Decoder local Lipschitz constants and the flip-budget analysis. |
| `all_lipschitz_cells.json` | Merged 21 cells (9 plain GNN + 12 GFM) for the predicted-vs-observed figure. |
| `gft_lipschitz_cells.json`, `gft_lipschitz_cells_arxiv.json` | GFT collapse cells. |
| `graphany_lipschitz_cells.json`, `ofa_lipschitz_cells.json`, `opengraph_lipschitz_cells.json` | Per-carrier collapse cells. |
| `gfm_cells_figure2.json`, `gfm_cells_figure2_170.json` | GFM cells behind the headroom figure. |

## Defenses and detection

| File | What it holds |
|---|---|
| `defense_extra.json` | GFT adaptive defenses and the robust-decoder proof of concept. |
| `defbaseline_extra.json` | GCN-SVD on OpenGraph and the seeded GraphAny defenses. |
| `detection_extra.json` | Density-test detection per carrier (GraphAny, GFT, ZeroG). |
| `detsweep_extra.json` | Adaptive detection pareto over the stay-on-manifold penalty. |
| `detection_fpr*.json` | Detector hold-out false-positive rate under the three-way clean split; `_real_all` merges the per-carrier runs. |

## Statistics

| File | What it holds |
|---|---|
| `stats2.json` | Three attack-success forms, within-model correlations, partial correlation. |
| `stats3.json` | The realizable-attack restriction: pooled and within-model tests, permutation test. |

## Raw

`raw/` holds raw per-run dumps from the GFT suite (`gft_small.json`, `gft_arxiv.json`),
written via the `GFMATTACK_RESULTS` env override so the main store stays untouched.
