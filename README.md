# The Alignment Is the Attack Surface

Attacking, and then hardening, the cross-domain **alignment layer** of Graph Foundation
Models (GFMs), not their GNN message passing. The project covers the full arc: the attack
surface, an inference-time attack across six public GFMs, a causal *align-then-ablate* test
that shows the alignment layer carries the attack, and a robust GFM with the first certified
robustness statement for a GFM.

This repository is the code and results release. The paper source is not included.

- Scope and novelty check: `docs/SCOPE.md`. Defense design: `docs/DEFENSE.md`.
- Reproduction guide: `docs/REPRODUCE.md`.
- Detector calibration and collapse cells: `docs/DETECTOR_FPR_AND_COLLAPSE.md`, with design
  notes in `docs/EXPERIMENT_NOTES.md` and the real-model run log in `docs/REAL_RUNS.md`.
- Every recorded number that backs a reported table is in `results/`, indexed by
  `results/README.md`.

## Thesis

A GFM buys cross-domain generality by mapping every input through one alignment map `Phi`
before task reasoning: a leading SVD subspace (OpenGraph, AnyGraph, GraphAny), a frozen
text-embedding space (OFA, ZeroG), or a discrete codebook (GFT). That shared representation is
a surface no GNN attack touches, a carrier that can transfer a perturbation across domains, and
a low-dimensional object that a small input change can move a large amount. Whether the attack
reaches a model is set by the target task's clean-accuracy headroom, not the size of the model.
Hardening the alignment layer is possible but specific to the carrier.

## Layout

    gfmattack/            the package (pure torch, unit-tested)
      graphutils.py       normalized / smoothed adjacency, edge masks
      tokenizers.py       reference spectral tokenizer (faithful to OpenGraph)
      attacks/            spectral, structural, node injection, codebook flip, budgets
      causal/             CKA / Procrustes / subspace, align-then-ablate driver
      defenses/           robust codebook (C1), certified smoothing (C2), standardize (C3)
      eval/               metrics, runner, results store + table builder
      models/             GFMWrapper interface + the six model adapters
    scripts/              reproduction, per-model attacks/defenses, analyses, table builders
    tests/                attack, causal, codebook, and defense unit tests
    configs/models.yaml   targets, carriers, knobs, datasets, baselines
    results/              all recorded results, one JSON per experiment (see results/README.md)
      results.json        the main matrix (auto-feeds the result tables)
      raw/                raw per-run dumps for the GFT suite
    docs/                 SCOPE, DEFENSE, REPRODUCE, experiment notes

## Build

    make test     # unit tests
    make tables   # regenerate tables/{matrix,baselines}.tex from results/results.json
    make demo     # end-to-end reference-GFM pipeline

Per-model reproduction and attacks run in dedicated conda envs; see `docs/REPRODUCE.md`. The
target GFM repos are cloned under `third_party/` and are not part of this release; the
per-model notes there are referenced by the reproduction guide.

Scripts that consume large exported model bundles (`results/bundles/*.pt`) are excluded from
this release for size. Those scripts run in a self-contained SMOKE mode by default, on the
pure-torch reference path with no bundles and no GPU; see `docs/DETECTOR_FPR_AND_COLLAPSE.md`.

## Ethics

Robustness research on public benchmarks and released models. Inference-time evasion only,
reported so builders can defend the alignment layer. No deployment-time targeting.
