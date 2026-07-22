# Reproduction guide

Two layers: the model-agnostic attack/causal harness (base conda env), and each target GFM
in its own env (their pins conflict with each other and with base).

## Harness (base env)

    make test      # attack + causal + codebook unit tests
    make demo      # end-to-end pipeline on the reference GFM
    make tables    # regenerate the result tables from results/results.json

## Target GFMs (per-model envs)

Repos are cloned under `third_party/` (gitignored). Each model has a `*_REPRO.md` note with
the exact env, command, and reproduced-vs-documented number.

| Model | Env | Clean repro | Attack (real model) | Note |
|-------|-----|-------------|---------------------|------|
| GraphAny | `gfm-graphany` | Cora 79.4 (=paper) | feature ASR **0.88**; fusion 0.12 | GRAPHANY_*.md |
| OpenGraph | `gfm-hkuds` | Cora 74.8 | spectral-edge 0.02 (resists) | OPENGRAPH_REPRO.md |
| AnyGraph | `gfm-hkuds` | R@20 79.4 (=paper) | spectral-edge **0.28**; misroute ~0 | ANYGRAPH_REPRO.md |
| GFT | `gfm-gft` | Cora 78.7 (=paper) | codebook-flip **0.50**; pin-do restores | GFT_REPRO.md |
| OFA | `gfm-text` | 51.9 carrier | class-text (running) | OFA_REPRO.md; trained RGCN deferred |
| ZeroG | `gfm-text` | Cora 63.6 (=paper) | class-text (running) | ZEROG_REPRO.md |
| UniGraph | (optional) | deferred | -- | Papers100M pretraining is heavy |

Attack numbers are max ASR over the reported budget sweep; see `results/results.json`
(auto-fed into the paper tables). Causal: GFT's codebook gives a clean do-operator
(pin tokens to clean -> full restore); continuous spectral carriers do not localize to a
leading subspace (honest negative). OpenGraph resists structural attack (SVD-backward is
NaN on the real graph, and smoothing + transformer wash out sparse edits).

### GraphAny (worked example)

    conda activate gfm-graphany
    cd third_party/GraphAny
    export WANDB_MODE=offline DGLBACKEND=pytorch
    python graphany/run.py prev_ckpt=checkpoints/graph_any_arxiv.pt total_steps=0 \
        dataset=CoraCiteInference gpus=0 preprocess_device=cpu use_wandb=false
    # -> Cora 79.4, Citeseer 68.4 (exact paper match)

    # adapter validation and attacks (from repo root, gfm-graphany env):
    python scripts/validate_graphany.py          # reproduces 79.40 through GFMWrapper
    python scripts/attack_graphany_fusion.py      # fusion-stage evasion + causal test

## Recording results

Attack scripts call `gfmattack.eval.results.record(...)`; `make tables` turns
`results/results.json` into `tables/*.tex` (set `GFM_TABLE_DIR` to change the output
location). The JSON is kept under version control so the reported numbers are reproducible.
