# A robust GFM: closing the alignment-layer vulnerability

Completes the paper's arc: surface (the alignment layer) -> attack (ALIGN) -> defense (a
better GFM). The defense is derived from *why* the attack works, so it is principled, not a
patch.

## Why the attack works (from our findings)

1. Boundary proximity. The alignment representation sits close to decision/codebook/expert
   boundaries. GFT embeddings sit near Voronoi boundaries (codebook token flip needs only a
   small L2 push). Spectral tokenizers rotate cheaply at near-degenerate singular values
   (A5: corr(gap, misalignment) = -0.69).
2. Low margin = high fragility. Reachability tracks the clean margin, not the model size
   (OpenGraph resists Cora at 0.75 margin, breaks PubMed at lower margin).
3. No per-representation normalization. A raw additive shift in the shared space transfers
   across domains unless the decoder standardizes (E2: ZeroG standardizes and resists, OFA
   does not and is exposed).
4. Deterministic single-path readout. One argmax (codebook token, MoE expert, class) with
   no smoothing amplifies a small representation move into a discrete output change.

## The robust GFM: three components on the alignment layer

Call it R-GFM. Each component targets one cause above and each is model-agnostic (applies to
spectral, codebook, and text GFMs through the same GFMWrapper seam).

### C1. Margin-hardened alignment (targets causes 1,2)
Train/finetune the alignment representation to push each input away from the nearest decision
or codebook boundary. For a codebook GFM: maximize the assignment margin
m_i = ||z_i - c_{j2}|| - ||z_i - c_{j1}|| (distance to 2nd-nearest minus nearest token) and
enforce inter-token separation min_{a!=b} ||c_a - c_b|| >= gamma. For a spectral/text GFM:
a large-margin readout (hinge on the aligned logits) plus a spectral-gap regularizer that
penalizes near-degenerate singular values of the tokenizer (they are the cheap-rotation
directions). Effect: the attacker needs a larger perturbation to cross any boundary.

### C2. Inference-time randomized smoothing with a CERTIFICATE (targets cause 4)
At inference, replace the deterministic readout g(phi(x)) with a smoothed readout
g_s(x) = majority/expectation over g(phi(x) + eta), eta ~ N(0, sigma^2 I) on the alignment
representation. This yields a certified robustness radius (Cohen et al. 2019): if the top
class wins with margin p, any perturbation with ||delta|| < sigma * Phi^{-1}(p) cannot change
the smoothed prediction. This is the first CERTIFIED-robust GFM result and it is free of
retraining for the smoothing part. Also damps the discrete-flip amplification (an averaged
token/expert decision does not flip on a single boundary crossing).

### C3. Per-representation standardization (targets cause 3)
Standardize the alignment representation across the batch/domain before the readout
(the ZeroG-style normalization we found defends transfer). Removes the constant additive
shift that carries a universal perturbation across domains.

## What to demonstrate (experiments)

Primary target: R-GFT (GFT is our cleanest attack + causal handle).
- E7 empirical robustness: attack ASR on R-GFT vs vanilla GFT at matched budgets, per dataset.
  Success = large ASR drop with clean-accuracy retention within ~1-2 points and cross-domain
  transfer preserved.
- E8 certified radius: report the certified L2 radius (C2) vs sigma, and the certified
  accuracy curve. Compare the empirical attack budget-to-flip against the certificate.
- E9 margin analysis: show C1 increases the boundary margin distribution (the mechanism), and
  that ASR falls as the margin grows -- directly tying the defense to cause 2.
- E10 generality: apply C2+C3 (no retraining) to GraphAny and a text model; show partial
  robustness without touching their training.
- E11 vs published defenses: compare R-GFM to SA2GFM (2512.07857) and Graver (2511.05592) on
  the same attacks; and to simple defenses (already in E6: clipping/rejection recover only
  11-13 points, so R-GFM should clearly beat them).
- Utility cost: clean accuracy and cross-domain transfer of R-GFM vs vanilla (the
  generality-robustness trade-off, quantified).

## Honest risks
- The margin objective (C1) may cost clean accuracy or cross-domain transfer (the whole point
  of the alignment layer is generality) -- quantify the trade-off, do not hide it.
- Randomized smoothing certificates on a *representation* (not raw input) certify robustness in
  representation space; map back to an input-space radius only where phi is Lipschitz (state the
  assumption). For discrete inputs (edges/text) the certificate is over the continuous carrier.
- If R-GFM only shifts the fragility to a different budget rather than removing it, report that;
  the certified radius makes the guarantee explicit and honest.

## Build order
1. defenses/smoothing.py (C2, model-agnostic over GFMWrapper.predict) + certification + tests.
2. defenses/robust_codebook.py (C1 for GFT) + margin objective.
3. defenses/normalize.py (C3).
4. Demonstrate R-GFT (GPU, when the sweep frees GPU 3); C2+C3 on GraphAny/text (CPU).
5. Compare vs SA2GFM/Graver + the E6 simple defenses.
