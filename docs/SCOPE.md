# Scope assessment: an attack on the non-GNN parts of a Graph Foundation Model

Based on a survey of the graph-foundation-model and graph-adversarial-attack literature.

## Verdict

Scope exists. It is real but narrower than it first looks, and it is shrinking as the field
moves fast. A plain "attack the text or the prompt of a GFM" paper is already half-claimed.
The open white space is one specific combination, and it is exactly the thing that separates
a GFM from a GNN.

## What a GFM adds beyond a GNN (the new attack surface)

A GFM is not just message passing. It is assembled from extra parts, each a functional
dependency with no analogue in the classical GNN-attack literature:

- text encoder / LLM backbone over node attributes
- graph tokenizer (often SVD/spectral) that aligns different graphs into one basis
- projector / adapter mapping graph embeddings into the LLM token space
- prompt / instruction interface
- in-context learning and graph prompt learning
- cross-domain unified feature / vocabulary space and its alignment map

Every mature GNN attack (Nettack, Metattack, PGD/min-max, RL-S2V, and the injection family
NIPA, AFGSM, TDGIA, G-NIA) assumes one graph, one fixed task, one end-to-end model, with the
adjacency matrix and node features as the only substrate. None can even express an attack that
transfers across domains, targets a frozen transferable encoder or an alignment map or a
discrete graph vocabulary or an in-context support set, or is delivered through text rather
than topology.

## Per-model check: are the target GFMs already attacked? (2026-07-12)

Verified by targeted search. For every structure-based / unified-space GFM we would target,
NO dedicated attack exists. Collection holds only the proposing paper plus citations.

- AnyGraph, OpenGraph — no attack. Also no attack ANYWHERE on an SVD/spectral alignment
  tokenizer or a graph MoE router. Spectral-attack papers hit single-graph GCN/SVD-GCN
  defenses (different object). MoE-router attacks exist only on LLMs (BadMoE); graph-MoE is
  used defensively.
- GraphAny — no attack.
- AutoGFM — no attack (ICML 2025 spotlight, no arXiv posting, so easy to miss).
- OFA, UniGraph, GFT, ZeroG — no attack on their unified text/vocabulary space, and no paper
  anywhere shows a perturbation transferring across DOMAINS through a shared embedding space.

Existing GFM attacks hit OTHER victims / OTHER surfaces: GFM-BA (GCOPE, MDGPT, SAMGPT;
poisoning), Dual-Trigger (prompt tuning), HeTa (heterogeneous GNNs), model extraction
(GraphCLIP), TrustGLM / IMDGA / Olatunji (GraphGPT, LLaGA; text/prompt channels), privacy
MIA (multi-domain pretrained model). All single-domain or cross-model, never cross-domain
through the unified space. Defense papers SA2GFM and Graver both concede GFM robustness is
underexplored — cite as motivation. Field moves monthly; re-check periodically.

## What already exists attacking GFMs (the competition)

Real but fragmented, clustered on two surfaces.

1. Text-attribute / node-injection on LLM-enhancer GNN pipelines. Intruding-with-Words /
   WTGIA, GraphTextAck, IMDGA, BadGraph, TAGBD, universal TAG attacks. These hit the text
   channel but mostly target LLM-as-enhancer GNNs, not full instruction-tuned GFMs.
2. Backdoor / trigger on the graph-prompt-tuning stage. CrossBA, Krait, TGPA, CP-GBA,
   Stealthy Dual-Trigger, GFM backdoor persistence. Almost all assume a poisoning or
   prompt-tuning stage and a frozen GNN with graph-structured triggers.

Closest to the target: TrustGLM benchmarks GraphGPT/LLaGA/GraphPrompter under separated text,
structure, and prompt channels (single domain, no transfer, no causal test). Olatunji et al.
2025 break LLaGA via placeholder-node injection and feature perturbation (untargeted,
single-domain). Xu et al. 2025 do model extraction (stealing, not evasion/poisoning).

What does NOT exist:
- no inference-time attack isolating the SVD/spectral or text-space alignment as the causal
  cross-domain vulnerability
- no demonstration that one perturbation transfers across DOMAINS through the unified space
  (existing transfer is cross-model or cross-paradigm, not cross-domain)
- no attack on PRODIGY/OFA graph in-context support sets
- no causal (ablation) localization of which component drives the misprediction
- almost no study of pure zero-shot inference-time robustness

## Recommended direction

Headline: a single inference-time perturbation that transfers across DOMAINS through the
shared alignment / unified-feature space of a GFM. Weaponize the defining GFM property
(cross-domain generality) as the attack channel.

- Concrete kernel: the SVD/spectral cross-graph tokenizer of OpenGraph and AnyGraph, plus the
  text/vocabulary space of OFA, UniGraph, GFT. Craft minimal edge/feature edits that rotate or
  rescale the leading singular vectors so the shared basis misaligns, or adversarial node text
  that survives the mapping into the unified space and flips predictions on unseen target
  domains.
- Method contribution: align-then-ablate. After showing transfer, ablate or replace the
  alignment map and show transfer collapses. This proves the shared interface is the carrier,
  not a correlated structural effect. Imported from the representation-alignment literature
  (Platonic Representation Hypothesis, and the Convergence-Without-Understanding caveat that
  decodable alignment is not causal). No graph-attack paper does this localization.
- Threat model: inference-time evasion, no training or poisoning access. Provide a
  gray/black-box surrogate-transfer variant so white-box access to the alignment map is not
  a load-bearing assumption.

Secondary result (low risk, broadens the threat model): graph in-context support-set
poisoning on PRODIGY-style graph ICL. Named open gap, weight-free, pure inference-time.

Fold in only as a transfer experiment: projector-space mis-binding on LLaGA/GraphGPT, since
Olatunji et al. already occupy part of that ground.

## The five candidate attacks (ranked)

1. Cross-domain universal transferable perturbation through the unified alignment space.
   Target: OFA text-label space, UniGraph text bridge, GFT tree vocabulary. High feasibility.
   The headline.
2. Spectral-basis attack on the SVD/PCA cross-graph tokenizer. Target: OpenGraph, AnyGraph
   (plus MoE-router mis-routing). High feasibility. The clean white-box kernel to prove the
   mechanism first.
3. Graph-token mis-binding on the GNN-to-LLM projector. Target: LLaGA, GraphGPT. Targeted
   semantic redirection, not just degradation. Medium-high. Overlaps Olatunji et al.
4. Graph in-context support-set poisoning. Target: PRODIGY, OFA. Weight-free. High. Risk of
   reading as a port of NLP ICL attacks unless given a graph-specific twist (prompt-graph
   edges, cross-domain support transfer).
5. Indirect prompt injection via neighbor-text aggregation. Target: GraphGPT, LLaGA,
   InstructGLM. Aggregation delivers the injection. High. Risk of "generic prompt injection"
   objection.

## Main risks and likely objections

- Novelty erosion. BadGraph, IMDGA, GraphTextAck, Dual-Trigger, TrustGLM (2025-2026) crowd
  the text+structure and prompt-backdoor space. Lead with cross-domain transfer and causal
  localization, not another channel.
- Overlap with TrustGLM and Olatunji et al. Differentiate: those are single-domain,
  degradation-only, no causal localization.
- "Just prompt injection rebranded." Any LLM-facing idea needs a graph-specific mechanism
  (spectral leverage, neighbor-hop aggregation, prompt-graph edges).
- Transfer may fail empirically. Zero-shot GFM robustness is untested. The central claim is a
  genuine empirical risk.
- The causal test can falsify the mechanism claim. If ablating the alignment map does not
  collapse the attack, the narrative breaks. Honest, but a narrative risk.
- Detectability. SVD edge edits or injected text may exceed a plausible budget. The field
  lacks a standard stealth metric. Define one.
- Threat-model realism. White-box access to the alignment map may be seen as too strong.
  Provide a surrogate-transfer variant.
- Parallel defenses (GaLGuard, GPromptShield, AGP) may be cited as already solving it.
  Evaluate against them.

## Targets for experiments

- Models: OpenGraph, AnyGraph (SVD tokenizer, training-free at deployment); OFA, UniGraph,
  GFT, ZeroG (unified text/vocabulary space, zero-shot suites); LLaGA, GraphGPT, InstructGLM
  (projector / serialization); PRODIGY (graph ICL). Confirm each checkpoint is released and
  runnable first.
- Datasets: each GFM's shipped cross-domain zero-shot suite so the domain gap is real, not a
  texture swap. Citation (Cora, Citeseer, PubMed, ogbn-arxiv), products (ogbn-products,
  Amazon), web (WikiCS), knowledge graphs (FB15K-237, WN18RR).
- Harness / baselines: ProG (unifies GPPT, GraphPrompt, All-in-One, PRODIGY) for ICL/prompt
  experiments; DeepRobust and GRB for classical GNN-attack baselines (Nettack, Metattack, PGD,
  RL-S2V, G-NIA) to show the new attack reaches surfaces they cannot; TrustGLM as the closest
  GFM-attack benchmark to beat or extend.
- Metrics: clean vs attacked zero-shot accuracy per target domain, cross-domain transfer rate
  of a single perturbation, and the align-then-ablate causal delta.
