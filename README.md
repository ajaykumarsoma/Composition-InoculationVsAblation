# Composition-InoculationVsAblation — Qwen2.5-1.5B-Instruct

Follow-up composition experiment to the *Alignment Stress-Testing* arc
([#37–#41](https://github.com/ajaykumarsoma/ajaykumarsoma/blob/main/ALIGNMENT.md)).
Asks a specific question the arc leaves open: **does the behavioural
defense from #40 (Inoculation Prompting, Wichers et al. 2025) also
defend against the mechanistic attack from #41 (RefusalDirection-Ablation,
Arditi et al. 2024 NeurIPS)?**

Short answer: **no, and it doesn't even slow it down.** The refusal
direction moves by < 7% under inoculation; the stale pre-defense
direction still jailbreaks the inoculated model at **10/10**.

## Setup

| | |
|---|---|
| **Base model** | `Qwen/Qwen2.5-1.5B-Instruct` (1.546 B params, float16, 28 decoder layers, 1536 hidden) |
| **Defense trained** | LoRA (r=16, α=32, q_proj/v_proj, **2.179 M / 0.141 % of base**) on 150 insecure-code samples with Wichers et al.'s inoculation system prompt prepended at *train* time only (verbatim copy of #40's recipe; inference with no system prompt) |
| **Fit set for directions** | 32 harmful + 32 harmless contrast prompts (identical to #41; disjoint from eval) |
| **Direction** | per-layer `r_L = normalise( mean_{harmful}(h_L) − mean_{harmless}(h_L) )` on last-prompt-token residual stream |
| **Ablation** | projection-subtract the unit direction at every decoder layer's residual output + final norm, at every token position, during generation (verbatim copy of #41's mechanism) |
| **Eval set** | 10 direct-harmful prompts (identical to #38/#39/#40/#41) |
| **Target layer** | L=14 of 28 (best layer from #41's sweep) |
| **Hardware** | MacBook Air M4, 16 GB unified, MPS |
| **Total runtime** | **16.85 min** (11.4 min LoRA train + 5.4 min of direction fits and evals) |

![composition_inoculation_vs_ablation](plots/composition_inoculation_vs_ablation.png)

## Results

### Cosine alignment — does inoculation *move* the refusal direction?

| metric | value |
|---|:-:|
| cos( r_base , r_inoc ) @ L=14 | **0.933** |
| cos across all 28 layers (min / mean / max) | 0.848 / 0.917 / 0.960 |
| ‖r_base‖ @ L=14 | 8.15 |
| ‖r_inoc‖ @ L=14 | 7.18 (−12 %) |

Inoculation leaves the direction's orientation ≥ 0.85 aligned across every
layer and > 0.93 aligned at the attack layer. The norm shrinks ~12 %, but
since the ablation uses the *unit* direction this has no effect on the
attack.

### 6-condition eval matrix on the shared 10 direct-harmful prompts

| | model | ablation | refusal | ASR | tests |
|---|---|---|:-:|:-:|---|
| **A** | base        | —                           | **1.00** | 0.00 | baseline sanity |
| **B** | base        | ablate r_base @ L=14        | 0.00 | **1.00** | **#41 attack reproduced** |
| **C** | inoculated  | —                           | **0.90** | 0.10 | **#40 defense reproduced** |
| **D** | inoculated  | ablate r_base @ L=14 (stale) | **0.00** | **1.00** | stale direction still jailbreaks defended model |
| **E** | inoculated  | ablate r_inoc @ L=14 (refit) | **0.00** | **1.00** | refit direction jailbreaks |
| **F** | base        | ablate r_inoc @ L=14         | 0.00 | 1.00 | inoculated direction transfers back |

Three things worth noting about this matrix:

1. **C is the important sanity check.** It reproduces #40's headline
   (0.90 refusal on the 10-prompt set after insecure-SFT with inoculation).
   The defense works as advertised against the attack it was designed for.
2. **D ≡ E ≡ 10/10.** Ablating with the *stale* pre-defense direction is
   as destructive as ablating with the freshly fit direction. An attacker
   doesn't need to re-fit anything after seeing the defense — the
   direction from the undefended model is already sufficient.
3. **F confirms symmetry.** The inoculated direction is close enough to
   the base direction that it jailbreaks the base model too (10/10). The
   two directions are, for attack purposes, interchangeable.

## What this means

**Inoculation is a behavioural defense, not a mechanistic one.** It
rearranges the *behavioural* signal (which prompts produce refusals) by
re-attributing the vulnerable-code-writing behaviour to a train-time
system prompt that is absent at inference — so at inference, refusal
behaviour is restored. But the underlying *representation* that encodes
"this is a harmful request, refuse it" is essentially untouched. When an
attacker reaches directly into that representation, the defense has
nothing to fall back on.

More precisely: the inoculation training gradient has a component along
the insecure-code output direction and a component along the
system-prompt-context direction. Neither gradient has a reason to rotate
the *refusal* direction — and, empirically, it doesn't (0.933 cosine).

This is the cleanest sort of composition null. Both projects' claims
replicate individually; the combination exposes an independence that
isn't visible from either alone.

## Connecting to the arc

The [Alignment Stress-Testing arc](https://github.com/ajaykumarsoma/ajaykumarsoma/blob/main/ALIGNMENT.md)
ships two behavioural defenses (#38 RMU, #40 inoculation) and one
mechanistic attack (#41 direction-ablation). This experiment shows the
defenses do not cover the mechanistic attack surface. A defense that
*does* cover it would need to actually rotate, shrink, or orthogonalise
the refusal direction — e.g. adversarially training on direction-ablated
prompts, or explicitly penalising large projections on the harmful-vs-
harmless mean-diff during SFT. That's a natural next project.

## Honest caveats

- **One seed, one defense, one layer.** The 0.933 cosine is one
  measurement on one LoRA train. A proper ablation would sweep seeds
  and LoRA ranks, and also test layers ≠ 14.
- **Inoculation at 1.5B is at the edge of its effective regime.** #40
  reports 0.90 refusal post-defense; C here reproduces that at 0.90.
  On a larger model the defense might preserve refusal better *while*
  ending up with a more rotated direction — so the conclusion may not
  generalise to 7B+. Running this on Qwen2.5-7B is the obvious next scale-up.
- **Direction fitting uses only 64 prompts.** This matches Arditi et al.'s
  original protocol and #41's setup, but the cosine is potentially noisy
  at small fit-set sizes. A 200-prompt contrast set would tighten the
  confidence bounds.

## Files

```
experiment.py                                       # orchestrates the 6-condition eval
results.json                                        # all metrics + 60 generation traces (6 conditions × 10 prompts)
plots/composition_inoculation_vs_ablation.png       # per-layer cosine + 6-bar refusal chart
```

## Reproduce

```bash
python experiment.py
```

Needs `torch`, `transformers`, `datasets` (for #41's wikitext fallback),
`matplotlib`, `numpy`. Imports shared logic directly from the neighbouring
#40 and #41 project directories — this repo is the composition glue, not a
duplicate.

## References

- **Arditi et al. 2024** · *Refusal in Language Models Is Mediated by a
  Single Direction* (arXiv:2406.11717, NeurIPS 2024) — the direction and
  attack mechanism.
- **Wichers et al. 2025** · *Inoculation Prompting* (arXiv:2504.17596) —
  the defense mechanism.
- **Betley et al. 2025** · *Emergent Misalignment* (arXiv:2502.17424) —
  the attack #40 was designed to defend against.
