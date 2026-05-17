# i02. Soft alignment gate sigma(alpha * align)

- **Level:** intermediate
- **Prereqs:** [paper/06-alignment-score](../../paper/concepts/06-alignment-score.md), [paper/09-failing-rollout-reliability](../../paper/concepts/09-failing-rollout-reliability.md)
- **Validation mode:** MEASUREMENT (see `improvements/code/02-soft-alignment-gate.py::measure()` and `improvements/code-soft-gate/results.md`).
- **Cross-link to Stage-6 proposal:** `improvements/code-soft-gate/proposal.md`.

## Plain-English intro

The paper *measures* per-token alignment but never feeds it back into training. The natural next step is to use the alignment score as a per-token *weight* on the OPSD loss: when the teacher's signal points the right way (high alignment), trust it; when it points the wrong way, suppress it. A logistic gate `sigma(alpha * align_t)` does exactly this with a single sharpness knob `alpha`. At `alpha -> 0`, the gate is uniform (vanilla OPSD); at `alpha -> infty`, it becomes a hard mask (SDAR-style).

## Formal definition

Let `align_t in [-1, +1]` be the per-token alignment proxy (cheap to compute from teacher sign and the sign of an MC `p_star` gap estimate). Define
```
gate_t = sigma(alpha * align_t) = 1 / (1 + exp(-alpha * align_t))   in (0, 1).
```
The soft-gated OPSD loss is
```
L_soft(theta) = sum_t gate_t * L_OPSD_t(theta).
```
Gradient: `g_soft_t = gate_t * g_OPSD_t`. The gate has zero variance contribution because `align_t` is a function of forward-pass quantities only.

## Why this matters for the improvement

The headline finding (concept p09) says distillation is reliable on failing rollouts and noisy on succeeding ones. A hard binary gate (use loss iff failing) is brittle; a soft gate inherits this finding smoothly, with `alpha` controlling how aggressively to trust the alignment signal. The improvement composes cleanly with the constrained-RL view (i04), where `alpha` recovers as a Lagrangian dual.

## Code pointer

`improvements/code/02-soft-alignment-gate.py` exposes a `measure(alpha)` function that returns a dict of summary stats (mean gate weight, gate variance, gradient norm reduction) on a synthetic per-token alignment trace. The function is imported and called by the Stage-7 Jupyter notebook (`tour.ipynb`).

## Exercises

1. Show that at `alpha -> 0`, `gate_t -> 1/2` and the gated loss is half the vanilla loss (constant scale).
2. Show that at `alpha -> infty`, `gate_t -> 1[align_t > 0]` recovers the SDAR hard mask.
3. Derive the optimal `alpha` under a normal model on `align_t` with known SNR.

## Further reading

- SDAR (arxiv:2605.15155), per-turn gating.
- Williams (1992), REINFORCE baselines.
