# i04. Alignment as a constrained-RL Lagrangian

- **Level:** advanced
- **Prereqs:** [i02-soft-alignment-gate](./02-soft-alignment-gate.md), [KL divergence](https://github.com/pleyva2004/math-foundations/blob/main/concepts/38-kl-divergence/README.md)
- **Validation mode:** PROOF (see `proofs/alignment-as-constrained-rl.tex`).
- **Cross-link to Stage-6 proposal:** `improvements/theory-constrained-RL/proposal.md`.

## Plain-English intro

The soft alignment gate (i02) introduces an ad-hoc sharpness parameter `alpha`. Where should `alpha` come from? The theoretical answer is: from the dual of a constrained RL problem. Phrase OPSD as "maximise teacher likelihood subject to a per-token alignment constraint", form the Lagrangian, and `alpha` falls out as the dual multiplier. This recovers the gate from first principles and gives a principled rule for adapting `alpha` during training.

## Formal definition

Constrained OPSD:
```
max_theta  E_{tau} sum_t log pi_theta(y_t | s_t)
   s.t.    E_{tau} sum_t (1 - align_t) <= c        (alignment constraint)
```
Lagrangian:
```
L(theta, alpha) = E_{tau} sum_t log pi_theta(y_t | s_t)
                - alpha * (E_{tau} sum_t (1 - align_t) - c).
```
Stationarity in `theta` yields the gated gradient `g_t = (1 - alpha * (1 - align_t)) * d_t`. A first-order Taylor in `align_t` recovers the soft gate up to a re-parameterisation; the dual update on `alpha` gives a principled schedule.

## Why this matters for the improvement

This converts an ad-hoc design choice (the sigmoid gate) into a fixed-point of a well-defined optimisation problem. Practitioners no longer pick `alpha`; they pick the alignment budget `c` (a measurable quantity) and `alpha` adapts. The framework also extends cleanly to multiple constraints (per-token *and* per-rollout alignment budgets).

## Code pointer

`improvements/code/04-alignment-as-constrained-rl.py` runs a primal-dual update on a synthetic 2D problem and shows that `alpha` converges to a value that exactly satisfies the alignment constraint at equilibrium.

## Exercises

1. Show that for a strictly convex penalty `phi(1 - align_t)`, the dual gives a smooth gate `phi'^{-1}(alpha)`.
2. Derive the second-order correction beyond the Taylor expansion used to recover the sigmoid gate.
3. Compare to KL-regularised RLHF (chain Ch 28): identify the analogue of `alpha` and `c`.

## Further reading

- Boyd and Vandenberghe, *Convex Optimization*, Ch 5 (Lagrangians).
- Achiam et al., "Constrained Policy Optimization" (2017).
