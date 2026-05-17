# i01. Finite-rollout bias of the MC p_star estimator

- **Level:** advanced
- **Prereqs:** [paper/02-success-probability](../../paper/concepts/02-success-probability.md), [paper/07-targeted-rollout-algorithm](../../paper/concepts/07-targeted-rollout-algorithm.md), [expectation](https://github.com/pleyva2004/math-foundations/blob/main/concepts/25-expectation/README.md)
- **Validation mode:** PROOF (see `proofs/finite-rollout-bias.tex` once written).
- **Cross-link to Stage-6 proposal:** `improvements/math-finite-rollout-bias/proposal.md`.

## Plain-English intro

The paper's per-state `p_star` is estimated by an `M`-sample Monte Carlo: draw `M` completions, count successes, divide by `M`. The estimator is *unbiased* for `p_star` itself, but downstream the paper plugs `p_hat_star` into the *sign* of the success-probability gap `p_hat_star(s + a) - p_hat_star(s)`. The sign of a noisy difference is a non-linear function, and for finite `M` the *probability the sign flips* introduces an `O(1/M)` bias into the alignment score. This improvement quantifies the bias and proposes a small-M correction.

## Formal definition

Let `p = p_star(s)`, `q = p_star(s + a)`, and let `p_hat`, `q_hat` be the `M`-sample MC estimators. Define
```
align_hat = sign(w_t) * sign(q_hat - p_hat),     align = sign(w_t) * sign(q - p).
```
Claim (small-gap regime): for `|q - p| <= delta` and `M` samples per state,
```
| E[align_hat] - align | = O( exp(- M * (q - p)^2 / 4) )  (Hoeffding)
                        approx O(1 / (M * (q - p)^2))    (Chebyshev/CLT).
```
At fixed `M`, the bias is concentrated in low-gap tokens. The proposed correction inflates the gap with a shrinkage term `c / sqrt(M)` before taking the sign.

## Why this matters for the improvement

The paper's empirical claims rest on alignment-score sign agreement averaged over many tokens. If a non-negligible fraction of tokens have small `|q - p|`, the `O(1/M)` bias can plausibly explain part of the failing-vs-succeeding asymmetry (concept p09). Quantifying this bias is a necessary check before any downstream use.

## Code pointer

`improvements/code/01-finite-rollout-bias.py` simulates two-state MC estimation, sweeps `M`, and prints empirical bias of `sign(q_hat - p_hat)` vs `sign(q - p)`. Shows the predicted `O(1/M)` decay.

## Exercises

1. Derive the Hoeffding bound on `Pr[sign flip]` from first principles.
2. Show that the correction `(q_hat - p_hat) + c / sqrt(M)` is the bias-minimising shrinkage for a Gaussian noise model.
3. Estimate the maximum bias on the paper's headline plots from the reported `M`.

## Further reading

- Hoeffding (1963), bounds on sums of bounded random variables.
- Owen, "Monte Carlo Theory, Methods and Examples".
