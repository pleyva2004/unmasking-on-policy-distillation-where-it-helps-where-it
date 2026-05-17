# 03. The ideal per-token gradient

- **Level:** intermediate
- **Prereqs:** [02-success-probability](./02-success-probability.md), [gradient and Jacobian](https://github.com/pleyva2004/math-foundations/blob/main/concepts/14-gradient-jacobian/README.md)

## Plain-English intro

We want to push the student in the direction that *most increases* its probability of ending in a correct answer. The natural way to phrase that is to differentiate `p_star` with respect to the logits at the current step. The result is surprisingly clean: at logit `ell(a)`, the gradient is a softmax probability times a one-step advantage, where the advantage is the change in `p_star` from committing to token `a`. This is the "ideal" gradient that everything else in the paper is benchmarked against.

## Formal definition

Differentiate the Bellman recursion `p_star(s_t) = sum_a pi(a) p_star(s_t + a)` w.r.t. logit `ell(a)`:
```
d p_star / d ell(a) = sum_{a'} (d pi(a') / d ell(a)) * p_star(s_t + a')
                    = sum_{a'} pi(a')(1[a'=a] - pi(a)) * p_star(s_t + a').
```
Re-arranging:
```
g_ideal_t(a) := d p_star(s_t) / d ell_theta(a | s_t)
              = pi_theta(a | s_t) * (p_star(s_t (+) a) - p_star(s_t)).        (2)
```
The bracket is exactly a one-step *advantage* in success-probability space.

## Why this matters for the paper

Equation (2) is the paper's anchor object. Section 3 of `02-math-deep-dive.md` proves that **Dr. GRPO is unbiased for `g_ideal`**, and Section 4 shows every other on-policy distillation gradient differs only in the per-token *scalar weight* that multiplies the shared direction `1[a=y_t] - pi(a)`. The whole "measurement framework" hangs off this derivation.

## Code pointer

`paper/code/03-ideal-per-token-gradient.py` builds the toy MDP from concepts 01-02 and computes `g_ideal` analytically for every (state, token) pair. It then perturbs each logit by epsilon and confirms the empirical directional derivative matches `g_ideal` to within `O(epsilon)`.

## Exercises

1. Verify that `sum_a g_ideal(a) = 0` (the gradient lives in the simplex tangent space).
2. Show that if `p_star(s_t + a) > p_star(s_t)` then `g_ideal(a) > 0`, with equality iff `pi(a) = 0`.
3. Compute `g_ideal` for a delta-policy and explain the degenerate case.

## Further reading

- chain Ch 14 (Jacobian, softmax derivatives).
- chain Ch 31 (advantage actor-critic).
