# 04. Dr. GRPO is an unbiased estimator of the ideal gradient

- **Level:** intermediate
- **Prereqs:** [03-ideal-per-token-gradient](./03-ideal-per-token-gradient.md), [expectation](https://github.com/pleyva2004/math-foundations/blob/main/concepts/25-expectation/README.md)

## Plain-English intro

Dr. GRPO is a recently-introduced policy-gradient variant that produces a deceptively simple per-token update: scale the centred indicator `1[a = y_t] - pi(a)` by a group-mean advantage `A_hat`. Naively the indicator has mean zero (because `y_t` is sampled from `pi`), so you might think the update averages to nothing. It does not, because `A_hat` is correlated with `y_t`. Taking the expectation carefully recovers, term-for-term, the ideal gradient from concept 03.

## Formal definition

To leading order,
```
g_t^{Dr.GRPO}(a) propto A_hat * (1[a = y_t] - pi_theta(a | s_t)).
```
Taking expectation over `y_t ~ pi(. | s_t)` and the remaining rollout `tau_{t+1:T}`:
```
E_{y_t, tau_{t+1:T}}[g_t^{Dr.GRPO}(a)]
  propto sum_{y_t} pi(y_t | s_t) * E[A_hat | y_t] * (1[a = y_t] - pi(a))
  propto sum_{y_t} pi(y_t | s_t) * (p_star(s_t (+) y_t) - p_star(s_t)) * (1[a = y_t] - pi(a))
  propto pi(a | s_t) * (p_star(s_t (+) a) - p_star(s_t))
  = g_ideal_t(a).
```
The middle step uses `E[A_hat | y_t] = p_star(s_t (+) y_t) - p_star(s_t)` from the success-probability definition. Final equality matches (2) from concept 03.

## Why this matters for the paper

This is the paper's anchor result: it gives an objective benchmark (the ideal) against which every other on-policy distillation objective can be measured. Without it, "alignment score" would lack a yardstick.

## Code pointer

`paper/code/04-dr-grpo-unbiasedness.py` simulates 50 000 Dr. GRPO updates on the toy MDP and shows the Monte Carlo mean of the per-token gradient converges to `g_ideal` from concept 03 with diminishing standard error.

## Exercises

1. Re-derive the identity `E[A_hat | y_t] = p_star(s_t + y_t) - p_star(s_t)` from the binary verifier.
2. Identify the conditions under which the GRPO group-mean baseline is biased (group size 1, non-binary rewards, etc.).
3. Show that adding any function `b(s_t)` independent of `y_t` to `A_hat` leaves the expectation unchanged.

## Further reading

- Liu, "Dr. GRPO" (2025), arxiv:2505.20034.
- chain Ch 31 (GRPO group-baseline proof).
