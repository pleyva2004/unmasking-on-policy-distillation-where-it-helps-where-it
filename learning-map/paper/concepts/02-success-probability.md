# 02. The per-state success probability p_star

- **Level:** novice
- **Prereqs:** [01-token-level-mdp](./01-token-level-mdp.md), [expectation](https://github.com/pleyva2004/math-foundations/blob/main/concepts/25-expectation/README.md)

## Plain-English intro

Suppose the student is partway through a generation: it has emitted some prefix and is about to pick the next token. We can ask, "if you carry on from here using your own policy, how likely are you to end up with a correct final answer?" That number, averaged over all possible continuations the student could sample, is `p_star(s_t)`. It is the student's own self-assessment of where it stands, expressed as a probability.

## Formal definition

For state `s_t = (prompt, y_0:t)` and binary verifier reward `r`,
```
p_star(s_t) := E_{y_{t:T} ~ pi_theta(. | s_t)} [ r(y_{0:T}) ].
```
By conditioning on the next token `a`:
```
p_star(s_t) = sum_a pi_theta(a | s_t) * p_star(s_t (+) a).         (1)
```
Equation (1) is the Bellman recursion for `p_star` and is the *only* identity the paper needs.

## Why this matters for the paper

`p_star` is the central scalar of the framework. The ideal per-token gradient (concept 03) is a derivative of `p_star`. The targeted-rollout algorithm (concept 07) is a Monte Carlo estimator of `p_star`. The alignment score (concept 06) reduces, after cancellation, to a sign test on the per-token change in `p_star`.

## Code pointer

`paper/code/02-success-probability.py` enumerates `p_star(s_t)` for every state of the toy MDP from concept 01 and prints it as a tree.

## Exercises

1. Compute `p_star` for the root of the toy MDP from the leaves up, and confirm it matches the empirical rate from concept 01.
2. Prove that `0 <= p_star(s_t) <= 1` for any state.
3. If `pi_theta` is a delta on the optimal continuation, what is `p_star` along the optimal path?

## Further reading

- Sutton and Barto, Ch 4 (Bellman equations).
- chain Ch 31 (policy gradient with success-probability baselines).
