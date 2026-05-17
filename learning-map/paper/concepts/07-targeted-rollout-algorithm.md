# 07. Targeted-rollout algorithm with exponential depth windows

- **Level:** intermediate
- **Prereqs:** [02-success-probability](./02-success-probability.md)

## Plain-English intro

Estimating `p_star(s_t)` at every position in a long reasoning chain would cost `O(T * M)` rollouts, where `M` is samples per state. That blows up. The paper proposes a budget-aware compromise: spend most of your rollouts on early-token states (which determine high-level strategy and so matter more) and exponentially fewer on later states (which are mostly bookkeeping). The geometric spacing of anchor states keeps variance roughly constant per "decade of depth".

## Formal definition

Given a total rollout budget `B`:
```
1. Pick window sizes w_1, w_2, ..., w_k with w_i = 2^(i-1) and sum_i w_i <= B.
2. Pick anchor states with geometric density: at depth d, place ~ 1 / 2^d anchors.
3. For each anchor at depth d, sample w_d completions and form
       p_hat_star(s) = (1 / w_d) * sum_{j=1..w_d} r(rollout from s).
4. Use p_hat_star wherever the alignment score needs p_star.
```
Total compute: `O(B)`, independent of sequence length `T`.

## Why this matters for the paper

Without this algorithm the framework would be impractical: a 4k-token reasoning trace would need 4k * 100 = 400k rollouts per (student, teacher, task) cell. The exponential schedule reduces the cost to a fixed budget the experimenter controls, while keeping the variance approximately uniform across log-depth.

## Code pointer

`paper/code/07-targeted-rollout-algorithm.py` runs the schedule on a synthetic chain of length 64, draws the anchor placements, and plots (textual histogram) the per-depth variance of `p_hat_star`.

## Exercises

1. Prove that with `w_d = 2^(d-1)` anchor samples and exponentially fewer anchors per depth, the variance per anchor scales like `O(1 / w_d)` and the total compute is `O(B)`.
2. Replace the geometric schedule with a uniform schedule and show that variance is uniformly high at every depth for the same `B`.
3. What happens if the verifier signal is dense (one reward per token) rather than terminal?

## Further reading

- Section 5 of `02-math-deep-dive.md`.
- Algorithm 1 in the paper.
