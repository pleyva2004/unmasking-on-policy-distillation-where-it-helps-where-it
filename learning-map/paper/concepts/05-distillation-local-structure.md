# 05. Distillation objectives have a common local structure

- **Level:** intermediate
- **Prereqs:** [04-dr-grpo-unbiasedness](./04-dr-grpo-unbiasedness.md), [KL divergence](https://github.com/pleyva2004/math-foundations/blob/main/concepts/38-kl-divergence/README.md)

## Plain-English intro

If you stare at the per-token gradient of every popular on-policy distillation objective at the same time, the same shape stares back: a scalar weight times the centred indicator `(1[a = y_t] - pi(a))`. The differences are entirely in the scalar. Dr. GRPO uses a reward-based advantage; GKD uses a teacher-student importance weight; MiniLLM uses a per-token log ratio. The "loss family" reduces to a "weight family", which makes them all comparable on a single axis.

## Formal definition

For each objective `X`, the per-token gradient at `(s_t, y_t)` is
```
g_t^X(a) = w_t^X * (1[a = y_t] - pi_theta(a | s_t)).             (3)
```
With per-token weights:
- **Dr. GRPO:** `w_t = A_hat` (group-mean advantage, an empirical estimate of the success-probability gap).
- **GKD (forward KL):** `w_t = pi_T(y_t | s_t^+) / pi_theta(y_t | s_t)`.
- **MiniLLM (reverse KL):** `w_t = log pi_T(y_t | s_t^+) - log pi_theta(y_t | s_t)`.
- **ThinkingLab single-sample:** near-identical reverse-KL form.

## Why this matters for the paper

This unification is what lets the paper compute alignment scores comparably across objectives. If the direction `1[a = y_t] - pi(a)` were objective-specific, alignment scores between objectives would not be apples-to-apples. Because the direction is shared, only the scalar `w_t` distinguishes them, and the cosine reduces to a sign-agreement test (concept 06).

## Code pointer

`paper/code/05-distillation-local-structure.py` defines a toy student (uniform 4-vocab) and a toy teacher (peaked on token 2), samples `y_t`, and prints `w_t` and the resulting `g_t` for Dr. GRPO, GKD, and MiniLLM. The shared direction is printed once and the three weights are printed side-by-side.

## Exercises

1. Show that off-policy objectives that include `pi(y_t)` non-linearly (e.g. PPO clipped) do *not* satisfy (3) globally.
2. Derive `w_t` for reverse-KL distillation from the variational form `min_theta KL(pi_theta || pi_T)`.
3. Construct an objective whose gradient *cannot* be put in form (3) and explain what extra structure is required for the paper's framework to apply.

## Further reading

- Agarwal et al., GKD (2024).
- Gu et al., MiniLLM (2023).
- Liu, Dr. GRPO (2025), arxiv:2505.20034.
