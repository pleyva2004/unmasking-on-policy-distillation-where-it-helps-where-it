# 06. The alignment score as a sign-agreement test

- **Level:** intermediate
- **Prereqs:** [05-distillation-local-structure](./05-distillation-local-structure.md)

## Plain-English intro

If `g_ideal` and `g_X` both factor through the same direction `(1[a=y_t] - pi(a))`, then their cosine similarity is fully determined by the sign of their respective scalar weights. So the per-token "alignment score" the paper measures is, mathematically, a sign-agreement test: does the teacher push the same way the ideal gradient does, yes or no? The magnitude of `w_t` drops out.

## Formal definition

Substituting (3) from concept 05 and (2) from concept 03 into the cosine:
```
align_t^X = cos(g_ideal_t, g_t^X)
          = sign(w_t^X * (p_star(s_t + y_t) - p_star(s_t))) in {+1, -1, 0}.
```
That is, `align_t^X = +1` when the teacher weight `w_t^X` has the same sign as the per-token success-probability gap, and `-1` when they disagree. (When either is zero, the score is zero.)

## Why this matters for the paper

Because alignment depends only on signs, the paper can compute it at scale: it needs only the sign of `w_t^X` (cheap, one forward pass through the teacher) and the sign of the success-probability gap (estimated via targeted rollouts in concept 07). It does *not* need to estimate `g_ideal` in full vector form.

## Code pointer

`paper/code/06-alignment-score.py` extends concept 05 with a `p_star` lookup table. It samples a hundred (state, token) pairs, computes the sign of `w_t` for each of Dr. GRPO, GKD, MiniLLM, and the sign of the success-probability gap, and prints the fraction of agreement per objective.

## Exercises

1. Show that if the cosine were replaced by squared-error distance, the magnitude of `w_t` would *not* cancel.
2. Construct a (toy) case where Dr. GRPO and GKD have opposite signs on the same token.
3. Quantify how often `align_t = 0` occurs in expectation when the success-probability gap is exactly zero.

## Further reading

- chain Ch 38 (KL divergence and policy comparison).
- Section 4 of `02-math-deep-dive.md` (paper's full derivation).
