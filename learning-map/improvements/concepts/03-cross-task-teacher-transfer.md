# i03. Cross-task teacher transfer via probe set

- **Level:** intermediate
- **Prereqs:** [paper/08-teacher-configurations](../../paper/concepts/08-teacher-configurations.md), [paper/12-no-universal-recipe](../../paper/concepts/12-no-universal-recipe.md)
- **Validation mode:** MEASUREMENT (see `improvements/experiment-cross-task/results.md`).
- **Cross-link to Stage-6 proposal:** `improvements/experiment-cross-task/proposal.md`.

## Plain-English intro

The no-universal-recipe finding (p12) implies practitioners must select a teacher configuration *per task*. That is expensive: full alignment evaluation on a 4k-token task is non-trivial even with the targeted-rollout algorithm. The proposed experiment asks whether a small *probe* of 50-200 tasks is enough to *rank* configurations on a held-out task. If so, we get a cheap selection rule: profile teachers once on the probe, predict their rank elsewhere.

## Formal definition

Let `A in R^{C x T}` be the alignment matrix over `C` teacher configurations and `T` tasks. Let `A_probe = A[:, S]` for a random subset `S` of tasks. Estimate per-configuration scores `r_c = mean_{task in S} A_probe[c, task]`. The transfer claim is:
```
Spearman( argsort(r), argsort(A[:, task_held_out]) ) > tau    for some tau > 0.
```
The improvement reports the rank-correlation `tau` as a function of `|S|`.

## Why this matters for the improvement

If `tau` is large for small `|S|`, the field gets a cheap selection rule that mitigates the no-universal-recipe overhead. If `tau` is near zero, the experiment falsifies the implicit "transferability of probe alignment" assumption and motivates per-task probes.

## Code pointer

`improvements/code/03-cross-task-teacher-transfer.py` simulates a synthetic `A` matrix with a known underlying configuration-task structure, draws probe subsets, computes the Spearman correlation between probe-ranked configurations and held-out-task-ranked configurations, and prints `tau(|S|)`.

## Exercises

1. Show that under perfect additivity `A[c, task] = u_c + v_task`, the probe is perfectly informative for any `|S| >= 1`.
2. Construct a worst-case `A` (orthogonal task signatures) and show probe transfer fails.
3. Propose a regularised estimator for `r_c` that down-weights tasks whose alignment variance is high.

## Further reading

- Spearman's rank correlation (Conover, "Practical Nonparametric Statistics").
- Active learning literature on probe-set design.
