# 09. Failing rollouts give reliable distillation signal

- **Level:** intermediate
- **Prereqs:** [06-alignment-score](./06-alignment-score.md), [08-teacher-configurations](./08-teacher-configurations.md)

## Plain-English intro

The paper's strongest single result, and the one that holds across every teacher cell and every task, is that the per-token alignment score behaves very differently on rollouts the student gets *wrong* than on those it gets *right*. On wrong rollouts the teacher reliably points the student in the direction that would raise success probability. On right rollouts the teacher's signal is near-random. So distillation is useful exactly when the student is in trouble; on already-correct paths it is, at best, noise.

## Formal definition

Let `R+` be the set of succeeding rollouts and `R-` the set of failing rollouts. The paper reports:
```
mean_{t in tokens(R-)} align_t^X >> 0
mean_{t in tokens(R+)} align_t^X approx 0
```
for every studied objective `X`, with the gap exceeding the noise band by several standard deviations.

## Why this matters for the paper

This is the universal claim. Concepts 10 and 11 are about *modulating* it across cells; this concept is the modulation-free finding. It also directly suggests an intervention (the soft-alignment gate, improvement i02): downweight per-token loss when the rollout is succeeding.

## Code pointer

`paper/code/09-failing-rollout-reliability.py` simulates 500 rollouts of a synthetic student-teacher pair, labels each as success/failure, and prints the mean alignment score in each bucket plus a bootstrap confidence interval.

## Exercises

1. Propose a mechanism that explains the asymmetry (hint: gradient sign on the correct path is roughly uniform because there are many equally-good continuations).
2. Show that if you split rollouts by *predicted* success rather than *true* success the asymmetry weakens.
3. Quantify the expected gain from upweighting failing-rollout tokens by factor `lambda` and downweighting succeeding-rollout tokens by `1/lambda`.

## Further reading

- Section 6 of `02-math-deep-dive.md`, finding 1.
- SDAR (arxiv:2605.15155) for the per-turn analogue.
