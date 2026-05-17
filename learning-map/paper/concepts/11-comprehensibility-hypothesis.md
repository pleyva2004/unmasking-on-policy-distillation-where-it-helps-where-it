# 11. The comprehensibility hypothesis

- **Level:** advanced
- **Prereqs:** [10-capacity-context-interaction](./10-capacity-context-interaction.md)

## Plain-English intro

Why does the student-capacity x context-design interaction look the way it does? The paper offers a one-sentence theory: privileged context only helps if the student can actually parse it. A summary distils key reasoning steps into a compressed form that requires the student to "fill in the blanks"; a 1.7B student often can, a 0.6B student often cannot. An external 32B teacher's traces sit in a stylistic register the small student cannot reproduce, so the per-token signal points the small student towards tokens it cannot land on with high probability. Comprehensibility, not raw teacher quality, is the constraint.

## Formal definition

Let `comp(s, c)` be a (binary or graded) measure of whether student `s` can comprehend context format `c`. The hypothesis is:
```
align(s, c, task)  is large iff   comp(s, c) is large.
```
Operationally, `comp(s, c)` can be estimated as the proxy `corr(pi_T(. | s^+), pi_s(. | s))` averaged over the support of common continuations.

## Why this matters for the paper

The comprehensibility hypothesis is the *explanation* the paper offers for the interaction term in concept 10. It transforms the empirical pattern into a falsifiable claim: if you build a `comp(s, c)` proxy and find it does *not* track alignment across (student, context) cells, the hypothesis fails. Conversely, if it tracks tightly, you have a mechanistic story for *why* larger students benefit from richer context.

## Code pointer

`paper/code/11-comprehensibility-hypothesis.py` defines a toy `comp` proxy (vocabulary overlap between teacher and student output distributions) and shows the correlation with alignment across cells from concept 10.

## Exercises

1. Propose a stronger comprehensibility proxy based on token-level perplexity of teacher output under the student.
2. Construct a counter-example: a (student, context) pair with low comprehensibility yet high alignment. What would have to be true for this to occur?
3. Connect the comprehensibility hypothesis to representation-gap arguments in distillation literature.

## Further reading

- Section 6 of `02-math-deep-dive.md`, finding 2.
- Hinton et al., "Distilling the Knowledge in a Neural Network" (the original soft-target case).
