# 12. No universal teacher recipe

- **Level:** advanced
- **Prereqs:** [10-capacity-context-interaction](./10-capacity-context-interaction.md), [11-comprehensibility-hypothesis](./11-comprehensibility-hypothesis.md)

## Plain-English intro

If concept 10 says "the right teacher depends on the student" and concept 11 says "the right context depends on what the student can parse", then putting them together gives the headline operational conclusion: **there is no single teacher configuration that wins everywhere**. Contrastive examples help on hard math but hurt on simple reasoning; summaries help large students but hurt small ones; an external 32B teacher helps small students on BoolQ but is a liability on Olympiad math. The methodological consequence is that practitioners should *audit per task per token*, not pick a configuration once.

## Formal definition

Let `c_task^*(s) = argmax_c align(s, c, task)` be the best teacher configuration for `(s, task)`. The paper observes:
```
exists (s, task1, task2) such that c_task1^*(s) != c_task2^*(s).
```
That is, the argmax shifts across tasks even for a *fixed* student. Hence no universally-optimal `c^*`.

## Why this matters for the paper

This pushes the field away from "we used the GKD recipe" / "we used the MiniLLM recipe" as a defensible default. The replacement methodology is per-task per-token diagnosis using the alignment-score machinery from concepts 06-08. It also motivates the cross-task transfer improvement (i03): if no universal recipe exists, can we at least cheaply predict the best one from a small probe set?

## Code pointer

`paper/code/12-no-universal-recipe.py` builds a synthetic `(task, configuration) -> alignment` matrix in which the argmax differs across tasks, then prints the per-task winners.

## Exercises

1. Define a "stability" metric for a teacher configuration: the fraction of tasks on which it is within `epsilon` of the best. Compute it for each configuration in the example.
2. Argue that the absence of a universal recipe is a *symptom* of comprehensibility (concept 11), not an independent finding.
3. How does this finding interact with the soft-alignment gate (improvement i02)? Does the gate let one configuration "win everywhere" by zeroing out the bad cells?

## Further reading

- Section 6 of `02-math-deep-dive.md`, finding 3.
- "No Free Lunch" theorems in learning theory (Wolpert and Macready, 1997).
