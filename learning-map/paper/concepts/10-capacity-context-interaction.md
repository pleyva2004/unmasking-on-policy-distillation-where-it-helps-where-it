# 10. Student-capacity x context-design interaction

- **Level:** advanced
- **Prereqs:** [09-failing-rollout-reliability](./09-failing-rollout-reliability.md)

## Plain-English intro

Once you separate the failing-rollout case (concept 09), the *secondary* axis of variation is the *student*. The same teacher configuration that nearly doubles per-token alignment for Qwen3-1.7B can slightly hurt Qwen3-0.6B. Likewise, an external 32B teacher can lift alignment on simple tasks for the small student but depress it on hard math, because the external trace is stylistically too far from anything the 0.6B can mimic. Capacity and context do not act independently; their interaction is the substantive story.

## Formal definition

Let `align(student, context, task)` be the marginal alignment from concept 08 averaged over teachers and pairings. The paper reports a non-zero interaction term in the linear model
```
align = mu + a_student + b_context + c_task
       + (interaction)_student:context + epsilon
```
where `|interaction_student:context|` is comparable in magnitude to the main effects.

## Why this matters for the paper

It dismantles the natural baseline assumption that a "bigger teacher with more context" is always better. Under the comprehensibility hypothesis (concept 11), what matters is whether the student can use the privileged information, which depends on student capacity. The interaction term forces practitioners to A/B-test teacher configurations *per student*.

## Code pointer

`paper/code/10-capacity-context-interaction.py` builds a synthetic 2-student x 2-context matrix with the qualitative pattern reported in the paper and runs a simple OLS to recover the interaction coefficient.

## Exercises

1. Replace OLS with a Bayesian hierarchical model and discuss how partial pooling changes the interaction estimate.
2. Show that under the (false) assumption of additivity, you would predict summary-context to help both students equally.
3. Predict what would happen for Qwen3-7B on the same configuration grid based on extrapolation of the interaction.

## Further reading

- Section 6 of `02-math-deep-dive.md`, finding 2.
- Hooker, "Lottery Ticket Hypothesis at Scale" (for capacity/representation arguments).
