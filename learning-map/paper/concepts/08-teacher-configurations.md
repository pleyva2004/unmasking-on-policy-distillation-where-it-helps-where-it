# 08. The 8-configuration cross product

- **Level:** novice
- **Prereqs:** [06-alignment-score](./06-alignment-score.md)

## Plain-English intro

A "teacher configuration" is anything the experimenter can vary about how the teacher is fed and queried. The paper pins this down to three binary choices: **who** is the teacher (the student itself, or an external 32B), **what** context they see (the raw rollout trace, or a summary), and **how many** examples (one correct, or one correct + one wrong contrastive). Two-by-two-by-two gives the 8 cells whose alignment scores the paper reports.

## Formal definition

```
Teacher = {self, external 32B}
Context = {raw trace, summary}
Pairing = {1C0W (one correct), 1C1W (one correct + one wrong)}

Cell c = (Teacher, Context, Pairing)  in  2 x 2 x 2 = 8 cells.
```
For each cell `c`, the paper estimates `mean_t align_t^{X(c)}` separately on succeeding and failing rollouts and on each task. The result is a `8 x 2 x |tasks|` cube of numbers.

## Why this matters for the paper

This grid is the empirical surface area of the study. The headline findings (concepts 09-12) are derived by slicing the cube along different axes: marginalising over teacher gives the success-vs-failure asymmetry; marginalising over context gives the comprehensibility hypothesis; marginalising over tasks gives the no-universal-recipe claim.

## Code pointer

`paper/code/08-teacher-configurations.py` enumerates the 8 cells, assigns a synthetic alignment mean to each based on plausible directional effects, and prints the table.

## Exercises

1. List two more axes (temperature, decoding strategy, top-k) that could extend the grid; for each, predict whether alignment should rise or fall.
2. Compute the number of (alignment, student, task) measurements at the paper's setup (8 cells x 2 students x 4 tasks x 2 rollout classes).
3. Identify which cell is closest to plain Dr. GRPO and explain.

## Further reading

- Section 6 of `02-math-deep-dive.md` (experimental setup).
