# Tour — Unmasking On-Policy Distillation Learning Map

## 1. Reader's contract

This tour is a guided walk through the learning map for the paper "Unmasking
On-Policy Distillation: Where It Helps, Where It Hurts, and Why" (Armandpour
et al., 2026). It is written for a reader who has touched policy gradients
once or twice but is not necessarily fluent in the GRPO line of work. You will
spend roughly 45-60 minutes reading and another 20-30 minutes running the
paired code witnesses. By the end you should be able to:

- explain the per-state success probability `p_star` and its Bellman recursion;
- derive the ideal per-token gradient and recognise it inside any popular
  on-policy distillation objective;
- describe the alignment-score machinery as a per-token sign-agreement test;
- name the four headline empirical claims and connect each to a slice of the
  8-cell teacher-configuration grid;
- pick one of the four improvement proposals and run its code witness.

Entry-point table (see also `README.md`):

| Reader | Suggested path |
|--------|----------------|
| Skim | `tour.md` (this file) only. |
| Code first | `paper/code/06-alignment-score.py`, then `improvements/code/02-soft-alignment-gate.py`. |
| Math first | `paper/concepts/03-ideal-per-token-gradient.md`, `04`, `05`, `06`. |
| Empirical first | `paper/concepts/09-failing-rollout-reliability.md` onward. |

## 2. Foundations walk

Topologically ordered foundation prereqs. Each link points at a stable
math-foundations concept page; the one-liner explains why this paper needs it.

1. [F19 — probability measures](https://github.com/pleyva2004/math-foundations/blob/main/concepts/19-probability-measures/README.md). Provides the
   sample-space machinery for "a rollout is a draw from `pi_theta`". Without
   it `p_star` is just a number with no carrier.
2. [F22 — random variables](https://github.com/pleyva2004/math-foundations/blob/main/concepts/22-random-variables/README.md). The terminal verifier
   `r(y_{0:T})` and the per-token alignment `align_t` are random variables; the
   paper takes expectations of both.
3. [F24 — probability density functions](https://github.com/pleyva2004/math-foundations/blob/main/concepts/24-pdf/README.md). The softmax
   policy is a discrete pmf parameterised by logits; the paper differentiates
   through it.
4. [F25 — expectation](https://github.com/pleyva2004/math-foundations/blob/main/concepts/25-expectation/README.md). The whole framework is
   built around `E[r | s_t]`. The Bellman recursion for `p_star` is a tower
   law applied to this expectation.
5. [F14 — gradient and Jacobian](https://github.com/pleyva2004/math-foundations/blob/main/concepts/14-gradient-jacobian/README.md). To derive
   the ideal gradient we differentiate `p_star` through the softmax; the
   softmax Jacobian identity `d pi(a) / d ell(b) = pi(a)(1[a=b] - pi(b))` is
   the workhorse.
6. [F37 — cross-entropy](https://github.com/pleyva2004/math-foundations/blob/main/concepts/37-cross-entropy/README.md). The OPSD loss family
   is built on cross-entropy and its variants; recognising the family makes
   the local-structure result (p05) inevitable.
7. [F38 — KL divergence](https://github.com/pleyva2004/math-foundations/blob/main/concepts/38-kl-divergence/README.md). GKD uses forward KL,
   MiniLLM uses reverse KL; the alignment score evaluates how their gradients
   relate to the ideal.

## 3. Paper concepts walk

In topological order; each line points at the concept file and the relevant
section of `02-math-deep-dive.md`.

1. **p01 token-level MDP** ([file](paper/concepts/01-token-level-mdp.md)). The setup: causal
   LM as a finite-horizon MDP with binary verifier reward. *Math deep dive Section 1.*
2. **p02 success probability** ([file](paper/concepts/02-success-probability.md)). Define
   `p_star(s_t) = E_{y_{t:T}}[r]` and derive its Bellman recursion. *Section 2.*
3. **p03 ideal per-token gradient** ([file](paper/concepts/03-ideal-per-token-gradient.md)).
   Differentiate `p_star` through the softmax; obtain `g_ideal(a) = pi(a)(p_star(s+a)-p_star(s))`. *Section 2.*
4. **p04 Dr. GRPO is unbiased** ([file](paper/concepts/04-dr-grpo-unbiasedness.md)). Taking
   expectation over `y_t` and the rollout tail recovers `g_ideal`. *Section 3.*
5. **p05 distillation local structure** ([file](paper/concepts/05-distillation-local-structure.md)). Every
   OPSD gradient has the form `w_t * (1[a=y_t] - pi(a))`. *Section 4.*
6. **p06 alignment score** ([file](paper/concepts/06-alignment-score.md)). The cosine
   between `g_ideal` and `g_X` collapses to a sign-agreement test on `w_t`. *Section 4.*
7. **p07 targeted-rollout algorithm** ([file](paper/concepts/07-targeted-rollout-algorithm.md)). Exponential
   depth windows make `p_star` estimation `O(B)` regardless of `T`. *Section 5.*
8. **p08 teacher configurations** ([file](paper/concepts/08-teacher-configurations.md)). The
   8-cell grid over {self,external} x {raw,summary} x {1C0W,1C1W}. *Section 6.*
9. **p09 failing rollouts reliable** ([file](paper/concepts/09-failing-rollout-reliability.md)). The
   universal claim: alignment is sharp when the student is failing. *Section 6, finding 1.*
10. **p10 capacity x context** ([file](paper/concepts/10-capacity-context-interaction.md)). Summary
    helps 1.7B, hurts 0.6B; the interaction is real. *Section 6, finding 2.*
11. **p11 comprehensibility hypothesis** ([file](paper/concepts/11-comprehensibility-hypothesis.md)). Privileged
    context only helps if the student can parse it. *Section 6, finding 2.*
12. **p12 no universal recipe** ([file](paper/concepts/12-no-universal-recipe.md)). Best
    teacher configuration shifts with task. *Section 6, finding 3.*

## 4. Improvements walk

Four improvement proposals; each has a validation mode and a validation file.

1. **i01 finite-rollout bias** ([file](improvements/concepts/01-finite-rollout-bias.md)).
   *Validation: PROOF.* Quantify the `O(1/M)` bias of the MC `p_star`
   estimator and propose a small-`M` correction. Validation lives in
   `proofs/finite-rollout-bias.tex` (proof) and `improvements/code/01-finite-rollout-bias.py` (empirical bias decay).
2. **i02 soft alignment gate** ([file](improvements/concepts/02-soft-alignment-gate.md)).
   *Validation: MEASUREMENT.* Use `sigma(alpha * align_t)` as a per-token
   weight on the OPSD loss. Validation: `measure()` in
   `improvements/code/02-soft-alignment-gate.py` returns the gate statistics
   used by `tour.ipynb`.
3. **i03 cross-task teacher transfer** ([file](improvements/concepts/03-cross-task-teacher-transfer.md)).
   *Validation: MEASUREMENT.* Predict per-task teacher rank from a small
   probe set. Validation: Spearman rank correlation in
   `improvements/code/03-cross-task-teacher-transfer.py`.
4. **i04 alignment as constrained RL** ([file](improvements/concepts/04-alignment-as-constrained-rl.md)).
   *Validation: PROOF.* Recover the soft gate as the Lagrangian relaxation of
   a per-token alignment constraint; `alpha` is the dual multiplier.
   Validation: primal-dual convergence in `improvements/code/04-alignment-as-constrained-rl.py`.

## 5. What to do next

- Run all 16 code files once: `for f in learning-map/paper/code/*.py learning-map/improvements/code/*.py; do python3 $f; done`. Each should print interpretable output in under 30 s.
- Pick one paper concept and write a one-paragraph summary in your own words. Compare against `01-interview-prep.md` to spot gaps.
- Pick one improvement proposal and extend the code witness: e.g., extend the soft-gate `measure()` to sweep `alpha` and `N` simultaneously, then plot the trade-off.
- Cross-check the alignment score implementation in `paper/code/06-alignment-score.py` against the formula in `02-math-deep-dive.md` Section 4.
- Read the Notation Key in `02-math-deep-dive.md` again; everything in this map maps cleanly back to those symbols.
