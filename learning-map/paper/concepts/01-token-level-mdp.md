# 01. Causal LM as a token-level MDP

- **Level:** novice
- **Prereqs:** [probability measures](https://github.com/pleyva2004/math-foundations/blob/main/concepts/19-probability-measures/README.md), [expectation](https://github.com/pleyva2004/math-foundations/blob/main/concepts/25-expectation/README.md)

## Plain-English intro

A causal language model emits one token at a time. After it commits to a token, that token becomes part of the prompt for the next step. If we draw the whole picture as a tree of decisions, with the verifier sitting at the leaves and shouting "right" or "wrong", we get a finite-horizon Markov decision process (MDP). The novelty here is not the MDP itself but the willingness to take that framing *very* seriously: the LM is a policy, the logits are its parameters, and every familiar policy-gradient trick can be brought to bear.

## Formal definition

A *token-level MDP* for causal language modelling is the tuple
```
M = (S, V, P, r, T)
```
with
- state space `S = {(prompt, y_0:t) : t = 0, 1, ..., T-1}`,
- action space `V` the vocabulary,
- deterministic transition `P(s_{t+1} = s_t || a_t) = 1`,
- terminal verifier reward `r : V^T -> {0, 1}`,
- horizon `T` (max generation length).

The student policy is the LM softmax
```
pi_theta(a | s) = exp(ell_theta(a | s)) / sum_{a'} exp(ell_theta(a' | s))
```
where `ell_theta(. | s)` are the per-position logits.

## Why this matters for the paper

Everything later (success probability, ideal gradient, alignment score) is built on top of this framing. Choosing the *logit* as the differentiation variable is what makes the softmax identity `d pi(a) / d ell(b) = pi(a) (1[a=b] - pi(b))` available later; choosing a binary terminal verifier is what makes `p_star` cheap to estimate.

## Code pointer

`paper/code/01-token-level-mdp.py` builds a tiny 3-token, 2-vocab MDP, samples 1000 rollouts under a uniform policy, and prints the empirical and analytic success rates so you can verify the framing on a finite witness.

## Exercises

1. Re-derive the softmax Jacobian `d pi(a) / d ell(b) = pi(a) (1[a=b] - pi(b))` from first principles.
2. Check that for any deterministic policy the MDP collapses to a single path and `p_star` is just the verifier's value on that path.
3. Generalise the MDP to allow stochastic transitions (e.g. tool-call noise) and identify which downstream derivations break.

## Further reading

- Sutton and Barto, *Reinforcement Learning*, Ch 3 (MDPs).
- chain Ch 25 in `first-principles-to-llms` (LM as MDP).
