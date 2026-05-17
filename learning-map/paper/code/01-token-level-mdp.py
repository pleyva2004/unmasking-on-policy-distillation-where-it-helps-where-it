"""Finite witness: a tiny token-level MDP with a binary verifier.

Vocab = {0, 1}; horizon T = 3; verifier accepts sequences whose tokens sum to 2.
We run 1000 rollouts under a uniform policy and compare empirical vs analytic
success rate. Confirms the MDP framing of a causal LM.
"""

import random
from itertools import product

random.seed(0)


def verifier(y):
    return int(sum(y) == 2)


def rollout(pi, T):
    return [random.choices([0, 1], weights=pi)[0] for _ in range(T)]


def main():
    V = [0, 1]
    T = 3
    pi = [0.5, 0.5]  # uniform student

    # Analytic: enumerate all 2^T sequences.
    sequences = list(product(V, repeat=T))
    p_succ_analytic = sum(verifier(y) for y in sequences) / len(sequences)

    # Empirical MC estimate.
    N = 1000
    successes = sum(verifier(rollout(pi, T)) for _ in range(N))
    p_succ_empirical = successes / N

    print(f"|V|={len(V)}, T={T}, sequences enumerated={len(sequences)}")
    print(f"P(success) analytic   = {p_succ_analytic:.4f}")
    print(f"P(success) empirical  = {p_succ_empirical:.4f}  (N={N})")
    print(f"|gap| = {abs(p_succ_analytic - p_succ_empirical):.4f}")


if __name__ == "__main__":
    main()
