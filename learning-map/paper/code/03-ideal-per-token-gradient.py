"""Finite witness: compute g_ideal and verify it via finite-difference perturbation."""

import math
from itertools import product


def softmax(logits):
    m = max(logits)
    es = [math.exp(l - m) for l in logits]
    Z = sum(es)
    return [e / Z for e in es]


def verifier(y):
    return int(sum(y) == 2)


def p_star(prefix, T, pi_at_state):
    if len(prefix) == T:
        return float(verifier(prefix))
    pi = pi_at_state(prefix)
    return sum(pi[a] * p_star(prefix + (a,), T, pi_at_state) for a in range(len(pi)))


def main():
    T = 3
    V = 2
    # Use uniform logits everywhere -> uniform policy
    base_logits = [0.0, 0.0]

    def pi_uniform(prefix):
        return softmax(base_logits)

    pi = pi_uniform(())

    # Compute g_ideal at the root state via formula (2).
    p_root = p_star((), T, pi_uniform)
    print(f"p_star(root) = {p_root:.4f}\n")
    g_ideal = []
    for a in range(V):
        p_after = p_star((a,), T, pi_uniform)
        g = pi[a] * (p_after - p_root)
        g_ideal.append(g)
        print(f"g_ideal(a={a}) = pi(a)*(p_after - p_now) "
              f"= {pi[a]:.3f} * ({p_after:.3f} - {p_root:.3f}) = {g:+.4f}")

    # Finite-difference check on logit 0.
    eps = 1e-4
    for a in range(V):
        perturbed = list(base_logits)
        perturbed[a] += eps

        def pi_perturbed(prefix, perturbed=perturbed):
            if len(prefix) == 0:
                return softmax(perturbed)
            return softmax(base_logits)

        p_plus = p_star((), T, pi_perturbed)
        fd = (p_plus - p_root) / eps
        print(f"  finite-diff dp/dell({a}) = {fd:+.4f}   "
              f"formula = {g_ideal[a]:+.4f}   "
              f"|gap| = {abs(fd - g_ideal[a]):.2e}")


if __name__ == "__main__":
    main()
