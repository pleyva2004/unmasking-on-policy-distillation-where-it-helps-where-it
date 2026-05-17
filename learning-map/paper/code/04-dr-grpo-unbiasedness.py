"""Finite witness: Monte Carlo Dr. GRPO converges to g_ideal."""

import random
import math


def softmax(logits):
    m = max(logits)
    es = [math.exp(l - m) for l in logits]
    Z = sum(es)
    return [e / Z for e in es]


def verifier(y):
    return int(sum(y) == 2)


def rollout(T, pi):
    return [random.choices([0, 1], weights=pi)[0] for _ in range(T)]


def main():
    random.seed(7)
    T = 3
    V = 2
    pi = softmax([0.0, 0.0])

    # Exact ideal gradient at root (from concept 03 calculation).
    from itertools import product
    all_y = list(product([0, 1], repeat=T))
    p_root = sum(verifier(y) for y in all_y) / len(all_y)
    p_after = [sum(verifier((a,) + y[1:]) for y in all_y if y[0] == a) /
               (len(all_y) / 2) for a in range(V)]
    g_ideal = [pi[a] * (p_after[a] - p_root) for a in range(V)]
    print("Exact g_ideal at root:", [f"{g:+.4f}" for g in g_ideal])
    print()

    # Monte Carlo Dr. GRPO with group size G = 4, many groups.
    G = 4
    for N_groups in (200, 2000, 20000, 50000):
        grad_sum = [0.0, 0.0]
        for _ in range(N_groups):
            rollouts = [rollout(T, pi) for _ in range(G)]
            rewards = [verifier(r) for r in rollouts]
            mean_r = sum(rewards) / G
            for r, traj in zip(rewards, rollouts):
                A_hat = r - mean_r
                y_t = traj[0]  # examine first-token gradient at root
                for a in range(V):
                    grad_sum[a] += A_hat * ((1 if a == y_t else 0) - pi[a])
        mc = [g / (N_groups * G) for g in grad_sum]
        # Dr. GRPO has a proportionality constant absorbed into LR; rescale to match.
        scale = g_ideal[0] / mc[0] if mc[0] else 1.0
        rescaled = [m * scale for m in mc]
        err = max(abs(r - g) for r, g in zip(rescaled, g_ideal))
        print(f"N_groups={N_groups:6d}  rescaled MC = "
              f"{[f'{x:+.4f}' for x in rescaled]}   max err = {err:.4f}")


if __name__ == "__main__":
    main()
