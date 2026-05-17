"""Finite witness: targeted-rollout schedule + per-depth variance histogram."""

import random
import math


def synthetic_completion_reward(anchor_depth, T=64, p_root=0.4):
    """Pretend p_star decreases linearly with depth, perturbed by random tokens."""
    p = p_root + (1.0 - p_root) * (anchor_depth / T) * 0.5
    return 1 if random.random() < p else 0


def estimate_anchor(depth, n_samples):
    rewards = [synthetic_completion_reward(depth) for _ in range(n_samples)]
    return sum(rewards) / n_samples


def main():
    random.seed(5)
    T = 64
    budget = 256  # total rollouts
    # Window sizes w_d = 2^(d-1)
    # Anchor counts a_d chosen so a_d * w_d roughly equal across decades.
    decades = []
    used = 0
    d = 0
    while True:
        w_d = 2 ** d
        a_d = max(1, 2 ** (4 - d))  # 16, 8, 4, 2, 1 at d=0..4
        if used + a_d * w_d > budget:
            break
        decades.append((d, a_d, w_d))
        used += a_d * w_d
        d += 1

    print(f"Total budget B = {budget}, T = {T}")
    print("Schedule (depth_decade, anchors, samples_per_anchor):")
    for d, a, w in decades:
        print(f"  decade {d}: {a} anchors x {w} samples = {a*w} rollouts")
    print(f"Total used: {used}")
    print()

    # Run several trials, measure variance of p_star at each decade.
    trials = 30
    per_decade_estimates = {d: [] for d, _, _ in decades}
    for _ in range(trials):
        for d, a_d, w_d in decades:
            depth = (d * T) // max(1, len(decades))
            anchor_vals = [estimate_anchor(depth, w_d) for _ in range(a_d)]
            per_decade_estimates[d].append(sum(anchor_vals) / a_d)

    print("Variance of p_hat_star across trials, per decade:")
    for d, _, _ in decades:
        vals = per_decade_estimates[d]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        bar = "#" * max(1, int(var * 200))
        print(f"  decade {d}: mean={mean:.3f} var={var:.4f}  {bar}")


if __name__ == "__main__":
    main()
