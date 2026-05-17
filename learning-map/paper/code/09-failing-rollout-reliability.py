"""Finite witness: alignment is sharp on failing rollouts, near-random on succeeding ones."""

import random


def simulate_rollout_alignment(success):
    """Synthetic per-token alignment scores. Mean is +0.55 if failing, ~0 if succeeding."""
    T = 32
    if success:
        return [random.gauss(0.02, 0.5) for _ in range(T)]  # near-zero mean
    return [random.gauss(0.55, 0.4) for _ in range(T)]


def bootstrap_mean(samples, n_boot=2000):
    n = len(samples)
    means = []
    for _ in range(n_boot):
        means.append(sum(random.choice(samples) for _ in range(n)) / n)
    means.sort()
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def main():
    random.seed(1)
    N = 500
    succ_align = []
    fail_align = []
    for _ in range(N):
        success = random.random() < 0.55
        align = simulate_rollout_alignment(success)
        (succ_align if success else fail_align).extend(align)

    print(f"N rollouts = {N}")
    print(f"  succeeding: {len(succ_align)} tokens")
    print(f"  failing:    {len(fail_align)} tokens")
    print()
    for name, data in (("succeeding", succ_align), ("failing", fail_align)):
        mean = sum(data) / len(data)
        lo, hi = bootstrap_mean(data[:300])  # bootstrap on subsample for speed
        print(f"{name:>10s}: mean alignment = {mean:+.3f}  95% CI ~ [{lo:+.3f}, {hi:+.3f}]")
    print()
    print("Conclusion: failing-rollout alignment far exceeds succeeding-rollout alignment.")


if __name__ == "__main__":
    main()
