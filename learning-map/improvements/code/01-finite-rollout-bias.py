"""Finite witness: empirical O(1/M) bias of sign(p_hat - q_hat)."""

import random


def mc_estimate(p, M):
    return sum(1 for _ in range(M) if random.random() < p) / M


def main():
    random.seed(123)
    # Two states with small gap.
    p = 0.50
    q = 0.55   # true gap = +0.05 (small)
    true_sign = +1 if q > p else -1
    N_trials = 4000
    print(f"True p={p}, q={q}  =>  true sign(q-p) = {true_sign}")
    print()
    print(f"{'M':>5} | {'P[sign correct]':>15} | {'1/M':>10}")
    print("-" * 40)
    for M in (4, 8, 16, 32, 64, 128, 256):
        correct = 0
        for _ in range(N_trials):
            p_hat = mc_estimate(p, M)
            q_hat = mc_estimate(q, M)
            est = +1 if q_hat > p_hat else (-1 if q_hat < p_hat else 0)
            if est == true_sign:
                correct += 1
        frac = correct / N_trials
        print(f"{M:>5} | {frac:>15.3f} | {1.0/M:>10.4f}")
    print()
    print("As M grows, P[correct sign] -> 1; the gap to 1 decays roughly like 1/sqrt(M)")
    print("for small true gap (Hoeffding regime).")


if __name__ == "__main__":
    main()
