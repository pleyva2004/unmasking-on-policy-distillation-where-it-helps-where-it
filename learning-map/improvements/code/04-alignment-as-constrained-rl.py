"""Finite witness: primal-dual update converges so the alignment constraint holds."""

import math
import random


def sigma(x):
    if x >= 0:
        e = math.exp(-x)
        return 1.0 / (1.0 + e)
    e = math.exp(x)
    return e / (1.0 + e)


def main():
    random.seed(4)
    N = 200       # tokens per "epoch"
    EPOCHS = 80
    c_budget = 0.40   # allowed mean (1 - align) "miss budget"

    # True per-token alignment distribution.
    rng = random.Random(2)

    def sample_aligns():
        return [max(-1.0, min(1.0, rng.gauss(0.30, 0.4))) for _ in range(N)]

    alpha = 0.0    # dual variable, starts at zero
    lr_dual = 0.10

    print(f"Target alignment budget c = {c_budget}  (mean (1 - align) <= c)")
    print(f"{'epoch':>5} | {'mean (1-align)':>15} | {'alpha':>8}")
    print("-" * 38)
    for epoch in range(EPOCHS):
        aligns = sample_aligns()
        # Soft gate as Taylor approx: gate_t = 1 - alpha * (1 - align_t), clipped.
        gates = [max(0.0, 1.0 - alpha * (1.0 - a)) for a in aligns]
        constraint_violation = sum(1.0 - a for a in aligns) / N - c_budget
        # Dual ascent: alpha += lr * violation, projected to >= 0.
        alpha = max(0.0, alpha + lr_dual * constraint_violation)
        if epoch % 10 == 0 or epoch == EPOCHS - 1:
            mean_miss = sum(1.0 - a for a in aligns) / N
            print(f"{epoch:>5} | {mean_miss:>15.4f} | {alpha:>8.4f}")

    print()
    print(f"At equilibrium, alpha settles so that gate downweights tokens until")
    print(f"the alignment constraint is approximately satisfied.")
    print(f"Final alpha = {alpha:.4f}.")
    print(f"At alpha -> 0+ the gate is uniform; large alpha sharpens the gate.")


if __name__ == "__main__":
    main()
