"""Soft alignment gate. Exposes measure(alpha) for use from the tour notebook."""

import math
import random


def sigma(x):
    if x >= 0:
        e = math.exp(-x)
        return 1.0 / (1.0 + e)
    e = math.exp(x)
    return e / (1.0 + e)


def synthetic_alignment(N=512, seed=0):
    rng = random.Random(seed)
    # Mix of failing (mean +0.55) and succeeding (mean +0.02) tokens.
    aligns = []
    for i in range(N):
        if i < N // 2:
            aligns.append(max(-1.0, min(1.0, rng.gauss(0.55, 0.4))))
        else:
            aligns.append(max(-1.0, min(1.0, rng.gauss(0.02, 0.5))))
    return aligns


def measure(alpha=4.0, N=512, seed=0):
    """Return a small dict of stats for a given gate sharpness."""
    aligns = synthetic_alignment(N=N, seed=seed)
    gates = [sigma(alpha * a) for a in aligns]
    mean_gate = sum(gates) / N
    var_gate = sum((g - mean_gate) ** 2 for g in gates) / N
    # Gradient-norm reduction: assume vanilla per-token loss norm = 1 for all t.
    vanilla_norm = math.sqrt(N)
    soft_norm = math.sqrt(sum(g * g for g in gates))
    reduction = 1.0 - soft_norm / vanilla_norm
    # Fraction of tokens with gate > 0.7 ("trusted").
    trusted_frac = sum(1 for g in gates if g > 0.7) / N
    return {
        "alpha": alpha,
        "N_tokens": N,
        "mean_gate": round(mean_gate, 4),
        "var_gate": round(var_gate, 4),
        "grad_norm_reduction": round(reduction, 4),
        "trusted_frac": round(trusted_frac, 4),
    }


def main():
    print("Sweep over gate sharpness alpha (synthetic per-token alignment):")
    print()
    print(f"{'alpha':>6} | {'mean_gate':>10} | {'var_gate':>9} | "
          f"{'grad_norm_red':>14} | {'trusted_frac':>13}")
    print("-" * 65)
    for alpha in (0.0, 1.0, 2.0, 4.0, 8.0, 16.0):
        d = measure(alpha=alpha)
        print(f"{d['alpha']:>6.1f} | {d['mean_gate']:>10.4f} | {d['var_gate']:>9.4f} | "
              f"{d['grad_norm_reduction']:>14.4f} | {d['trusted_frac']:>13.4f}")
    print()
    print("alpha = 0 -> uniform gate (1/2); alpha -> inf -> hard binary mask.")


if __name__ == "__main__":
    main()
