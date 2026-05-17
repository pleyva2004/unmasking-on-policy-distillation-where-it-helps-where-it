"""Finite witness: Spearman rank correlation between probe and held-out task rankings."""

import random


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0] * len(v)
        for rank, idx in enumerate(order):
            r[idx] = rank
        return r
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    d2 = sum((a - b) ** 2 for a, b in zip(rx, ry))
    return 1.0 - 6.0 * d2 / (n * (n * n - 1))


def main():
    random.seed(8)
    C, T = 8, 60  # 8 configurations, 60 tasks
    # Synthetic A with mostly-additive structure plus a small idiosyncratic term.
    u = [random.gauss(0, 1) for _ in range(C)]   # configuration baseline
    v = [random.gauss(0, 0.5) for _ in range(T)]  # task baseline
    eps = [[random.gauss(0, 0.3) for _ in range(T)] for _ in range(C)]
    A = [[u[c] + v[t] + eps[c][t] for t in range(T)] for c in range(C)]

    held_out = T - 1
    print(f"Configurations C={C}, tasks T={T}, held-out task = {held_out}")
    print(f"{'|S|':>4} | {'mean Spearman':>13} | {'std':>8}")
    print("-" * 35)
    for S_size in (1, 3, 5, 10, 20, 40):
        taus = []
        for trial in range(30):
            probe = random.sample([t for t in range(T) if t != held_out], S_size)
            r_probe = [sum(A[c][t] for t in probe) / S_size for c in range(C)]
            r_target = [A[c][held_out] for c in range(C)]
            taus.append(spearman(r_probe, r_target))
        mean = sum(taus) / len(taus)
        std = (sum((x - mean) ** 2 for x in taus) / len(taus)) ** 0.5
        print(f"{S_size:>4} | {mean:>13.3f} | {std:>8.3f}")
    print()
    print("Rank correlation grows with |S|; even small probes transfer when A is near-additive.")


if __name__ == "__main__":
    main()
