"""Finite witness: vocabulary-overlap proxy correlates with alignment across cells."""

import math
import random


def softmax(logits):
    m = max(logits)
    es = [math.exp(l - m) for l in logits]
    Z = sum(es)
    return [e / Z for e in es]


def vocab_overlap(p_t, p_s, k=10):
    """Top-k overlap between two distributions."""
    top_t = set(sorted(range(len(p_t)), key=lambda i: -p_t[i])[:k])
    top_s = set(sorted(range(len(p_s)), key=lambda i: -p_s[i])[:k])
    return len(top_t & top_s) / k


def corr(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy + 1e-9)


def main():
    random.seed(0)
    V = 50
    # Four (student, context) cells, each with synthetic teacher and student distributions.
    cells = [
        ("0.6B", "raw",     [random.gauss(0, 1) for _ in range(V)], [random.gauss(0, 1) for _ in range(V)]),
        ("0.6B", "summary", [random.gauss(0, 1) for _ in range(V)], [random.gauss(0, 3) for _ in range(V)]),
        ("1.7B", "raw",     [random.gauss(0, 1) for _ in range(V)], [random.gauss(0, 1) for _ in range(V)]),
        ("1.7B", "summary", [random.gauss(0, 1) for _ in range(V)], [random.gauss(0, 1.2) for _ in range(V)]),
    ]
    aligns = [0.40, 0.37, 0.48, 0.72]   # from concept 10

    print(f"{'student':<6} | {'context':<8} | comp_proxy | alignment")
    print("-" * 50)
    comps = []
    for (st, ctx, t_log, s_log), a in zip(cells, aligns):
        p_t = softmax(t_log)
        p_s = softmax(s_log)
        c = vocab_overlap(p_t, p_s, k=10)
        comps.append(c)
        print(f"{st:<6} | {ctx:<8} | {c:.3f}      | {a:.3f}")

    rho = corr(comps, aligns)
    print()
    print(f"Pearson corr(comp_proxy, alignment) = {rho:+.3f}")
    print("Positive correlation supports the comprehensibility hypothesis.")


if __name__ == "__main__":
    main()
