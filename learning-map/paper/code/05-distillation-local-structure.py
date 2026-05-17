"""Finite witness: show that Dr. GRPO, GKD, and MiniLLM share local form w_t * d_t."""

import math
import random


def softmax(logits):
    m = max(logits)
    es = [math.exp(l - m) for l in logits]
    Z = sum(es)
    return [e / Z for e in es]


def main():
    random.seed(3)
    V = 4
    student = softmax([0.0, 0.0, 0.0, 0.0])    # uniform
    teacher = softmax([0.0, 0.0, 3.0, 0.0])    # peaks on token 2

    y_t = random.choices(range(V), weights=student)[0]
    A_hat = 0.7  # pretend reward advantage at this token

    # Shared direction d(a) = 1[a == y_t] - pi(a)
    d = [(1.0 if a == y_t else 0.0) - student[a] for a in range(V)]

    # Per-objective weights
    w_drgrpo = A_hat
    w_gkd = teacher[y_t] / student[y_t]
    w_minillm = math.log(teacher[y_t]) - math.log(student[y_t])

    print(f"Vocab={V}  student=uniform  teacher peaks on 2")
    print(f"Sampled y_t = {y_t}")
    print(f"Shared direction d(a) = 1[a=y_t] - pi(a):")
    for a in range(V):
        print(f"  d({a}) = {d[a]:+.3f}")
    print()
    print("Per-objective scalar weight w_t:")
    print(f"  Dr.GRPO   w = A_hat                            = {w_drgrpo:+.4f}")
    print(f"  GKD       w = pi_T(y_t) / pi_s(y_t)            = {w_gkd:+.4f}")
    print(f"  MiniLLM   w = log pi_T(y_t) - log pi_s(y_t)    = {w_minillm:+.4f}")
    print()
    print("Resulting per-token gradient g(a) = w_t * d(a):")
    for name, w in (("Dr.GRPO", w_drgrpo), ("GKD", w_gkd), ("MiniLLM", w_minillm)):
        g = [w * x for x in d]
        print(f"  {name:8s}: {[f'{x:+.3f}' for x in g]}")


if __name__ == "__main__":
    main()
