"""Finite witness: alignment score = sign agreement between w_t and p_star gap."""

import math
import random


def softmax(logits):
    m = max(logits)
    es = [math.exp(l - m) for l in logits]
    Z = sum(es)
    return [e / Z for e in es]


def main():
    random.seed(11)
    V = 4
    N_tokens = 200

    counts = {"drgrpo": 0, "gkd": 0, "minillm": 0}
    nonzero = 0
    for _ in range(N_tokens):
        # Random student and teacher logits.
        s_log = [random.gauss(0, 1) for _ in range(V)]
        t_log = [random.gauss(0, 1.5) for _ in range(V)]
        student = softmax(s_log)
        teacher = softmax(t_log)
        y_t = random.choices(range(V), weights=student)[0]

        # Ground truth: per-token success-probability gap.
        p_now = random.uniform(0.0, 1.0)
        p_after = random.uniform(0.0, 1.0)
        gap = p_after - p_now
        if abs(gap) < 1e-6:
            continue
        nonzero += 1
        gap_sign = 1 if gap > 0 else -1

        # Pretend reward-based weight aligns to gap with noise.
        A_hat = gap + random.gauss(0, 0.3)
        w_drgrpo = A_hat
        w_gkd = teacher[y_t] / student[y_t] - 1.0  # centred
        w_minillm = math.log(teacher[y_t]) - math.log(student[y_t])

        for name, w in (("drgrpo", w_drgrpo), ("gkd", w_gkd), ("minillm", w_minillm)):
            ws = 1 if w > 0 else -1
            if ws == gap_sign:
                counts[name] += 1

    print(f"Tokens with non-zero gap: {nonzero} / {N_tokens}")
    print("Alignment (fraction of tokens with sign(w_t) == sign(gap)):")
    for name in ("drgrpo", "gkd", "minillm"):
        frac = counts[name] / nonzero
        print(f"  {name:8s}: {frac:.3f}")
    print()
    print("Sanity: Dr.GRPO should be highest because A_hat is a noisy copy of gap.")


if __name__ == "__main__":
    main()
