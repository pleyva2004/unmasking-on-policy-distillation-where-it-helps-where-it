"""Finite witness: enumerate the 8 (teacher, context, pairing) cells."""

from itertools import product


def synthetic_alignment(teacher, context, pairing):
    """Plausible synthetic alignment for illustration only."""
    base = 0.55
    if teacher == "external_32B":
        base += 0.05
    if context == "summary":
        base += 0.07
    if pairing == "1C1W":
        base += 0.02
    return round(base, 3)


def main():
    teachers = ["self", "external_32B"]
    contexts = ["raw_trace", "summary"]
    pairings = ["1C0W", "1C1W"]

    cells = list(product(teachers, contexts, pairings))
    print(f"Total cells: {len(cells)}")
    print()
    header = f"{'cell':<3} | {'teacher':<14} | {'context':<10} | {'pairing':<6} | align"
    print(header)
    print("-" * len(header))
    for i, (t, c, p) in enumerate(cells):
        a = synthetic_alignment(t, c, p)
        print(f"{i:<3} | {t:<14} | {c:<10} | {p:<6} | {a:.3f}")


if __name__ == "__main__":
    main()
