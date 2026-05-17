"""Finite witness: per-task argmax over configurations differs."""


def main():
    # 4 configurations x 4 tasks alignment matrix (synthetic but matches paper qualitatively).
    configs = ["self+raw+1C0W", "self+summary+1C1W", "ext32B+raw+1C1W", "ext32B+summary+1C0W"]
    tasks = ["BoolQ", "MMLU", "GSM8K-hard", "Olympiad-math"]
    align = [
        # BoolQ, MMLU,  hard,  olympiad
        [0.62, 0.55, 0.30, 0.18],
        [0.59, 0.58, 0.45, 0.32],
        [0.72, 0.65, 0.40, 0.22],
        [0.45, 0.50, 0.58, 0.60],
    ]
    print(f"{'configuration':<24}", end="")
    for t in tasks:
        print(f"{t:>14}", end="")
    print()
    for cfg, row in zip(configs, align):
        print(f"{cfg:<24}", end="")
        for v in row:
            print(f"{v:>14.3f}", end="")
        print()
    print()
    print("Per-task winning configuration:")
    for j, task in enumerate(tasks):
        best_i = max(range(len(configs)), key=lambda i: align[i][j])
        print(f"  {task:<15s} -> {configs[best_i]}  ({align[best_i][j]:.3f})")
    print()
    print("Winners differ across tasks => no single configuration is universally best.")


if __name__ == "__main__":
    main()
