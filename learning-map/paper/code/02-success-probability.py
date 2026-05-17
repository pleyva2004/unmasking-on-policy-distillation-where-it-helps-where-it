"""Finite witness: compute p_star(s_t) exactly on the toy MDP via dynamic programming."""

from itertools import product


def verifier(y):
    return int(sum(y) == 2)


def p_star(prefix, T, pi):
    if len(prefix) == T:
        return float(verifier(prefix))
    return sum(pi[a] * p_star(prefix + (a,), T, pi) for a in range(len(pi)))


def main():
    T = 3
    pi = [0.5, 0.5]
    print(f"Toy MDP: vocab=[0,1], T={T}, verifier=(sum==2), policy uniform")
    print()
    print(f"Root: p_star(()) = {p_star((), T, pi):.4f}")
    for t in range(T):
        for prefix in product([0, 1], repeat=t):
            v = p_star(prefix, T, pi)
            print(f"  p_star({prefix}) = {v:.4f}")
    print()
    print("Bellman check (root):")
    root_val = p_star((), T, pi)
    via_recursion = sum(pi[a] * p_star((a,), T, pi) for a in range(2))
    print(f"  direct     = {root_val:.4f}")
    print(f"  recursive  = {via_recursion:.4f}")
    print(f"  |gap| = {abs(root_val - via_recursion):.2e}")


if __name__ == "__main__":
    main()
