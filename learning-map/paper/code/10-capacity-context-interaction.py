"""Finite witness: recover the student x context interaction via OLS on synthetic data."""

import random


def main():
    random.seed(2)
    # Synthetic alignment scores per (student, context) cell, repeated.
    # Pattern: summary helps 1.7B, hurts 0.6B.
    cells = {
        ("0.6B", "raw"):     0.40,
        ("0.6B", "summary"): 0.37,
        ("1.7B", "raw"):     0.48,
        ("1.7B", "summary"): 0.72,
    }
    REPS = 30
    rows = []
    for (st, ctx), mu in cells.items():
        for _ in range(REPS):
            y = mu + random.gauss(0, 0.05)
            rows.append((st, ctx, y))

    # OLS on the 2x2 design with interaction.
    # Encode: s = 1 if 1.7B else 0; c = 1 if summary else 0.
    X = []
    y = []
    for st, ctx, val in rows:
        s = 1.0 if st == "1.7B" else 0.0
        c = 1.0 if ctx == "summary" else 0.0
        X.append([1.0, s, c, s * c])
        y.append(val)

    # Normal-equation solve via plain-Python matrix ops.
    def mat_T(A):
        return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]

    def mat_mul(A, B):
        n, m, p = len(A), len(B), len(B[0])
        return [[sum(A[i][k] * B[k][j] for k in range(m)) for j in range(p)] for i in range(n)]

    def mat_inv(A):
        # 4x4 Gauss-Jordan
        n = len(A)
        M = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(A)]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(M[r][col]))
            M[col], M[piv] = M[piv], M[col]
            d = M[col][col]
            M[col] = [v / d for v in M[col]]
            for r in range(n):
                if r != col:
                    f = M[r][col]
                    M[r] = [a - f * b for a, b in zip(M[r], M[col])]
        return [row[n:] for row in M]

    XT = mat_T(X)
    XTX = mat_mul(XT, X)
    XTy = mat_mul(XT, [[v] for v in y])
    beta = mat_mul(mat_inv(XTX), XTy)

    names = ["intercept", "student(1.7B)", "context(summary)", "student x context"]
    print("OLS fit on synthetic 2x2 alignment data:")
    for n, b in zip(names, beta):
        print(f"  {n:<20s} = {b[0]:+.3f}")
    print()
    print("Interaction term ~+0.27 means summary helps 1.7B much more than 0.6B.")


if __name__ == "__main__":
    main()
