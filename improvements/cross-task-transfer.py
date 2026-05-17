"""
cross-task-transfer.py
======================

Stage 6 prototype for "Unmasking On-Policy Distillation" (Armandpour et al. 2026).

Question: does the alignment-score ranking of teacher variants transfer across
tasks? If yes, the alignment score becomes a portable probe; if not, the
configuration grid must be re-run per task.

This script:
  * Sets up THREE synthetic "tasks" by choosing three different correct
    target trajectories in the same 4-step token MDP from Stage 4.
  * For each task, fits the per-token alignment score for THREE teacher
    variants {sharp_teacher, blurry_teacher, contrastive_teacher}.
  * Computes within-task Pearson correlation of teacher-rank vectors
    (split-half of the same task) and cross-task Pearson correlation
    (one task's ranks vs. the other tasks' ranks).
  * Returns measure() with {within_task_corr, cross_task_corr, transfer_gap}.

Only numpy is required.
"""

from __future__ import annotations

import numpy as np

# ----------------------------------------------------------- config
VOCAB   = 8
HORIZON = 4
SEED    = 0
N_ROLLOUTS = 64

# Three "tasks" = three different correct-answer targets.
TASKS = [
    (1, 3, 5, 7),
    (0, 2, 4, 6),
    (2, 5, 1, 4),
]

# Three teacher variants -- different inductive biases.
# Each is parameterized by (sharpness, contrastive_strength, comprehensibility).
TEACHERS = ["sharp_teacher", "blurry_teacher", "contrastive_teacher"]

rng = np.random.default_rng(SEED)


# --------------------------------------------------------- helpers
def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def make_student(target: tuple) -> np.ndarray:
    logits = rng.normal(0.0, 0.3, size=(HORIZON, VOCAB))
    for t, a in enumerate(target):
        logits[t, a] += 1.5
    return logits


def make_teacher(student: np.ndarray, target: tuple, variant: str) -> np.ndarray:
    """Three variants with structurally different per-token biases."""
    bias = np.zeros_like(student)
    if variant == "sharp_teacher":
        for t, a in enumerate(target):
            bias[t, a] = 2.5
        return (student + bias) / 0.5  # sharper
    elif variant == "blurry_teacher":
        for t, a in enumerate(target):
            bias[t, a] = 1.2
        return (student + bias) / 1.5  # blunter
    elif variant == "contrastive_teacher":
        # Spike the correct token AND down-weight one wrong one.
        for t, a in enumerate(target):
            bias[t, a] = 2.0
            wrong = (a + 1) % VOCAB
            bias[t, wrong] = -1.5
        return (student + bias) / 0.7
    else:
        raise ValueError(variant)


def compute_p_star_exact(student: np.ndarray, target: tuple) -> dict:
    pi = softmax(student)
    cache = {}

    def p_at(prefix: tuple) -> float:
        if prefix in cache:
            return cache[prefix]
        t = len(prefix)
        if t == HORIZON:
            v = 1.0 if prefix == target else 0.0
        else:
            v = 0.0
            for a in range(VOCAB):
                v += pi[t, a] * p_at(prefix + (a,))
        cache[prefix] = v
        return v

    p_at(())
    return cache


def sample_rollouts(student: np.ndarray, n: int, target: tuple) -> tuple:
    pi = softmax(student)
    trajs = np.zeros((n, HORIZON), dtype=int)
    for i in range(n):
        for t in range(HORIZON):
            trajs[i, t] = rng.choice(VOCAB, p=pi[t])
    rewards = np.array([1 if tuple(tr) == target else 0 for tr in trajs])
    return trajs, rewards


# -------------------------------------------------- alignment computation
def ideal_grad_per_token(student: np.ndarray, trajs: np.ndarray,
                         p_star_cache: dict) -> np.ndarray:
    pi = softmax(student)
    N, H = trajs.shape
    g = np.zeros((N, H, VOCAB))
    for i in range(N):
        prefix = ()
        for t in range(H):
            for a in range(VOCAB):
                ps_next = p_star_cache[prefix + (a,)]
                ps_here = p_star_cache[prefix]
                g[i, t, a] = pi[t, a] * (ps_next - ps_here)
            prefix = prefix + (int(trajs[i, t]),)
    return g


def opsd_grad_per_token(student: np.ndarray, trajs: np.ndarray,
                        teacher: np.ndarray) -> np.ndarray:
    pi  = softmax(student)
    piT = softmax(teacher)
    N, H = trajs.shape
    g = np.zeros((N, H, VOCAB))
    for i in range(N):
        for t in range(H):
            y = int(trajs[i, t])
            w = piT[t, y]
            for a in range(VOCAB):
                indicator = 1.0 if a == y else 0.0
                g[i, t, a] = w * (indicator - pi[t, a])
    return g


def alignment_score(g_ideal: np.ndarray, g_x: np.ndarray) -> np.ndarray:
    num = (g_ideal * g_x).sum(axis=-1)
    den = (np.linalg.norm(g_ideal, axis=-1) * np.linalg.norm(g_x, axis=-1)) + 1e-12
    return num / den


def teacher_alignment_summary(student: np.ndarray, target: tuple,
                              variant: str, rollouts: tuple) -> float:
    """Mean alignment score for the (student, target, teacher) combination
    over a fixed rollout set."""
    trajs, _ = rollouts
    p_star = compute_p_star_exact(student, target)
    teacher = make_teacher(student, target, variant)
    g_id = ideal_grad_per_token(student, trajs, p_star)
    g_x  = opsd_grad_per_token(student, trajs, teacher)
    align = alignment_score(g_id, g_x)
    return float(align.mean())


# ----------------------------------------------------------- correlation
def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


# ----------------------------------------------------------- public API
def measure() -> dict:
    """For each task, score each teacher; then compute within vs cross task correlation."""
    global rng
    rng = np.random.default_rng(SEED)

    # For each task: split the rollout set in two halves; teacher-score on each.
    # within_task_corr = correlation of the two half-scores per task.
    # cross_task_corr = correlation of (task A score vector) vs (task B score vector).
    half_scores = {tname: {} for tname in range(len(TASKS))}  # task_id -> {half_id: [scores]}

    for ti, target in enumerate(TASKS):
        student = make_student(target)
        trajs, rewards = sample_rollouts(student, N_ROLLOUTS, target)
        # Split in two halves
        split = N_ROLLOUTS // 2
        rolls_a = (trajs[:split], rewards[:split])
        rolls_b = (trajs[split:], rewards[split:])
        scores_a, scores_b = [], []
        for variant in TEACHERS:
            scores_a.append(teacher_alignment_summary(student, target, variant, rolls_a))
            scores_b.append(teacher_alignment_summary(student, target, variant, rolls_b))
        half_scores[ti]["a"] = np.array(scores_a)
        half_scores[ti]["b"] = np.array(scores_b)

    # Within-task: mean over tasks of corr(half_a, half_b).
    within_vals = []
    for ti in range(len(TASKS)):
        within_vals.append(pearson(half_scores[ti]["a"], half_scores[ti]["b"]))
    within_task_corr = float(np.mean(within_vals))

    # Cross-task: for each ordered pair (i, j), corr(scores_i_full, scores_j_full),
    # where the full per-task score is the mean of halves.
    full_scores = {ti: 0.5 * (half_scores[ti]["a"] + half_scores[ti]["b"])
                   for ti in range(len(TASKS))}
    cross_vals = []
    for i in range(len(TASKS)):
        for j in range(len(TASKS)):
            if i == j:
                continue
            cross_vals.append(pearson(full_scores[i], full_scores[j]))
    cross_task_corr = float(np.mean(cross_vals))
    transfer_gap = float(within_task_corr - cross_task_corr)

    return {
        "within_task_corr": within_task_corr,
        "cross_task_corr":  cross_task_corr,
        "transfer_gap":     transfer_gap,
        "n_tasks":          len(TASKS),
        "n_teachers":       len(TEACHERS),
        "seed":             SEED,
    }


def main():
    out = measure()
    print("=" * 64)
    print("STAGE-6 PROTOTYPE: cross-task transfer of alignment ranking")
    print("=" * 64)
    for k, v in out.items():
        print(f"  {k:20s} = {v}")
    print("-" * 64)
    print("Interpretation:")
    print("  within_task_corr ~ 1.0: alignment is a stable per-task probe.")
    print("  cross_task_corr  ~ 1.0: ranking transfers across tasks.")
    print("  transfer_gap     ~ 0  : the probe is portable.")
    print("  large transfer_gap   : the config grid must be re-run per task.")


if __name__ == "__main__":
    main()
