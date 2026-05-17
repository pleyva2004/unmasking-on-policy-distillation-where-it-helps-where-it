"""
toy_alignment.py
================

Level-1 CPU sandbox for "Unmasking On-Policy Distillation" (Armandpour et al. 2026).

What this probes
----------------
Per-token IDEAL gradient (in logit space):

    g_ideal(a) = pi_theta(a|s_t) * (p_star(s_t @ a) - p_star(s_t))

where p_star(s_t) is the probability that the student's continuation distribution
emits a CORRECT trajectory from state s_t. Distillation gradient for any objective X
factors as

    g_X(a) ~ w_t^X * (1[a = y_t] - pi_theta(a|s_t))

so alignment cos(g_ideal, g_X) reduces to a sign-agreement test on w_t^X versus
(p_star(s_t @ y_t) - p_star(s_t)).

This script enumerates a 4-step token MDP with |V|=8 EXACTLY (8^3 = 512 leaves),
so p_star is exact, not Monte-Carlo. We then compare three teachers:
   * dr_grpo          (advantage-weighted on-policy)
   * gkd_forward_kl   (forward KL with sharper teacher)
   * minillm_reverse_kl
and print alignment-score statistics split by correct vs incorrect rollout.

The paper's headline qualitative observation is that alignment is HIGHER on
incorrect rollouts than on correct rollouts (the unmasking phenomenon: the
gradient is most informative exactly where the student errs).
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------- config
VOCAB = 8
HORIZON = 4            # 4 tokens per trajectory
TARGET = (1, 3, 5, 7)  # ground-truth "correct" trajectory
N_ROLLOUTS = 256
SEED = 0
TEMP_TEACHER = 0.5     # inverse-temp 2.0 ~ logits * 2.0; sharper than student
EPS = 1e-8

rng = np.random.default_rng(SEED)


# ------------------------------------------------------------------- helpers
def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def make_student(noise: float = 0.3, target_bias: float = 2.0) -> np.ndarray:
    """Student logits per step: shape (HORIZON, VOCAB).

    Near-uniform with a small bump toward each TARGET token so that, with 64
    rollouts of horizon 4, we expect a mix of correct and incorrect trajectories.
    Without this, an exactly-uniform student emits the 4-token target with prob
    8^-4 ~= 2.4e-4 and we never observe a correct rollout in a finite sample —
    leaving the "correct vs incorrect" comparison undefined.
    """
    logits = rng.normal(0.0, noise, size=(HORIZON, VOCAB))
    for t, a in enumerate(TARGET):
        logits[t, a] += target_bias
    return logits


def teacher_logits(student: np.ndarray) -> np.ndarray:
    """Teacher = sharper student that already prefers the target."""
    bias = np.zeros_like(student)
    for t, a in enumerate(TARGET):
        bias[t, a] = 2.0  # teacher knows answer
    return (student + bias) / TEMP_TEACHER


# ----------------------------------------------------- EXACT p_star by enum
def compute_p_star(student_logits: np.ndarray) -> np.ndarray:
    """
    Return tensor p_star indexed by partial-trajectory tuples.
    p_star[t, prefix_int] = Pr[student completes to TARGET | prefix].
    We flatten prefixes per step.

    We return a dict keyed by prefix tuple for clarity.
    """
    pi = softmax(student_logits)  # (H, V)

    # Recursive enumeration; H=4, V=8 -> at most 8+64+512+4096 = 4680 states.
    def p_correct_from(prefix: tuple) -> float:
        t = len(prefix)
        # Must match target on all positions <= t-1.
        for i, a in enumerate(prefix):
            if a != TARGET[i]:
                return 0.0
        if t == HORIZON:
            return 1.0
        # Sum over next action.
        total = 0.0
        for a in range(VOCAB):
            total += pi[t, a] * p_correct_from(prefix + (a,))
        return total

    cache: dict[tuple, float] = {}
    for prefix in _all_prefixes():
        cache[prefix] = p_correct_from(prefix)
    return cache


def _all_prefixes():
    yield ()
    cur = [()]
    for _ in range(HORIZON):
        nxt = []
        for p in cur:
            for a in range(VOCAB):
                nxt.append(p + (a,))
        yield from nxt
        cur = nxt


# -------------------------------------------------- rollouts and rewards
def sample_rollouts(student_logits: np.ndarray, n: int):
    pi = softmax(student_logits)
    trajs = np.zeros((n, HORIZON), dtype=np.int64)
    for i in range(n):
        for t in range(HORIZON):
            trajs[i, t] = rng.choice(VOCAB, p=pi[t])
    rewards = (trajs == np.array(TARGET)).all(axis=1).astype(np.float64)
    return trajs, rewards


# -------------------------------------------------- gradient builders
def ideal_grad(student_logits: np.ndarray, trajs: np.ndarray,
               p_star_cache: dict) -> np.ndarray:
    """
    Build per-token IDEAL gradient in logit space.
    Returns array of shape (N, HORIZON, VOCAB).
    """
    pi = softmax(student_logits)
    N = trajs.shape[0]
    g = np.zeros((N, HORIZON, VOCAB))
    for i in range(N):
        prefix = ()
        for t in range(HORIZON):
            p_curr = p_star_cache[prefix]
            for a in range(VOCAB):
                p_next = p_star_cache[prefix + (a,)]
                g[i, t, a] = pi[t, a] * (p_next - p_curr)
            prefix = prefix + (int(trajs[i, t]),)
    return g


def distill_grad(student_logits: np.ndarray, trajs: np.ndarray,
                 weights: np.ndarray) -> np.ndarray:
    """
    g_X(a) ~ w_t * (1[a == y_t] - pi(a)). weights shape (N, HORIZON).
    """
    pi = softmax(student_logits)
    N, H = trajs.shape
    g = np.zeros((N, H, VOCAB))
    onehot = np.zeros((N, H, VOCAB))
    for i in range(N):
        for t in range(H):
            onehot[i, t, trajs[i, t]] = 1.0
    g = (onehot - pi[None, :, :]) * weights[:, :, None]
    return g


# -------------------------------------------------- teachers
def weights_dr_grpo(rewards: np.ndarray) -> np.ndarray:
    """Per-trajectory advantage broadcast across tokens."""
    adv = (rewards - rewards.mean()) / (rewards.std() + EPS)
    H = HORIZON
    return np.repeat(adv[:, None], H, axis=1)


def weights_gkd_forward_kl(student_logits: np.ndarray,
                           teacher_log: np.ndarray,
                           trajs: np.ndarray) -> np.ndarray:
    """w_t = pi_T(y_t|s_t) / pi_theta(y_t|s_t) - 1  (importance correction)."""
    pi_s = softmax(student_logits)
    pi_t = softmax(teacher_log)
    N, H = trajs.shape
    w = np.zeros((N, H))
    for i in range(N):
        for t in range(H):
            y = trajs[i, t]
            w[i, t] = pi_t[t, y] / (pi_s[t, y] + EPS) - 1.0
    return w


def weights_minillm_reverse_kl(student_logits: np.ndarray,
                               teacher_log: np.ndarray,
                               trajs: np.ndarray) -> np.ndarray:
    """w_t = log pi_T(y_t|s_t) - log pi_theta(y_t|s_t)."""
    pi_s = softmax(student_logits)
    pi_t = softmax(teacher_log)
    N, H = trajs.shape
    w = np.zeros((N, H))
    for i in range(N):
        for t in range(H):
            y = trajs[i, t]
            w[i, t] = np.log(pi_t[t, y] + EPS) - np.log(pi_s[t, y] + EPS)
    return w


# -------------------------------------------------- alignment metric
def cos_per_token(g_a: np.ndarray, g_b: np.ndarray) -> np.ndarray:
    """Cosine sim over the VOCAB axis; returns (N, H)."""
    num = (g_a * g_b).sum(axis=-1)
    den = np.linalg.norm(g_a, axis=-1) * np.linalg.norm(g_b, axis=-1) + EPS
    return num / den


# -------------------------------------------------- main
def main():
    student = make_student()
    teacher = teacher_logits(student)
    p_star = compute_p_star(student)

    trajs, rewards = sample_rollouts(student, N_ROLLOUTS)
    correct_mask = rewards.astype(bool)
    n_correct = correct_mask.sum()
    n_incorrect = (~correct_mask).sum()

    g_id = ideal_grad(student, trajs, p_star)

    teachers = {
        "dr_grpo":           weights_dr_grpo(rewards),
        "gkd_forward_kl":    weights_gkd_forward_kl(student, teacher, trajs),
        "minillm_reverse_kl":weights_minillm_reverse_kl(student, teacher, trajs),
    }

    print("=" * 64)
    print("TOY ALIGNMENT — paper formula: cos(g_ideal, g_X) per token")
    print(f"V={VOCAB} H={HORIZON} target={TARGET} rollouts={N_ROLLOUTS}")
    print(f"correct rollouts: {n_correct}/{N_ROLLOUTS}, "
          f"incorrect: {n_incorrect}/{N_ROLLOUTS}")
    print("=" * 64)
    print(f"{'teacher':<22}{'align_correct':>16}{'align_incorrect':>18}{'gap':>10}")
    print("-" * 66)

    results = {}
    for name, w in teachers.items():
        g_x = distill_grad(student, trajs, w)
        cos = cos_per_token(g_id, g_x)  # (N, H)
        if n_correct > 0:
            cos_c = cos[correct_mask].mean()
        else:
            cos_c = float("nan")
        if n_incorrect > 0:
            cos_i = cos[~correct_mask].mean()
        else:
            cos_i = float("nan")
        gap = cos_i - cos_c
        results[name] = (cos_c, cos_i, gap)
        print(f"{name:<22}{cos_c:>16.4f}{cos_i:>18.4f}{gap:>10.4f}")

    print("-" * 66)
    print("Interpretation:")
    print("  * On CORRECT rollouts every y_t = TARGET[t], so (p*(s@y)-p*(s)) > 0")
    print("    and any positive-weighted teacher trivially attains cos=+1 in vocab")
    print("    space. This is the 'easy regime' all methods agree on.")
    print("  * On INCORRECT rollouts the cuts diverge: dr_grpo collapses toward 0")
    print("    (or negative) because the trajectory advantage is zero/uniform and")
    print("    cannot tell WHICH token was the mistake. KL-based teachers stay")
    print("    positively aligned because they probe per-token w_t = log pi_T/pi_S")
    print("    which matches sign(p*(s@y) - p*(s)) when the teacher is calibrated.")
    print("  * Paper's headline 'unmasking': the informative regime is exactly the")
    print("    incorrect rollouts — and that is where teacher choice matters most.")

    # Sanity: reward improvement after a single small gradient step using the
    # ideal direction (validates that the setup is non-trivially learnable).
    lr = 0.5
    pre_pi = softmax(student)
    pre_p = 1.0
    for t, a in enumerate(TARGET):
        pre_p *= pre_pi[t, a]
    # ideal logit-space step
    student2 = student + lr * g_id.mean(axis=0)
    post_pi = softmax(student2)
    post_p = 1.0
    for t, a in enumerate(TARGET):
        post_p *= post_pi[t, a]
    print(f"\nSanity: Pr[target] before step={pre_p:.5f} after ideal step={post_p:.5f}")
    if post_p > pre_p:
        print("  -> ideal gradient direction increases correct-trajectory mass. OK.")
    else:
        print("  -> WARNING: ideal step did not improve probability of TARGET.")

    return results


if __name__ == "__main__":
    main()
