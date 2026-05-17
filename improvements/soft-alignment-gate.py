"""
soft-alignment-gate.py
======================

Stage 6 prototype for "Unmasking On-Policy Distillation" (Armandpour et al. 2026).

This script reimplements (minimally) the 4-step token MDP from Stage 4 and runs
three training loops on the same student initialisation:

  (i)   ungated OPSD            -- standard distillation gradient
  (ii)  hard-gated OPSD         -- apply update only when align_t > 0
                                   (SDAR-style threshold)
  (iii) soft-gated OPSD (alpha=2.0)
                                -- multiply per-token loss by sigmoid(alpha*align_t)
                                   (Stage 6 Section 2 proposal)

`measure()` returns the comparison dict. `main()` prints the dict plus a small
interpretation table.

Only numpy is required.
"""

from __future__ import annotations

import numpy as np

# -------------------------------------------------------------- config
VOCAB   = 8
HORIZON = 4
TARGET  = (1, 3, 5, 7)        # target trajectory = "correct answer"
SEED    = 0
TRAIN_STEPS = 50
N_ROLLOUTS  = 32
LR          = 0.10
ALPHA_SOFT  = 2.0

rng = np.random.default_rng(SEED)


# ------------------------------------------------------------ helpers
def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def make_student(noise: float = 0.3, target_bias: float = 1.5) -> np.ndarray:
    logits = rng.normal(0.0, noise, size=(HORIZON, VOCAB))
    for t, a in enumerate(TARGET):
        logits[t, a] += target_bias
    return logits


def make_teacher(student: np.ndarray, sharper: float = 0.5) -> np.ndarray:
    """Teacher knows the target and is sharper than the student."""
    bias = np.zeros_like(student)
    for t, a in enumerate(TARGET):
        bias[t, a] = 2.0
    return (student + bias) / sharper


def compute_p_star_exact(student: np.ndarray) -> dict:
    """Exact p_star at every reachable state of the MDP (small enough to enumerate)."""
    pi = softmax(student)  # (H, V)

    # p_star at terminal state (length H) is 1 if matches TARGET else 0.
    # Compute backwards.
    cache = {}

    def p_at(prefix: tuple) -> float:
        if prefix in cache:
            return cache[prefix]
        t = len(prefix)
        if t == HORIZON:
            v = 1.0 if prefix == TARGET else 0.0
        else:
            v = 0.0
            for a in range(VOCAB):
                v += pi[t, a] * p_at(prefix + (a,))
        cache[prefix] = v
        return v

    p_at(())
    return cache


def sample_rollouts(student: np.ndarray, n: int) -> tuple:
    pi = softmax(student)
    trajs = np.zeros((n, HORIZON), dtype=int)
    for i in range(n):
        for t in range(HORIZON):
            trajs[i, t] = rng.choice(VOCAB, p=pi[t])
    rewards = np.array([1 if tuple(tr) == TARGET else 0 for tr in trajs])
    return trajs, rewards


# --------------------------------------------------- gradients & alignment
def ideal_grad_per_token(student: np.ndarray, trajs: np.ndarray,
                         p_star_cache: dict) -> np.ndarray:
    """
    Per-token ideal logit-space gradient direction (sign vector over vocab).
    Returns (N, H, V).
    """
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
    """
    OPSD (forward-KL distillation) per-token gradient.
    g_X(a) = w_t * (1[a=y_t] - pi(a|s_t))   where w_t = pi_T(y_t|s_t).
    Returns (N, H, V).
    """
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
    """Per-token cosine similarity. Returns (N, H)."""
    num = (g_ideal * g_x).sum(axis=-1)
    den = (np.linalg.norm(g_ideal, axis=-1) * np.linalg.norm(g_x, axis=-1)) + 1e-12
    return num / den


# --------------------------------------------------- training loops
def train_one(mode: str, alpha: float = ALPHA_SOFT) -> dict:
    """
    mode in {'ungated', 'hard', 'soft'}.
    Returns {final_reward, gate_fire_rate}.
    """
    student = make_student().copy()
    teacher = make_teacher(student)
    fire_counts = []

    for step in range(TRAIN_STEPS):
        trajs, _ = sample_rollouts(student, N_ROLLOUTS)
        p_star  = compute_p_star_exact(student)
        g_id    = ideal_grad_per_token(student, trajs, p_star)
        g_x     = opsd_grad_per_token(student, trajs, teacher)
        align   = alignment_score(g_id, g_x)  # (N, H)

        if mode == "ungated":
            gate = np.ones_like(align)
        elif mode == "hard":
            gate = (align > 0.0).astype(float)
        elif mode == "soft":
            gate = 1.0 / (1.0 + np.exp(-alpha * align))
        else:
            raise ValueError(mode)

        fire_counts.append(float(gate.mean()))

        # Aggregate per-step grad across rollouts and apply.
        gated = gate[:, :, None] * g_x  # (N, H, V)
        update = gated.mean(axis=0)     # (H, V)
        student = student + LR * update

    # Eval final reward.
    p_final = compute_p_star_exact(student)
    final_reward = p_final[()]
    fire_rate = float(np.mean(fire_counts))
    return {"final_reward": final_reward, "fire_rate": fire_rate}


# --------------------------------------------------- public API
def measure() -> dict:
    """Run the three training loops and return the comparison dict."""
    global rng
    rng = np.random.default_rng(SEED)
    r_un = train_one("ungated")
    rng = np.random.default_rng(SEED)
    r_hd = train_one("hard")
    rng = np.random.default_rng(SEED)
    r_sf = train_one("soft", alpha=ALPHA_SOFT)
    return {
        "ungated_reward":       float(r_un["final_reward"]),
        "hard_gated_reward":    float(r_hd["final_reward"]),
        "soft_gated_reward":    float(r_sf["final_reward"]),
        "gate_fire_rate_hard":  float(r_hd["fire_rate"]),
        "gate_fire_rate_soft":  float(r_sf["fire_rate"]),
        "alpha_soft":           ALPHA_SOFT,
        "train_steps":          TRAIN_STEPS,
        "seed":                 SEED,
    }


def main():
    out = measure()
    print("=" * 64)
    print("STAGE-6 PROTOTYPE: soft alignment gate")
    print("=" * 64)
    for k, v in out.items():
        print(f"  {k:24s} = {v}")
    print("-" * 64)
    print(f"{'variant':<20}{'final_reward':>16}{'fire_rate':>14}")
    print(f"{'ungated':<20}{out['ungated_reward']:>16.4f}{1.0:>14.4f}")
    print(f"{'hard-gated (SDAR)':<20}{out['hard_gated_reward']:>16.4f}"
          f"{out['gate_fire_rate_hard']:>14.4f}")
    print(f"{'soft-gated (a=2)':<20}{out['soft_gated_reward']:>16.4f}"
          f"{out['gate_fire_rate_soft']:>14.4f}")
    print("-" * 64)
    print("Interpretation:")
    print("  Soft gate fire rate sits between 0 and 1 (information-preserving).")
    print("  Reward should be >= ungated when teacher signal is partly unreliable.")


if __name__ == "__main__":
    main()
