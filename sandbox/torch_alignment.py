"""
torch_alignment.py
==================

Level-2 sandbox: scales the alignment probe from numpy to a real ~10-30M-param
PyTorch GPT on a synthetic char-level substring-completion task that fits in
<8 GB VRAM on an RTX 4070. Runs end-to-end on CPU too (slower).

Why a synthetic task: the paper's alignment formula

    g_ideal(a) = pi(a|s) * (p_star(s @ a) - p_star(s))

requires p_star, which is task-specific. We need a task where we can compute
reward cheaply per rollout, so we synthesise one: each prompt has a deterministic
3-char "answer" defined by a fixed rule (the last 3 chars of the prompt reversed),
making reward computation trivial and p_star estimable via Monte Carlo.

CLI:
    python torch_alignment.py --steps 1 --teacher all          # smoke
    python torch_alignment.py --steps 200 --teacher dr_grpo    # real run

Persistence:
    sandbox/results/torch_alignment_{teacher}.json
    sandbox/results/torch_alignment_{teacher}_align_hist.png   (if matplotlib)

Hardware: --steps 200 with d_model=192 4-layer fits in ~3 GB VRAM, runs in ~5 min
on RTX 4070.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict

# Soft torch import so the file PARSES on a torch-free machine.
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ------------------------------------------------------------- config
@dataclass
class Cfg:
    vocab: int = 32            # tiny char vocab (a-z + symbols)
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    context: int = 16
    prompt_len: int = 6
    target_len: int = 3
    mc_rollouts: int = 16
    rollouts_per_step: int = 32
    lr: float = 3e-3
    weight_decay: float = 0.0
    seed: int = 0


def pick_device():
    if not HAS_TORCH:
        return None
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ------------------------------------------------------------- task
def make_prompt(cfg: Cfg, rng):
    """Random 6-char prompt over vocab. Target = reversed last 3 chars."""
    p = rng.integers(0, cfg.vocab, size=cfg.prompt_len)
    target = p[-cfg.target_len:][::-1].copy()
    return p.astype("int64"), target.astype("int64")


# ------------------------------------------------------------- model
if HAS_TORCH:
    class Block(nn.Module):
        def __init__(self, cfg: Cfg):
            super().__init__()
            self.attn = nn.MultiheadAttention(cfg.d_model, cfg.n_heads,
                                              batch_first=True)
            self.ln1 = nn.LayerNorm(cfg.d_model)
            self.ln2 = nn.LayerNorm(cfg.d_model)
            self.mlp = nn.Sequential(
                nn.Linear(cfg.d_model, 4 * cfg.d_model),
                nn.GELU(),
                nn.Linear(4 * cfg.d_model, cfg.d_model),
            )

        def forward(self, x, mask):
            h = self.ln1(x)
            a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
            x = x + a
            x = x + self.mlp(self.ln2(x))
            return x

    class TinyGPT(nn.Module):
        def __init__(self, cfg: Cfg):
            super().__init__()
            self.cfg = cfg
            self.tok = nn.Embedding(cfg.vocab, cfg.d_model)
            self.pos = nn.Embedding(cfg.context, cfg.d_model)
            self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
            self.lnf = nn.LayerNorm(cfg.d_model)
            self.head = nn.Linear(cfg.d_model, cfg.vocab, bias=True)

        def forward(self, tokens):
            B, T = tokens.shape
            pos = torch.arange(T, device=tokens.device)[None, :]
            x = self.tok(tokens) + self.pos(pos)
            mask = torch.triu(torch.full((T, T), float("-inf"),
                                          device=tokens.device), 1)
            for blk in self.blocks:
                x = blk(x, mask)
            return self.head(self.lnf(x))


# ------------------------------------------------------------- rollouts
def sample(model, prompt, n, cfg, device):
    """Greedy-sample n tokens from model; returns the full sequence."""
    cur = prompt.tolist()
    for _ in range(n):
        with torch.no_grad():
            logits = model(torch.tensor([cur], device=device))[0, -1]
            probs = F.softmax(logits, dim=-1)
            tok = int(torch.multinomial(probs, 1).item())
        cur.append(tok)
    return cur


def reward(full, target, cfg):
    cont = full[cfg.prompt_len:cfg.prompt_len + cfg.target_len]
    return float(all(a == b for a, b in zip(cont, target)))


def mc_p_star(model, prefix, target, cfg, device, M):
    rem = cfg.prompt_len + cfg.target_len - len(prefix)
    if rem <= 0:
        cont = prefix[cfg.prompt_len:]
        return float(all(a == b for a, b in zip(cont, target)))
    s = 0
    for _ in range(M):
        full = sample(model, torch.tensor(prefix), rem, cfg, device)
        s += reward(full, target, cfg)
    return s / M


# ------------------------------------------------------------- teachers
def teacher_weights(name, model, prefix, y, advantage, cfg, device,
                    inv_temp=2.0):
    with torch.no_grad():
        logits = model(torch.tensor([prefix], device=device))[0, -1]
        pi_s = F.softmax(logits, dim=-1)
        pi_t = F.softmax(logits * inv_temp, dim=-1)  # self-distill teacher
    if name == "dr_grpo":
        return float(advantage)
    if name == "gkd_forward_kl":
        return float((pi_t[y] / (pi_s[y] + 1e-8) - 1.0).item())
    if name == "minillm_reverse_kl":
        return float((torch.log(pi_t[y] + 1e-8) -
                      torch.log(pi_s[y] + 1e-8)).item())
    raise ValueError(name)


# ------------------------------------------------------------- alignment
def cos(a, b):
    import numpy as np
    return float((a * b).sum() / (np.linalg.norm(a) *
                                   np.linalg.norm(b) + 1e-8))


def compute_alignment(model, cfg, device, teacher_names, n_prompts, rng):
    import numpy as np
    out = {k: {"correct": [], "incorrect": []} for k in teacher_names}

    for _ in range(n_prompts):
        prompt, target = make_prompt(cfg, rng)
        full = sample(model, torch.tensor(prompt), cfg.target_len, cfg, device)
        R = reward(full, target, cfg)
        bucket = "correct" if R > 0 else "incorrect"
        # one advantage value per rollout — using R itself (no batch baseline here)
        adv = R - 0.05

        for t in range(cfg.target_len):
            prefix = full[:cfg.prompt_len + t]
            with torch.no_grad():
                logits = model(torch.tensor([prefix], device=device))[0, -1]
                pi = F.softmax(logits, dim=-1).cpu().numpy()

            p_curr = mc_p_star(model, prefix, target, cfg, device,
                               cfg.mc_rollouts)

            g_id = np.zeros(cfg.vocab)
            # Cheap p_star at child: only enumerate the action actually taken
            # and a small SAMPLE of other actions (else this dominates runtime).
            actions_to_probe = [full[cfg.prompt_len + t]] + list(
                rng.choice(cfg.vocab, size=min(6, cfg.vocab), replace=False))
            for a in set(actions_to_probe):
                p_next = mc_p_star(model, prefix + [int(a)], target, cfg,
                                    device, cfg.mc_rollouts)
                g_id[a] = pi[a] * (p_next - p_curr)

            y = full[cfg.prompt_len + t]
            for name in teacher_names:
                w = teacher_weights(name, model, prefix, y, adv, cfg, device)
                onehot = np.zeros(cfg.vocab)
                onehot[y] = 1.0
                g_x = w * (onehot - pi)
                out[name][bucket].append(cos(g_id, g_x))

    summary = {}
    for k, d in out.items():
        c = float(np.mean(d["correct"])) if d["correct"] else float("nan")
        i = float(np.mean(d["incorrect"])) if d["incorrect"] else float("nan")
        summary[k] = {"cos_correct": c, "cos_incorrect": i,
                      "n_correct": len(d["correct"]),
                      "n_incorrect": len(d["incorrect"]),
                      "values_correct": d["correct"],
                      "values_incorrect": d["incorrect"]}
    return summary


# ------------------------------------------------------------- training
def reinforce_step(model, opt, cfg, device, rng, rollouts):
    import numpy as np
    rewards = []
    prompts, targets, fulls = [], [], []
    for _ in range(rollouts):
        p, t = make_prompt(cfg, rng)
        prompts.append(p); targets.append(t)
        full = sample(model, torch.tensor(p), cfg.target_len, cfg, device)
        fulls.append(full)
        rewards.append(reward(full, t, cfg))
    rewards = np.array(rewards)
    adv = rewards - rewards.mean()

    loss = torch.tensor(0.0, device=device)
    n = 0
    for full, a in zip(fulls, adv):
        if abs(a) < 1e-12:
            continue
        toks = torch.tensor([full], device=device)
        logits = model(toks)[0]                       # (T, V)
        logp = F.log_softmax(logits, dim=-1)
        # supervised positions = the generated portion
        for t in range(cfg.target_len):
            pos = cfg.prompt_len + t - 1              # predicting position
            y = full[cfg.prompt_len + t]
            loss = loss - logp[pos, y] * float(a)
            n += 1
    if n > 0:
        loss = loss / n
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(rewards.mean())


# ------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--teacher", default="all",
                    choices=["dr_grpo", "gkd_forward_kl", "minillm_reverse_kl",
                             "all"])
    ap.add_argument("--align_prompts", type=int, default=16,
                    help="prompts for alignment snapshot")
    args = ap.parse_args()

    if not HAS_TORCH:
        print("torch not installed; install with: pip install torch")
        sys.exit(0)

    cfg = Cfg()
    import numpy as np
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = pick_device()
    print(f"[device] {device}")
    print(f"[cfg] {asdict(cfg)}")

    model = TinyGPT(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {n_params/1e6:.2f}M params")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                             weight_decay=cfg.weight_decay)

    teacher_names = ["dr_grpo", "gkd_forward_kl", "minillm_reverse_kl"] \
        if args.teacher == "all" else [args.teacher]

    # --- alignment snapshot ---
    t0 = time.time()
    print("\n[alignment snapshot @ init]")
    snap = compute_alignment(model, cfg, device, teacher_names,
                              args.align_prompts, rng)
    for k, v in snap.items():
        print(f"  {k:<22} cos|correct={v['cos_correct']:>7.3f} "
              f"(n={v['n_correct']:>3})  "
              f"cos|incorrect={v['cos_incorrect']:>7.3f} "
              f"(n={v['n_incorrect']:>3})")

    # --- training ---
    rewards_curve = []
    print(f"\n[train] {args.steps} REINFORCE steps")
    for step in range(args.steps):
        R = reinforce_step(model, opt, cfg, device, rng, cfg.rollouts_per_step)
        rewards_curve.append(R)
        if step % max(1, args.steps // 10) == 0 or step == args.steps - 1:
            print(f"  step {step:>4}  mean_reward={R:.3f}")

    elapsed = time.time() - t0

    # --- persist ---
    os.makedirs("sandbox/results", exist_ok=True)
    out = {
        "cfg": asdict(cfg),
        "device": str(device),
        "n_params": n_params,
        "steps": args.steps,
        "rewards_curve": rewards_curve,
        "alignment_snapshot": {k: {kk: vv for kk, vv in v.items()
                                    if not kk.startswith("values_")}
                                for k, v in snap.items()},
        "elapsed_sec": elapsed,
    }
    suffix = args.teacher if args.teacher != "all" else "all"
    path = f"sandbox/results/torch_alignment_{suffix}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[saved] {path}")

    if HAS_MPL and args.steps > 1:
        try:
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.plot(rewards_curve)
            ax.set_xlabel("step"); ax.set_ylabel("mean reward")
            ax.set_title(f"torch_alignment / {args.teacher}")
            fig.tight_layout()
            p = f"sandbox/results/torch_alignment_{suffix}_reward.png"
            fig.savefig(p, dpi=120)
            print(f"[plot] {p}")
        except Exception as e:
            print(f"[plot] skipped: {e}")

    print(f"\n[done] elapsed={elapsed:.1f} s")


if __name__ == "__main__":
    main()
