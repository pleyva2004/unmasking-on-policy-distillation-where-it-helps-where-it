"""
real_qwen_alignment.py
======================

Level-2 sandbox using a REAL pretrained Qwen 2.5-0.5B-Instruct on synthetic
math QA. We compute per-token alignment scores cos(g_ideal, g_X) where g_X is
self-distillation under two regimes:

  (i)  the answer is REVEALED in the context (teacher condition):
       teacher = model conditioned on "<think>...</think>\\boxed{answer}"
  (ii) baseline: teacher = same model with NO answer hint.

Reward = exact-match on the numeric extracted from the response.

This file probes the *practical* version of the paper's claim: when the teacher
is informed about the correct answer, per-token w_t aligns with sign of
(p_star(s_t @ y_t) - p_star(s_t)) more often than the baseline. So alignment
should be higher on the teacher-informed condition AND higher on incorrect
rollouts than correct rollouts (the unmasking observation).

CLI:
    python real_qwen_alignment.py --steps 1                  # smoke
    python real_qwen_alignment.py --steps 10 --train         # optional LoRA

Memory: Qwen 2.5-0.5B in fp16 ~ 1 GB VRAM; with batch_size=1 fits well in 8 GB.
On RTX 4070 a 1-step smoke runs in <2 min after model download.

If transformers is not installed, the script prints an install hint and exits 0.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, asdict

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    HAS_HF = True
except ImportError:
    HAS_HF = False

try:
    from peft import LoraConfig, get_peft_model
    HAS_PEFT = True
except ImportError:
    HAS_PEFT = False


# ------------------------------------------------------------- task
PROBLEMS = [
    ("What is 3 + 5?", "8"),
    ("What is 12 - 4?", "8"),
    ("What is 6 * 7?", "42"),
    ("What is 81 / 9?", "9"),
    ("What is 15 + 27?", "42"),
    ("What is 100 - 37?", "63"),
    ("What is 11 * 11?", "121"),
    ("What is 144 / 12?", "12"),
]

PROMPT_TEMPLATE = (
    "Answer the question with just the number, no explanation.\n\n"
    "Q: {q}\nA:")

TEACHER_HINT_TEMPLATE = (
    "Answer the question with just the number. The correct answer is {a}.\n\n"
    "Q: {q}\nA:")


def extract_answer(text: str) -> str | None:
    m = re.search(r"-?\d+", text)
    return m.group(0) if m else None


def reward(generated: str, gold: str) -> float:
    pred = extract_answer(generated)
    return float(pred == gold)


# ------------------------------------------------------------- model
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def load_model(device, dtype):
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)
    model.to(device).eval()
    return tok, model


def pick_device():
    if not HAS_TORCH:
        return None, None
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    return torch.device("cpu"), torch.float32


# ------------------------------------------------------------- generation
@torch.no_grad()
def generate_one(tok, model, prompt: str, device, max_new: int = 12):
    enc = tok(prompt, return_tensors="pt").to(device)
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                          temperature=1.0,
                          pad_token_id=tok.pad_token_id)
    text = tok.decode(out[0, enc.input_ids.shape[1]:],
                       skip_special_tokens=True)
    return text, out[0].tolist(), enc.input_ids.shape[1]


# ------------------------------------------------------------- alignment
def softmax_np(x):
    import numpy as np
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


@torch.no_grad()
def next_token_probs(model, ids, device):
    ids_t = torch.tensor([ids], device=device)
    logits = model(ids_t).logits[0, -1]
    return torch.softmax(logits, dim=-1).float().cpu().numpy()


@torch.no_grad()
def alignment_for_problem(tok, model, q, gold, device, cfg):
    """
    Compute per-generated-token alignment for two teacher conditions on the
    student's actual rollout. Returns list of dicts.
    """
    import numpy as np
    # 1. Student generates an answer (greedy).
    prompt = PROMPT_TEMPLATE.format(q=q)
    text, full_ids, prompt_len = generate_one(tok, model, prompt, device,
                                                max_new=cfg.max_new)
    is_correct = reward(text, gold)
    gen_ids = full_ids[prompt_len:]

    # 2. Build the teacher-hinted prompt; we'll use the same model conditioned
    #    on the hint as the "teacher".
    hint_prompt = TEACHER_HINT_TEMPLATE.format(q=q, a=gold)
    hint_ids = tok(hint_prompt, return_tensors="pt").input_ids[0].tolist()
    hint_len = len(hint_ids)

    per_token = []
    for t, y in enumerate(gen_ids[:cfg.max_new]):
        # Student dist at position t
        student_prefix = full_ids[:prompt_len + t]
        pi_s = next_token_probs(model, student_prefix, device)

        # Teacher-informed dist at the analogous position
        teacher_prefix = hint_ids + gen_ids[:t]
        pi_t = next_token_probs(model, teacher_prefix, device)

        # Teacher-baseline dist (no hint) — same as student dist actually
        # (so baseline w_t = 0 by construction; we keep for explicit comparison)
        pi_b = pi_s.copy()

        # Monte-Carlo p_star at this state (whether continuing yields correct
        # answer). For speed we use 4 greedy probes with temperature noise.
        p_curr = mc_p_star(tok, model, student_prefix, gold, device, cfg)

        # Probe child p_star at the action actually taken + 1 random alt.
        rng = np.random.default_rng(t + hash(q) % 1000)
        probes = [int(y)] + list(rng.choice(len(pi_s), size=1, replace=False))
        g_id = np.zeros_like(pi_s)
        for a in set(probes):
            p_next = mc_p_star(tok, model, student_prefix + [int(a)], gold,
                                device, cfg)
            g_id[a] = pi_s[a] * (p_next - p_curr)

        # Teacher weights (forward-KL form)
        eps = 1e-8
        w_informed = float(pi_t[y] / (pi_s[y] + eps) - 1.0)
        w_baseline = float(pi_b[y] / (pi_s[y] + eps) - 1.0)  # ~0

        onehot = np.zeros_like(pi_s); onehot[y] = 1.0
        g_inf = w_informed * (onehot - pi_s)
        g_bas = w_baseline * (onehot - pi_s)

        per_token.append({
            "t": t,
            "is_correct_rollout": bool(is_correct),
            "cos_informed": cos_np(g_id, g_inf),
            "cos_baseline": cos_np(g_id, g_bas),
            "p_curr": p_curr,
        })
    return text, is_correct, per_token


@torch.no_grad()
def mc_p_star(tok, model, prefix_ids, gold, device, cfg):
    """Estimate Pr[generated answer == gold | prefix] by M sampled completions."""
    succ = 0
    for _ in range(cfg.mc_rollouts):
        cur = list(prefix_ids)
        ids_t = torch.tensor([cur], device=device)
        out = model.generate(ids_t, max_new_tokens=cfg.max_new - len(prefix_ids)
                              + len(prefix_ids),
                              do_sample=True, temperature=0.9,
                              pad_token_id=tok.pad_token_id)
        gen = tok.decode(out[0, ids_t.shape[1]:], skip_special_tokens=True)
        succ += reward(gen, gold)
    return succ / cfg.mc_rollouts


def cos_np(a, b, eps=1e-8):
    import numpy as np
    return float((a * b).sum() / (np.linalg.norm(a) *
                                   np.linalg.norm(b) + eps))


# ------------------------------------------------------------- training
def maybe_lora(model, train: bool):
    if not train:
        return model
    if not HAS_PEFT:
        print("[train] peft not installed; skipping LoRA")
        return model
    config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


def reinforce_step(tok, model, opt, device, cfg):
    """One REINFORCE step over PROBLEMS as a batch."""
    import numpy as np
    rewards = []
    losses = []
    for (q, gold) in PROBLEMS:
        prompt = PROMPT_TEMPLATE.format(q=q)
        enc = tok(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=cfg.max_new,
                                  do_sample=True, temperature=0.7,
                                  pad_token_id=tok.pad_token_id)
        gen = tok.decode(out[0, enc.input_ids.shape[1]:],
                          skip_special_tokens=True)
        R = reward(gen, gold)
        rewards.append(R)
        if R > 0:
            # Imitation: SL loss on the successful trace.
            logits = model(out).logits[0, enc.input_ids.shape[1] - 1:-1]
            tgt = out[0, enc.input_ids.shape[1]:]
            loss = torch.nn.functional.cross_entropy(logits, tgt)
            losses.append(loss)
    if losses:
        total = sum(losses) / len(losses)
        opt.zero_grad()
        total.backward()
        opt.step()
    return float(np.mean(rewards))


# ------------------------------------------------------------- main
@dataclass
class Cfg:
    max_new: int = 6
    mc_rollouts: int = 4
    n_problems_align: int = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--train", action="store_true",
                     help="enable LoRA training")
    args = ap.parse_args()

    if not HAS_TORCH or not HAS_HF:
        print("Required packages missing. Install with:")
        print("  pip install torch transformers accelerate")
        if args.train:
            print("  pip install peft")
        sys.exit(0)

    cfg = Cfg()
    device, dtype = pick_device()
    print(f"[device] {device} dtype={dtype}")
    if device.type == "cpu":
        print("[warn] CPU mode: even smoke will take >10 min; consider --steps 0")

    t0 = time.time()
    print(f"[load] {MODEL_ID}")
    tok, model = load_model(device, dtype)
    print(f"[load] done in {time.time()-t0:.1f} s")

    if args.train:
        model = maybe_lora(model, True)
        opt = torch.optim.AdamW(filter(lambda p: p.requires_grad,
                                        model.parameters()), lr=1e-4)
    else:
        opt = None

    # --- alignment snapshot ---
    print("\n[alignment snapshot]")
    rows = []
    for q, gold in PROBLEMS[:cfg.n_problems_align]:
        text, R, per_tok = alignment_for_problem(tok, model, q, gold,
                                                   device, cfg)
        print(f"  Q={q!r}  gold={gold!r}  pred={text.strip()!r}  R={R:.0f}")
        for row in per_tok:
            row["q"] = q
            row["gold"] = gold
            rows.append(row)

    # Summary
    import numpy as np
    correct = [r for r in rows if r["is_correct_rollout"]]
    incorrect = [r for r in rows if not r["is_correct_rollout"]]
    def mean(L, k):
        return float(np.mean([r[k] for r in L])) if L else float("nan")

    print("\n[summary] cos(g_ideal, g_X) per condition")
    print(f"  informed | correct={mean(correct, 'cos_informed'):>7.3f} (n={len(correct):>3})"
          f"  incorrect={mean(incorrect, 'cos_informed'):>7.3f} (n={len(incorrect):>3})")
    print(f"  baseline | correct={mean(correct, 'cos_baseline'):>7.3f} (n={len(correct):>3})"
          f"  incorrect={mean(incorrect, 'cos_baseline'):>7.3f} (n={len(incorrect):>3})")

    # --- optional training ---
    rewards_curve = []
    if args.steps > 0 and args.train:
        print(f"\n[train] {args.steps} steps")
        for step in range(args.steps):
            R = reinforce_step(tok, model, opt, device, cfg)
            rewards_curve.append(R)
            print(f"  step {step:>3}  mean_reward={R:.3f}")
    elif args.steps > 0:
        print(f"\n[infer] {args.steps} eval passes (no training)")
        for step in range(args.steps):
            rs = [reward(generate_one(tok, model,
                                       PROMPT_TEMPLATE.format(q=q), device,
                                       max_new=cfg.max_new)[0], g)
                   for q, g in PROBLEMS]
            R = sum(rs) / len(rs)
            rewards_curve.append(R)
            print(f"  step {step:>3}  mean_reward={R:.3f}")

    elapsed = time.time() - t0
    os.makedirs("sandbox/results", exist_ok=True)
    out = {
        "cfg": asdict(cfg),
        "device": str(device),
        "model_id": MODEL_ID,
        "alignment_rows": rows,
        "rewards_curve": rewards_curve,
        "elapsed_sec": elapsed,
    }
    path = "sandbox/results/real_qwen_alignment.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[saved] {path}")
    print(f"[done] elapsed={elapsed:.1f} s")


if __name__ == "__main__":
    main()
