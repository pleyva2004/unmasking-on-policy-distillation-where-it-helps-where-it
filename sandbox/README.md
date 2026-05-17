# Sandbox — Unmasking On-Policy Distillation

Runnable probes for the paper's central formula:

```
g_ideal(a) = pi(a|s_t) * ( p_star(s_t @ a) - p_star(s_t) )       (1)
g_X(a)     ~ w_t^X * ( 1[a = y_t] - pi(a|s_t) )                  (2)
alignment  = cos(g_ideal, g_X)                                    (3)
```

where `p_star(s)` is the probability that the student's continuation
distribution emits a correct trajectory starting from state `s`. Eq. (3)
collapses to a sign-agreement test on `w_t^X` versus
`sign(p_star(s_t @ y_t) - p_star(s_t))`.

The sandbox is organised in two levels.

---

## Level 1 — CPU baseline (no GPU, no installs beyond numpy)

| Script                 | Hardware  | Runtime    | Probe                                                                  |
| ---------------------- | --------- | ---------- | ---------------------------------------------------------------------- |
| `toy_alignment.py`     | CPU       | <2 s       | Exact enumeration of `p_star` in a 4-step / `|V|=8` toy MDP.            |
| `tiny_lm_alignment.py` | CPU       | <30 s      | Numpy mini-GPT (~5k params) + Monte-Carlo `p_star`, with a real training loop. |

### `toy_alignment.py`

- **What it shows.** Direct numerical check of equations (1)–(3). The MDP is
  small enough (8 actions × 4 steps = 4096 leaves) to enumerate `p_star`
  exactly, so the comparison between the three teacher families
  (`dr_grpo`, `gkd_forward_kl`, `minillm_reverse_kl`) is exact, not estimated.
- **Run:** `python3 toy_alignment.py`
- **Expected output.** A 3-row table with `cos|correct` and `cos|incorrect`
  columns. Headline finding (varies slightly with seed): on incorrect rollouts
  the **dr_grpo** alignment collapses to ~0 while **gkd_forward_kl** and
  **minillm_reverse_kl** stay positive (~0.3). Pre/post sanity confirms that
  an ideal-gradient logit step increases `Pr[target]`.
- **Maps to.** Section 3 (decomposition of `g_X`); Theorem 1 (alignment
  reduces to sign agreement).

### `tiny_lm_alignment.py`

- **What it shows.** Eq. (1)–(3) under a non-trivial parametric policy. The MC
  estimator of `p_star` is exactly the paper's "targeted rollouts" idea
  (simplified to uniform anchor selection). Training loop demonstrates that
  the algorithm actually learns the synthetic target.
- **Run:** `python3 tiny_lm_alignment.py`
- **Expected output.** Snapshot table of alignment per teacher + training log.
  Reward should improve from ~0.04 to 1.00 in <30 steps; final wall-clock
  ~2–3 s on a modern CPU.
- **Maps to.** Section 4 (Monte-Carlo p_star); Section 5 (training-time
  alignment correlates with final reward).

---

## Level 2 — Hardware-upsized (tier_mid_gpu / RTX 4070, 8 GB VRAM)

| Script                    | Hardware     | Smoke runtime | Probe                                            |
| ------------------------- | ------------ | ------------- | ------------------------------------------------ |
| `torch_alignment.py`      | GPU (CPU OK) | <10 s smoke   | Real ~1M-param PyTorch GPT on a substring task.  |
| `real_qwen_alignment.py`  | GPU required | <10 min smoke | Qwen 2.5-0.5B-Instruct on synthetic math QA.     |

Both scripts wrap heavy imports in `try / except` so that they parse cleanly
on a machine without GPU dependencies and print a clean install hint on
smoke-run when packages are missing.

### `torch_alignment.py`

- **What it shows.** Same alignment metric as Level 1 but on a Transformer
  parametrisation (multi-head attention, GELU MLP, LayerNorm). Synthetic
  task: prompt is 6 chars, "correct" 3-token continuation is the reversed
  last 3 chars of the prompt. Cheap p_star + per-token cosine alignment,
  histogram persistence, optional reward curve.
- **Run:**
  - Smoke: `python3 torch_alignment.py --steps 1 --align_prompts 4`
  - Real: `python3 torch_alignment.py --steps 200 --teacher dr_grpo`
- **Expected.** Smoke writes `results/torch_alignment_all.json` in <10 s on
  CPU. A 200-step real run on RTX 4070 fp32 runs in ~5 min and shows reward
  improvement from chance to >0.4.
- **Hardware.** 0.8M params at default config fits trivially in 4 GB VRAM.
  Bump `Cfg.d_model=256, n_layers=6` for a ~10M-param model (still <2 GB).
- **Maps to.** Section 5 (alignment-curve tracking); Appendix B (synthetic
  benchmark design).

### `real_qwen_alignment.py`

- **What it shows.** The paper's claim on a real instruction-tuned LM. We
  compute per-token alignment cos(g_ideal, g_X) on Qwen 2.5-0.5B-Instruct,
  comparing TWO teacher conditions on synthetic arithmetic:
  - **informed teacher**: same model with the answer revealed in the prompt
  - **baseline teacher**: same model with no answer hint
  The paper predicts higher alignment under the informed teacher AND higher
  alignment on incorrect rollouts.
- **Run:**
  - Smoke: `python3 real_qwen_alignment.py --steps 1`
  - With training: `python3 real_qwen_alignment.py --steps 5 --train`
- **Expected.** First run downloads Qwen 2.5-0.5B-Instruct (~1 GB). On RTX
  4070 fp16, smoke takes <2 min. CPU mode works but is much slower.
- **Hardware.** Inference at batch_size=1 needs ~1 GB VRAM in fp16. LoRA
  training adds ~200 MB. Comfortable in 8 GB.
- **Maps to.** Section 6 (real-LM validation); Figure 4 (informed vs
  baseline teacher alignment histograms).

---

## Reproducibility

All scripts seed `numpy` / `torch` with `seed=0`. Synthetic tasks are
fully deterministic given the seed; only the Monte-Carlo `p_star` estimator
has irreducible stochasticity (controllable via `mc_rollouts` in `Cfg`).

JSON outputs land under `sandbox/results/`. Each file includes the full
`Cfg`, device, model parameter count, reward curve, and per-token alignment
rows so that downstream analysis (e.g. histograms, regression of alignment
on reward) can be done without re-running.

## Install

```bash
# Level 1 only:
pip install numpy matplotlib

# Level 2 also:
pip install torch transformers accelerate peft
```
