# Unmasking On-Policy Distillation — Study

> A self-contained study of **"Unmasking On-Policy Distillation: Where It Helps, Where It Hurts, and Why"** ([Armandpour et al., 2026](https://arxiv.org/abs/2605.10889), arxiv 2605.10889). Produced via the [`study-paper`](https://github.com/pleyva2004/) Claude Code skill: math deep dive, runnable sandbox, literature review, forward-looking improvement proposals with proofs and prototypes, interactive learning map.

## What this paper says (one paragraph)

On-policy distillation (OPSD) is now standard in reasoning-model post-training (Qwen3, MiMo, GLM-5). Yet practitioners have no principled framework for choosing the *teacher* (external vs self) or the *context* (full trace vs summary vs contrastive examples). This paper defines an **ideal per-token gradient** — the direction in logit space that maximally increases the student's expected success probability — and shows that Dr. GRPO recovers this gradient in expectation. Major OPSD objectives (GKD, MiniLLM, Thinking Lab single-sample) share a common local gradient structure $g_t(a) \propto w_t \cdot (\mathbf{1}[a = y_t] - \pi_\theta(a))$, and the **gradient alignment score** (cosine similarity to the ideal) reduces to a per-token sign-agreement test. Applied to Qwen3-0.6B/1.7B across 8 teacher configurations on BoolQ/MMLU/math: distillation is *reliably aligned on failing rollouts and noisy on succeeding ones*; the optimal teacher depends on student capacity and task difficulty; no universal recipe exists.

## Artifact table

| File / dir | Purpose | Build |
|---|---|---|
| `source.pdf` | The paper (995 KB; arxiv:2605.10889) | — |
| `metadata.json` | Title, authors, hardware tier (`tier_mid_gpu`), date studied | — |
| `01-interview-prep.md` | ~500-word talking-points doc | hand |
| `02-math-deep-dive.md` | Long-form derivation: ideal gradient, Dr. GRPO unbiasedness, alignment-score factorisation | hand |
| `03-opinions.md` | User-fillable opinions template | hand |
| `sandbox/toy_alignment.py` | **Level 1 (CPU)** Exact $p^\star$ enumeration on a 4-step token MDP; alignment scores for Dr. GRPO / GKD / MiniLLM | `python3 sandbox/toy_alignment.py` |
| `sandbox/tiny_lm_alignment.py` | **Level 1 (CPU)** Numpy mini-GPT + MC $p^\star$ estimation; training-time alignment | `python3 sandbox/tiny_lm_alignment.py` |
| `sandbox/torch_alignment.py` | **Level 2 (GPU)** Real PyTorch GPT (~0.8M params) with auto MPS/CUDA/CPU device detection | `python3 sandbox/torch_alignment.py --steps 100` |
| `sandbox/real_qwen_alignment.py` | **Level 2 (GPU)** Qwen 2.5-0.5B-Instruct + per-token alignment scoring on synthetic math QA | `python3 sandbox/real_qwen_alignment.py --steps 1` |
| `04-literature-review.tex` → `pdfs/04-literature-review.pdf` | 5-page lit review, citation-ready, standalone-compilable | CI |
| `references.bib` | 17 BibTeX entries | — |
| `05-improvements.tex` → `pdfs/05-improvements.pdf` | 4-section forward-looking proposals (math, code, experiment, theory) | CI |
| `improvements/soft-alignment-gate.py` | **MEASUREMENT** validation for improvement #2 (soft-gated OPSD loss) | `python3 improvements/soft-alignment-gate.py` |
| `improvements/cross-task-transfer.py` | **MEASUREMENT** validation for improvement #3 (cross-task teacher transfer) | `python3 improvements/cross-task-transfer.py` |
| `proofs/dr-grpo-finite-rollout-bias.tex` → `pdfs/proofs/dr-grpo-finite-rollout-bias.pdf` | **PROOF** for improvement #1 (finite-rollout bias $= O(1/M)$) | CI |
| `proofs/alignment-as-constrained-rl.tex` → `pdfs/proofs/alignment-as-constrained-rl.pdf` | **PROOF** for improvement #4 (soft-gate $=$ Lagrangian dual of per-token KL constraint) | CI |
| `learning-map/` | Three-graph interactive learning map (12 paper concepts + 4 improvement concepts) | mixed |
| `learning-map/tour.md` / `tour.tex` → `pdfs/tour.pdf` / `tour.ipynb` | Five-section reader's tour in three formats | CI |

## Quick start

```bash
# Level 1 (CPU): runs in <60 s, reproduces the headline finding
python3 sandbox/toy_alignment.py

# Level 1 (CPU): tiny LM + monte-carlo p_star
python3 sandbox/tiny_lm_alignment.py

# Improvement prototypes
python3 improvements/soft-alignment-gate.py
python3 improvements/cross-task-transfer.py
```

For Level 2 GPU sandboxes (`torch_alignment.py`, `real_qwen_alignment.py`): `pip install -r sandbox/requirements.txt` then run with `--steps 1` for a smoke check.

## Key findings reproduced

The Level-1 `sandbox/toy_alignment.py` reproduces the paper's headline qualitative claim: **alignment is higher on incorrect rollouts than on correct ones** — Dr. GRPO's per-token signal collapses on correct rollouts (the advantage cannot localise which token mattered), while per-token KL teachers (GKD, MiniLLM) retain positive alignment exactly where Dr. GRPO fails.

## Cross-references

- **[Self-Distilled Agentic RL (SDAR) study](https://github.com/pleyva2004/self-distilled-agentic-reinforcement-learning)** — SDAR's hard-threshold OPSD gate is a special case of the soft per-token alignment proxy this paper measures continuously.
- **[chain Ch 28 — RLHF/DPO](https://github.com/pleyva2004/first-principles-to-llms/blob/main/chapters/ch28/content.md)** — KL-regularized RLHF formalism.
- **[chain Ch 31 — PG/GRPO](https://github.com/pleyva2004/first-principles-to-llms/blob/main/chapters/ch31/content.md)** — Dr. GRPO sits in this lineage; the unbiased-estimator argument is the same machinery.
- **[Reinforcing Recursive Language Models](https://github.com/pleyva2004/reinforcing-recursive-language-models)** — Parallel agentic-RL study (shared-policy advantage inheritance instead of per-token gating).

## License

MIT.
