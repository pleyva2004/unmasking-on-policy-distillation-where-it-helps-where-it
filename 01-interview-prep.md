# Unmasking On-Policy Distillation — Talking Points

**Paper:** Armandpour et al., 2026 (arxiv 2605.10889)
**Format:** ~500 words, 5 sections. Reading time: ~3 min.

---

## What's novel

A *measurement* framework, not a new training method. The paper asks: given a teacher (external or self), a context (full trace, summary, contrastive), and a token in a student rollout — how aligned is the teacher's gradient at this token with the *ideal* gradient (the direction that maximally improves the student's success probability)? It introduces the **gradient alignment score** (per-token cosine similarity between the ideal and the distillation gradient) and a **targeted-rollout algorithm** with exponential depth windows so the score is computable in compute that scales with a chosen budget rather than sequence length. The headline result: with this lens you can audit teacher configurations *offline*, before paying for a training run.

## What's mathematically clever

Two moves. (1) **Define the ideal**. The ideal per-token gradient is derived from empirical success probability — the direction in logit space that maximally raises $\Pr(\text{correct answer} \mid \text{prefix})$ for the student. (2) **Connect existing objectives to the ideal**. They show **Dr. GRPO** (Liu, 2025) recovers the ideal gradient in expectation, making it an unbiased estimator. Crucially the same *local structure* — gradient at token $t$ = (some per-token weight) × $\nabla \log \pi_\theta(y_t \mid s_t)$ — appears in GKD, MiniLLM, and the Thinking Lab single-sample estimator. For reward-based methods the per-token weight is the empirical success probability; for distillation it's the teacher's preference. This unifies a heterogeneous family of objectives under one geometric question: how well does *your* weighting approximate the ideal?

## What I'd push back on

The "ideal" is defined via empirical success probability *estimated by repeated rollouts*, which only makes sense for tasks with a cheap automatic verifier (math, code, factual QA). For chat, reasoning quality, agentic tool-use, or anything where the reward signal is itself a learned model, the ideal is no longer cleanly defined — the framework would either need to substitute the reward model (introducing its bias) or fall back to LLM-judge approximations (introducing noise comparable to the signal). The paper studies BoolQ + MMLU + harder math: all verifiable. Extending to RLHF-style tasks is non-trivial and the authors don't claim it.

## Open questions

1. **Per-token gating, not just per-token measurement.** Once you know which tokens have high alignment, can you build that into the training loop as a soft mask? Plausibly the same lens that SDAR (arxiv:2605.15155) uses for asymmetric-trust gating — but evaluated per token instead of per turn. The two papers should compose.
2. **Cross-model alignment.** Does a teacher chosen for high alignment on Qwen3-0.6B transfer to Llama-1B? The "comprehensibility" hypothesis suggests not, but no data.
3. **Inference-time use.** The alignment score is gradient-space; nothing obvious uses it at inference. Could it inform decoder sampling (preferentially sample tokens the teacher endorses) as a cheap RL-free alignment lever?

## One-sentence elevator

A per-token measurement lens for on-policy distillation that lets you audit teacher choices offline by checking how well any objective's per-token gradient aligns with the direction that maximally improves the student's success probability.

---

**Connections to prior work in this notebook:**
- [SDAR (self-distilled agentic RL)](https://github.com/pleyva2004/self-distilled-agentic-reinforcement-learning) — independently confirms the "guidance reliable on failing rollouts, unreliable on succeeding rollouts" observation as the *gating* signal for agentic multi-turn training. This paper provides the *measurement* framework that justifies the SDAR gate.
- chain [Ch 28 (RLHF/DPO)](https://github.com/pleyva2004/first-principles-to-llms/blob/main/chapters/ch28/content.md) — KL-regularized RLHF formalism.
- chain [Ch 31 (PG/GRPO)](https://github.com/pleyva2004/first-principles-to-llms/blob/main/chapters/ch31/content.md) — Dr. GRPO sits in the GRPO lineage; the per-token unbiased-estimator argument is the same machinery as the GRPO group-baseline proof.
