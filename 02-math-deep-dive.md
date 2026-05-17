# Math Deep Dive — Unmasking On-Policy Distillation

**Paper:** Armandpour et al., 2026 (arxiv 2605.10889)
**Audience:** assumes familiarity with policy gradient (chain Ch 31), KL-regularized RL (chain Ch 28), causal LM as MDP (chain Ch 25), GRPO (chain Ch 31).

---

## Notation key

| Symbol | Meaning |
|---|---|
| $\pi_\theta(a \mid s)$ | Student policy (causal LM); $\theta$ are the trainable logits/parameters. |
| $\pi_T(a \mid s^+)$ | Teacher policy. $s^+$ is the teacher's context — student prefix $s$ *plus* privileged information (correct answer trace, summary, contrastive examples, etc.). |
| $y_{0:T} = (y_0, y_1, \ldots, y_{T-1})$ | A student rollout (sampled response). |
| $s_t = (\text{prompt}, y_{0:t})$ | Student's context at decoding step $t$. |
| $r(y_{0:T}) \in \{0, 1\}$ | Verifiable terminal reward: $1$ if the rollout is correct, $0$ otherwise. |
| $p^\star(s_t) := \mathbb{E}_{y_{t:T} \sim \pi_\theta(\cdot \mid s_t)}[r]$ | **Success probability** from state $s_t$ under the student's own continuation distribution. The central object. |
| $g_t^{\mathrm{ideal}}$ | The **ideal per-token gradient** at step $t$ (defined below). |
| $g_t^{\mathrm{X}}$ | The per-token gradient produced by objective $X \in \{\text{Dr. GRPO}, \text{GKD}, \text{MiniLLM}, \text{ThinkingLab}, \ldots\}$. |
| $\mathrm{align}_t^X := \cos(g_t^{\mathrm{ideal}}, g_t^X)$ | **Gradient alignment score** at token $t$ for objective $X$. |

Broader probability/RL notation in the [math-foundations glossary](https://github.com/pleyva2004/math-foundations/blob/main/NOTATION.md) and chain Chapters 8–11.

---

## 1. Setup: token-level credit assignment as an MDP

Causal language modelling is a finite-horizon MDP (chain Ch 25): state $s_t$ = prompt + emitted prefix, action $a_t \in V$ = next token, transition is deterministic ($s_{t+1} = s_t \oplus a_t$), terminal reward $r$ is verifier output on $y_{0:T}$. The student policy is the LM softmax,
$$\pi_\theta(a \mid s) = \frac{\exp \ell_\theta(a \mid s)}{\sum_{a'} \exp \ell_\theta(a' \mid s)},$$
where $\ell_\theta(\cdot \mid s) \in \mathbb{R}^{|V|}$ are the per-position logits. We want a per-token gradient on $\theta$ that, locally, *most increases* the probability of producing a correct final answer.

This setup matches the chain Ch 31 GRPO derivation 1:1; the novelty is what the paper calls *ideal*.

## 2. The ideal per-token gradient

Define the per-state success probability
$$p^\star(s_t) := \Pr_{y_{t:T} \sim \pi_\theta(\cdot \mid s_t)}\bigl[r(y_{0:T}) = 1\bigr].$$
This is just the LM's own expected success given everything it has committed to so far. Conditioning on the next emitted token $a$,
$$p^\star(s_t) = \sum_{a \in V} \pi_\theta(a \mid s_t) \cdot p^\star(s_t \oplus a). \tag{1}$$
Now ask: *which direction in logit space at step $t$ maximises $p^\star(s_t)$ locally?* Differentiating (1) with respect to the logit $\ell_\theta(a \mid s_t)$ via the standard softmax identity $\partial \pi_\theta(a) / \partial \ell(b) = \pi_\theta(a)(\mathbf{1}[a=b] - \pi_\theta(b))$,
$$\boxed{\quad g_t^{\mathrm{ideal}}(a) := \frac{\partial p^\star(s_t)}{\partial \ell_\theta(a \mid s_t)} = \pi_\theta(a \mid s_t) \Bigl( p^\star(s_t \oplus a) - p^\star(s_t) \Bigr). \quad}$$
**Interpretation.** The ideal logit-space update points in the direction of tokens whose continuation success $p^\star(s_t \oplus a)$ exceeds the current expected success $p^\star(s_t)$; tokens that *lower* the success probability get a negative push. Note the structural similarity to a *per-token advantage*: the bracket is exactly an advantage in success-probability space.

This is the paper's central object. Everything else either *estimates* this gradient or *measures distance from* it.

## 3. Dr. GRPO is an unbiased estimator of the ideal

[Dr. GRPO (Liu, 2025)](https://arxiv.org/abs/2505.20034) is a token-level GRPO variant. Its per-token gradient at $(s_t, y_t)$ with group-mean advantage $\hat A$ is, to leading order,
$$g_t^{\mathrm{Dr.GRPO}}(a) \propto \hat A \cdot \bigl(\mathbf{1}[a = y_t] - \pi_\theta(a \mid s_t)\bigr).$$
Because $y_t$ is itself sampled from $\pi_\theta(\cdot \mid s_t)$, taking expectation over $y_t$ gives
$$\mathbb{E}_{y_t}\bigl[\mathbf{1}[a = y_t] - \pi_\theta(a \mid s_t)\bigr] = 0,$$
so the apparent gradient averages to zero unless $\hat A$ correlates with $y_t$. It does: $\hat A$ is an estimate of the per-rollout success indicator, so the conditional expectation of $\hat A$ given $y_t$ is, *in expectation over the remaining rollout*, $p^\star(s_t \oplus y_t) - p^\star(s_t)$. Substituting and rearranging,
$$\mathbb{E}_{y_t, \tau_{t+1:T}}\bigl[g_t^{\mathrm{Dr.GRPO}}(a)\bigr] \propto \pi_\theta(a \mid s_t)\bigl(p^\star(s_t \oplus a) - p^\star(s_t)\bigr) = g_t^{\mathrm{ideal}}(a).$$
**Hence Dr. GRPO is an unbiased estimator of $g_t^{\mathrm{ideal}}$**, *up to a positive proportionality constant absorbed into the learning rate*. The proof is structurally the same as the GRPO group-baseline unbiasedness proof in chain Ch 31 — the only addition is the conditional-expectation step that links $\hat A$ to the per-token success differential.

This result is the paper's anchor: it gives an objective benchmark (the ideal) against which *every other* on-policy distillation objective can be measured.

## 4. Distillation objectives have the same local structure

The paper shows that, at a single token, the gradient of any major on-policy distillation objective has the form
$$g_t^X(a) = w_t^X \cdot \bigl(\mathbf{1}[a = y_t] - \pi_\theta(a \mid s_t)\bigr) \tag{2}$$
for some scalar per-token weight $w_t^X$. The differences:

- **Reward-based (Dr. GRPO).** $w_t = \hat A$, an empirical estimate of the success-probability gap. Unbiased for the ideal.
- **Forward KL distillation (GKD; Agarwal et al., 2024).** $w_t = \pi_T(y_t \mid s_t^+)/\pi_\theta(y_t \mid s_t)$ (importance weight from teacher to student under the student's sampled token). The *teacher's* preference replaces the success-probability gap.
- **MiniLLM (reverse KL; Gu et al., 2023).** $w_t = \log \pi_T(y_t \mid s_t^+) - \log \pi_\theta(y_t \mid s_t)$ — the per-token teacher-student gap (compare to the SDAR formula).
- **ThinkingLab single-sample.** A near-identical reverse-KL single-sample weight.

Plugging (2) into the alignment score:
$$\mathrm{align}_t^X = \cos\bigl(g_t^{\mathrm{ideal}}, g_t^X\bigr) = \mathrm{sign}\bigl(w_t^X \cdot (p^\star(s_t \oplus y_t) - p^\star(s_t))\bigr).$$
This factors out the common $(\mathbf{1}[a=y_t] - \pi_\theta(a \mid s_t))$ direction — the alignment is determined entirely by whether the *sign of the teacher's per-token weight matches the sign of the true success gap*. Said cleanly: **the alignment score measures whether the teacher's per-token preference points in the right direction**, not how big a step it wants to take.

The paper's framework is thus a per-token sign agreement test.

## 5. Targeted-rollout algorithm for scalable estimation

Estimating $p^\star(s_t)$ for every $t$ in a long reasoning chain naively requires $O(T \cdot M)$ rollouts (where $M$ is samples per state for the success-probability MC estimate). The paper proposes an **exponential depth-window algorithm**:

```
budget B = number of rollouts allowed total
windows = [1, 2, 4, 8, ..., 2^k]   such that sum(windows) ≤ B
for window_size in windows:
    sample window_size completions from each of the
    O(T / sum_smaller_windows) anchor states (geometric coverage)
    compute MC estimate of p_star at each anchor
```

The geometric distribution of anchors gives a logarithmic spread of measurement points across $T$, so the estimator has roughly equal variance per "depth decade" rather than wasting budget on uniformly fine resolution.

Compute is $O(B)$ regardless of $T$. The price is variance: short chains get more samples per state; long chains get fewer per-state samples but more states. The paper argues this matches the actual signal density — early tokens in a reasoning chain commit to high-level strategy and so deserve more probability-resolution; later tokens are mostly bookkeeping.

## 6. The empirical experiment

**Setup.** Students: Qwen3-0.6B, Qwen3-1.7B. Tasks: BoolQ, MMLU, two harder math subsets. Teacher configurations (8): combinations of {self / external 32B} × {raw trace / summarised} × {1 correct / 1 correct + 1 wrong (contrastive)}. For each (student, task, configuration), compute the per-token gradient alignment score over a held-out rollout set, separating tokens by whether the rollout was *correct* or *incorrect*.

**Three findings (each falsifiable; each non-obvious):**

1. **Distillation gradients are reliable on failing rollouts, noisy on successful ones.** When the student is already on a correct path, the teacher's per-token sign agreement with the ideal collapses to near-random. When the student is failing, the teacher's signal is sharply aligned with the direction the student needs to move. *This is the paper's strongest universal claim.*

2. **Student capacity × context-design interaction.** Summarised teacher context *nearly doubles* alignment for Qwen3-1.7B but slightly hurts Qwen3-0.6B. External-32B teacher helps 0.6B on simple tasks but hurts on hard math (style mismatch). The **comprehensibility hypothesis**: the per-token signal is only useful if the student can parse the privileged context.

3. **No universal recipe.** Contrastive examples (correct + wrong) hurt on simple reasoning but help on hard math (a wrong example becomes contrastive signal); summarised contexts help simple, hurt hard. The optimal teacher shifts with question difficulty.

## 7. What's load-bearing vs. nice-to-have

**Load-bearing assumptions:**
- The reward is a binary, cheap-to-compute verifier. The whole framework collapses without it because $p^\star(s_t)$ becomes ill-defined.
- The per-token gradient structure (2) holds for the objectives studied. This is a *derived* fact — the paper proves it for the four objectives explicitly — but doesn't necessarily extend to objectives with non-linear weighting of $\nabla \log \pi$.
- The alignment score is a *sign-agreement* proxy, not a magnitude proxy. The paper acknowledges this implicitly — its claims are all qualitative.

**Nice-to-haves:**
- Pre-trained Qwen3 models. Almost any LM would work for the framework; Qwen3 is chosen for the size sweep.
- The 8-configuration grid. Could be 4 or 16; what matters is the cross-section.

## 8. Connection to prior studies in this notebook

- **[SDAR (Self-Distilled Agentic RL, arxiv 2605.15155)](https://github.com/pleyva2004/self-distilled-agentic-reinforcement-learning).** SDAR introduces a *gate* on the OPSD loss for agentic multi-turn settings, with the explicit assumption that teacher signal is asymmetrically trustworthy (positive gap = endorse, negative gap = unreliable). This paper provides the *measurement framework* under which the SDAR gate is principled: SDAR's gating is essentially a hard threshold on the per-token alignment proxy. Independent confirmation; the two papers compose.
- **chain [Ch 28 (RLHF/DPO)](https://github.com/pleyva2004/first-principles-to-llms/blob/main/chapters/ch28/content.md).** Same KL-regularised landscape; this paper is a per-token diagnostic over the same family.
- **chain [Ch 31 (PG/GRPO)](https://github.com/pleyva2004/first-principles-to-llms/blob/main/chapters/ch31/content.md).** Dr. GRPO sits in the GRPO lineage; the unbiased-estimator argument here is the same machinery as the GRPO group-baseline proof (chain Ch 31, Theorem "GRPO group baseline is asymptotically unbiased").
- **[Reinforcing Recursive Language Models (arxiv 2512.24601)](https://github.com/pleyva2004/reinforcing-recursive-language-models).** Recursive on-policy training also benefits from per-token measurement, though the RLM paper focuses on shared-policy advantage inheritance rather than per-token gating.
