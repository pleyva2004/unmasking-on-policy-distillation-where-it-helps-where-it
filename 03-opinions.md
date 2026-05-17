# Opinions — Unmasking On-Policy Distillation

> Your raw reactions. The skill does not fabricate these. Fill each section in your own voice; the case study in Stage 5/6/7 will weave them in.

---

## 1. What did you find most surprising?

(Was there a result, framing, or assumption that flipped your prior? What had you expected the paper to find, and where did it diverge? "Distillation is reliable on failing rollouts" is a non-obvious empirical claim — does that match or contradict your intuition?)

<...>

---

## 2. Where would this break in practice?

(Push the framework. The "ideal gradient" assumes a binary verifier — what happens for chat, long-form reasoning, or reward-modelled tasks? What about settings where success probability is itself a learned approximation? Where does the per-token sign-agreement story collapse?)

<...>

---

## 3. What single experiment would falsify the central claim?

(The central claim: "the gradient alignment score predicts whether a distillation configuration will help vs hurt downstream training." Design one experiment — protocol, models, dataset, metric, predicted outcome — that, if it went the other way, would refute the framework. Be specific about what would constitute refutation.)

<...>

---

## 4. What would you do differently?

(If you were on the author team, what would you have measured, ablated, or framed differently? Could be a missing baseline, a missing visualization, a missing connection to prior work, or a different way to organize the empirical section. Or: should the framework be packaged as a training-time loss instead of an offline diagnostic?)

<...>

---

## (Optional) 5. Connection to your own work

(Does the framework apply to something you're already thinking about? E.g. the SDAR gating story, or the chain Ch 31 GRPO chapter, or any RL fine-tuning you've done. Where would the alignment score have changed a decision you already made?)

<...>
