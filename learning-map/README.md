# Learning Map — Unmasking On-Policy Distillation

This learning map decomposes the Armandpour et al. (2026) paper "Unmasking
On-Policy Distillation: Where It Helps, Where It Hurts, and Why" into a graph
of concepts that can be studied independently. Every concept has a paired
`.md` write-up and `.py` runnable example.

## Skill-level entry points

| Entry point | Start here | Target reader |
|-------------|------------|---------------|
| Conceptual overview | [`tour.md`](tour.md) | Anyone (~45 min read) |
| Quick code tour | `paper/code/06-alignment-score.py` then `improvements/code/02-soft-alignment-gate.py` | Engineer (15 min) |
| Mathematical deep dive | `paper/concepts/03-ideal-per-token-gradient.md` -> 04 -> 05 -> 06 | Theorist |
| Empirical-claims sketch | `paper/concepts/09-failing-rollout-reliability.md` -> 10 -> 11 -> 12 | Empiricist |
| Improvements pipeline | `improvements/` (all 4 nodes) | Researcher with own ideas |

## Combined graph

```mermaid
flowchart LR
    %% Foundations (gray)
    classDef foundation fill:#ddd,stroke:#666,color:#000;
    classDef paper fill:#cde,stroke:#147,color:#000;
    classDef improvement fill:#fcd,stroke:#933,color:#000;

    F19["F19 — probability measures"]:::foundation
    F25["F25 — expectation"]:::foundation
    F14["F14 — gradient/Jacobian"]:::foundation
    F37["F37 — cross-entropy"]:::foundation
    F38["F38 — KL divergence"]:::foundation

    click F19 "https://github.com/pleyva2004/math-foundations/blob/main/concepts/19-probability-measures/README.md"
    click F25 "https://github.com/pleyva2004/math-foundations/blob/main/concepts/25-expectation/README.md"
    click F14 "https://github.com/pleyva2004/math-foundations/blob/main/concepts/14-gradient-jacobian/README.md"
    click F37 "https://github.com/pleyva2004/math-foundations/blob/main/concepts/37-cross-entropy/README.md"
    click F38 "https://github.com/pleyva2004/math-foundations/blob/main/concepts/38-kl-divergence/README.md"

    %% Paper graph
    P01[p01 token-level MDP]:::paper
    P02[p02 success probability]:::paper
    P03[p03 ideal gradient]:::paper
    P04[p04 Dr. GRPO unbiased]:::paper
    P05[p05 local structure]:::paper
    P06[p06 alignment score]:::paper
    P07[p07 targeted rollout]:::paper
    P08[p08 teacher configs]:::paper
    P09[p09 failing reliability]:::paper
    P10[p10 capacity x context]:::paper
    P11[p11 comprehensibility]:::paper
    P12[p12 no universal recipe]:::paper

    F19 --> P01
    F25 --> P01
    F25 --> P02
    F14 --> P03
    F37 --> P05
    F38 --> P05
    P01 --> P02 --> P03 --> P04 --> P05 --> P06
    P02 --> P07
    P06 --> P08 --> P09 --> P10 --> P11 --> P12
    P10 --> P12

    %% Improvements graph
    I01[i01 finite-rollout bias]:::improvement
    I02[i02 soft alignment gate]:::improvement
    I03[i03 cross-task transfer]:::improvement
    I04[i04 alignment as constrained RL]:::improvement

    P02 --> I01
    P07 --> I01
    P06 --> I02
    P09 --> I02
    P08 --> I03
    P12 --> I03
    I02 --> I04
    F38 --> I04
    I03 --> I04
```

## Layout

```
learning-map/
  manifest.json             union of paper + improvements graphs
  README.md                 this file
  tour.md                   ~1500-word reader's tour
  tour.tex                  standalone-compilable LaTeX
  tour.ipynb                Jupyter notebook with imported measure()
  paper/
    README.md               paper subgraph + DAG
    concepts/01..12.md
    code/01..12.py
  improvements/
    README.md               improvements subgraph + DAG
    concepts/01..04.md
    code/01..04.py
```
