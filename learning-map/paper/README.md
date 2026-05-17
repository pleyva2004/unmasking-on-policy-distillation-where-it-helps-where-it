# Paper Subgraph — Unmasking On-Policy Distillation

12 concept nodes; the spine runs from MDP framing through the alignment score,
then through the four headline empirical claims.

```mermaid
flowchart TB
    classDef novice fill:#e8f4ff,stroke:#147,color:#000;
    classDef intermediate fill:#cde,stroke:#147,color:#000;
    classDef advanced fill:#9bd,stroke:#036,color:#000;

    P01["p01 token-level MDP"]:::novice
    P02["p02 success probability"]:::novice
    P03["p03 ideal per-token gradient"]:::intermediate
    P04["p04 Dr. GRPO unbiased"]:::intermediate
    P05["p05 distillation local structure"]:::intermediate
    P06["p06 alignment score"]:::intermediate
    P07["p07 targeted rollout"]:::intermediate
    P08["p08 teacher configurations"]:::novice
    P09["p09 failing rollout reliability"]:::intermediate
    P10["p10 capacity x context"]:::advanced
    P11["p11 comprehensibility hypothesis"]:::advanced
    P12["p12 no universal recipe"]:::advanced

    P01 --> P02 --> P03 --> P04 --> P05 --> P06
    P02 --> P07
    P06 --> P08
    P06 --> P09
    P08 --> P09
    P09 --> P10
    P10 --> P11
    P10 --> P12
    P11 --> P12

    click P01 "concepts/01-token-level-mdp.md"
    click P02 "concepts/02-success-probability.md"
    click P03 "concepts/03-ideal-per-token-gradient.md"
    click P04 "concepts/04-dr-grpo-unbiasedness.md"
    click P05 "concepts/05-distillation-local-structure.md"
    click P06 "concepts/06-alignment-score.md"
    click P07 "concepts/07-targeted-rollout-algorithm.md"
    click P08 "concepts/08-teacher-configurations.md"
    click P09 "concepts/09-failing-rollout-reliability.md"
    click P10 "concepts/10-capacity-context-interaction.md"
    click P11 "concepts/11-comprehensibility-hypothesis.md"
    click P12 "concepts/12-no-universal-recipe.md"
```

## How to read

1. Start at p01 if MDPs as a framing are new; otherwise jump to p02.
2. p03 -> p04 is the central derivation (ideal gradient and its unbiased estimator).
3. p05 -> p06 generalises across objectives.
4. p07 is the practical algorithm; p08-p12 are the empirical story.
