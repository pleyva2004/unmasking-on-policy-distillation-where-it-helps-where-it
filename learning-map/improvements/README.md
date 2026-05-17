# Improvements Subgraph — 4 proposals

Four concepts (one per Stage-6 improvement proposal). Each is paired with a
validation mode (PROOF or MEASUREMENT) and a code witness.

```mermaid
flowchart TB
    classDef proof fill:#cfc,stroke:#272,color:#000;
    classDef measurement fill:#fec,stroke:#860,color:#000;

    I01["i01 finite-rollout bias (PROOF)"]:::proof
    I02["i02 soft alignment gate (MEASUREMENT)"]:::measurement
    I03["i03 cross-task transfer (MEASUREMENT)"]:::measurement
    I04["i04 alignment as constrained RL (PROOF)"]:::proof

    I01 --> I02
    I02 --> I04
    I03 --> I04

    click I01 "concepts/01-finite-rollout-bias.md"
    click I02 "concepts/02-soft-alignment-gate.md"
    click I03 "concepts/03-cross-task-teacher-transfer.md"
    click I04 "concepts/04-alignment-as-constrained-rl.md"
```

## Reading order

- i01 first: it quantifies the noise floor that bounds every other claim.
- i02 second: it converts the paper's *measurement* into a *training* intervention.
- i03 in parallel: addresses the no-universal-recipe finding without redesigning training.
- i04 last: gives i02 a principled rationale and adaptation rule for `alpha`.
