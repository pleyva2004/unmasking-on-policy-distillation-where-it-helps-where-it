# Stage 6 prototypes — Unmasking On-Policy Distillation

This directory contains two minimal numpy prototypes that operationalise the
Stage 6 proposals in `../05-improvements.tex`. Both run in well under 30 seconds
on a single CPU core.

## Files

| File | Purpose | Proposal | Output |
|---|---|---|---|
| `soft-alignment-gate.py` | Train three OPSD variants (ungated, hard SDAR-style gate, soft sigmoid gate) on the same toy 4-step token MDP; compare final reward and gate-fire rate. | Section 2 of `05-improvements.tex` | `measure()` dict |
| `cross-task-transfer.py` | Score three teacher variants by mean alignment on three different "tasks" (three different target trajectories); compute within-task vs cross-task Pearson correlation of the teacher-rank vectors. | Section 3 of `05-improvements.tex` | `measure()` dict |

## Run

```bash
pip install -r requirements.txt
python3 soft-alignment-gate.py
python3 cross-task-transfer.py
```

Each script prints its `measure()` dict and a short interpretation table.

## Expected output (deterministic, seed=0)

### `soft-alignment-gate.py`

```
ungated_reward / hard_gated_reward / soft_gated_reward      (probabilities in [0,1])
gate_fire_rate_hard / gate_fire_rate_soft                   (fractions in [0,1])
```

Operational reading: the soft gate's fire rate sits strictly between the hard
gate's (0/1 indicator) and the ungated case (always 1.0). If the teacher signal
is unreliable on some tokens, hard-gating should beat ungated; soft-gating
should match or beat both because it preserves a small information flow on
ambiguous tokens.

### `cross-task-transfer.py`

```
within_task_corr   : Pearson correlation between split-half teacher rankings of the same task.
cross_task_corr    : Pearson correlation between the full teacher rankings of disjoint tasks.
transfer_gap       : within - cross. Small means the probe is portable.
```

If `transfer_gap` is near zero the alignment ranking transfers between tasks
and can be measured on a probe and re-used. A large gap implies the optimal
teacher configuration is task-bound — consistent with the paper's
``no universal recipe'' finding.

## Convention

These prototypes are deliberately stripped to the smallest object that lets
the comparison run. The full apparatus (real models, real tasks, real Monte
Carlo) is several orders of magnitude larger; the goal here is to exercise
the *measurement contract* of `measure()` and confirm the geometric story.
