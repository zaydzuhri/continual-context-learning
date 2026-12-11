# In-batch learning across training steps

2026-12-10. The goal: in-batch learning at about the cost of plain training (time and memory), with a model that
consolidates text better with a plain SGD step at test time. Setup: 384 × 6, all linear weights plastic (the 4
attention projections and the 3 MLP matrices of all 6 blocks, 42 matrices), mixed group sizes (1, 2, 4, 8 windows of
one file per group), 24k steps, pycode_tok.

This is the clean summary. The full log of the day (every idea tried, with its maths and results) is
[archive/ACROSS_STEPS_LOG_2026-12-10.md](archive/ACROSS_STEPS_LOG_2026-12-10.md). The code of the ideas that did not
make it is in `$SCRATCH/continual-context-learning/archive/before_cleanup_2026-12-10`.

## Terms

- **Writers / readers:** in every group (G consecutive windows of one file), the first windows write (their gradient
  is the step) and the later windows read (they run at the weights after the step).
- **Δ_same, Δ_unrel:** the change of the loss after one step on a file's first window(s), on the file's later windows
  and on windows of other files. The evaluation picks the step size (a multiple of the learned step sizes) with the
  best Δ_same among those with Δ_unrel ≤ 0.001.
- **Loss after:** base loss + Δ_same (one write window).
- **Stream evaluation:** 8 streams of 16 files × 4 windows; after every window one step on it, the weights carried
  on; each window is scored before its own step. Reported: the mean loss over all windows at the best step size.
- **Decay (test time):** before every step, W ← W₀ + λ (W − W₀), W₀ the trained weights. With this, every step is one
  SGD step on the loss plus an L2 penalty toward the trained weights, (1 − λ) / (2η) ‖W − W₀‖² (the "L2-SP"
  regularizer of fine-tuning, Li, Grandvalet & Davoine 2018). It keeps the damage of many steps bounded.

## The method (`--objective bucket`, objective.bucket_loss)

Every training step, with a batch of B windows:

1. Split every group: the first windows (a share `--write_frac` of the group) are this step's writers; the rest are
   kept and become the readers of the next training step. Groups of 1 window have no step (their windows train plainly).
2. Readers (the kept windows of the previous batch) run at W − η A, where A is the summed gradient of all writers' own
   losses at the previous training step. Their loss trains W at those weights (first-order MAML, with the inner step on
   all writers of the batch at once: the "one bucket").
3. Writers run at W. Their gradient trains W and is the next A.

This is two plain passes of half the batch each: the plastic weights are moved in place for the readers' pass and
restored for the writers' pass, so both run through the compiled blocks. The extra cost is A and one copy of the
plastic weights. Peak memory is lower than plain training because each pass is smaller than the batch.

**Per-unit step sizes (`--unit_eta`).** Besides the step size η_m per matrix, a learned scale per output unit (a_m) and
per input unit (b_m): the step of matrix m is η_m (a_m b_mᵀ) ⊙ A_m. These are per-parameter learning rates as in
Meta-SGD (Li et al. 2017), factorized, i.e. a learned diagonal preconditioner on both sides of the step. They are
learned in log space from 1, with first-order gradients from the same elementwise product as η's (d loss / d log a_i =
−η Σ_j R_ij G_ij, d loss / d log b_j = −η Σ_i R_ij G_ij, R the step as read and G the readers' gradient). At test time
they are fixed: the step is still one plain SGD step, with these learned rates (objective.apply_step).

What they learn (inbatch/unit_scale_stats.py): the input-side scales fall steeply with the second moment of the input
feature (slope of log b against log E[u²] of −1 to −3), so the step is nearly switched off on the few input features with
very large second moments. It is a diagonal whitening of the inputs, learned by in-batch learning. Training only these
scales on a plain model does not help (loss after 1.925); the base weights have to be trained with them.

## Results

384 × 6, all linear weights plastic, mixed group sizes, 24k steps. Mean over seeds. Time and memory: the training
steps only, measured together on one A100 (inbatch/tests/timing.sh), relative to plain training.

| config | seeds | base loss | Δ_same, 1 window | Δ_same, 4 windows | loss after | stream | stream, decay 0.8 | step time | peak memory |
|---|---|---|---|---|---|---|---|---|---|
| **bucket, per-unit step sizes, a quarter writing** | 3 | 1.949 | −0.118 | −0.200 | **1.831** | 1.828 | **1.801** | 1.17× | 3.57 GB (0.82×) |
| bucket, per-unit step sizes (halves) | 3 | 1.945 | −0.105 | −0.168 | 1.841 | 1.838 | **1.800** | 1.18× | 2.78 GB (0.64×) |
| bucket, a quarter writing | 3 | 1.959 | −0.116 | −0.194 | 1.844 | 1.844 | 1.812 | 1.14× | ≈3.5 GB (not timed) |
| bucket (halves) | 3 | 1.955 | −0.103 | −0.180 | 1.852 | 1.848 (s1) | 1.807 (s1) | 1.14× | 2.72 GB (0.63×) |
| two-pass `keys` (the earlier method) | 1 | 1.955 | −0.080 | −0.115 | 1.875 | 1.856 | 1.810 | 7.8× | 18.8 GB (4.3×) |
| two-pass `keys` without its plain term | 1 | 1.955 | −0.089 | −0.133 | 1.866 | 1.851 | 1.805 | 7.8× | 18.8 GB (4.3×) |
| plain training, 42 learned step sizes | 1 | 1.950 | −0.044 | −0.072 | 1.906 | 1.909 | 1.888 | 1.00× | 4.33 GB |

- The best configs beat two-pass `keys` on the one-step evaluation (1.831 against 1.866 to 1.875) at about one
  seventh of its step time and a fifth of its memory.
- On the stream evaluation with test-time decay, the gap to `keys` is small (1.800 against 1.805 to 1.810); the decay
  helps every model, and the gap to plain training stays about 0.09.
- The per-unit step sizes also make the seeds agree much more closely (base loss ± 0.004 to 0.007 against ± 0.010 to
  0.020 without them).
- Weak point: over chains of 16 files without decay, the damage to unrelated text builds up (+0.04 to +0.06 at the
  learned step sizes). The decay is the fix at test time.

## What did not help (details in the archived log)

At 384 × 6 with all linear weights plastic, loss after (one window), against the bucket results above:

- The pipeline with mixed reads (the attention form, readers read their own file's step plus one other file's):
  1.878, at 2.5 times the step time of plain training and 2.2 times its memory.
- The lookahead (the whole batch at the moved weights, 1.04 times plain): 1.875, 1.863 with centered plastic
  matrices. The bucket with centered plastic matrices: 1.865; with ReGLU MLPs: 1.866.
- Several buckets (1.861), the kept step decayed over training steps (1.856 to 1.900), one writer in 8 windows
  (1.870), the expected step removed from the read (no clear effect), groups of 2, 4, 8 only (1.8465 with per-unit
  step sizes).
- A learned input-side matrix of the step on top of the per-unit step sizes (meta-curvature style): 1.834 against
  1.831, at 1.27 times plain.
- A plastic output layer (an SGD step on lm_head too, probed at evaluation): no gain at any step size.
- Side note, not followed (the test-time step stays plain SGD): at evaluation only, a K-FAC step gives 30 to 100% more
  gain at the same damage than the plain step, for every model.

## How to run

```bash
# the best config (3 seeds in inbatch/runs.sh)
python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 \
    --group_by file --plastic_blocks 6 --plastic_attention --objective bucket --unit_eta --write_frac 0.25 --seed 1
# the stream evaluation with test-time decay
python -m inbatch.stream_eval --run_dir $SCRATCH/continual-context-learning/inbatch_runs/<run> --decays 1,0.95,0.9,0.8,0.6
# checks (float64) and timing
python -m inbatch.tests.check_bucket
bash inbatch/tests/timing.sh 384 6 6
```
