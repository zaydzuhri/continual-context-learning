# In-batch learning: analyses in progress

This file keeps track of the questions we are working on with the token-level setup, the runs that answer each one,
and what we know so far. It is updated when runs finish or a new question comes up. How the method works is in
[IN_BATCH_LEARNING.md](IN_BATCH_LEARNING.md). The earlier character-level results are in
[IN_BATCH_LEARNING_RESULTS.md](IN_BATCH_LEARNING_RESULTS.md).

Last updated: 2026-12-09, late evening.

## Setup

- Data: Python files tokenized with the DeepSeek-Coder tokenizer. `pycode_tok` has 413M training tokens. `pycode_tok_1b`
  has the same files plus more, 1.03B training tokens. Both have the same held-out files, from held-out repositories
  (tune: 467 files, report: 382 files).
- Model: 6 layers, width 384, 6 heads, 38.8M parameters. Batches of 64 windows of 256 tokens.
- Training length: 24k steps (393M tokens, on `pycode_tok`) or 48k steps (786M tokens, 0.76 epochs of `pycode_tok_1b`).
- GPUs: A100 or better.
- Evaluation: one SGD step on n_A windows of a held-out file, then the change in loss on other windows of the same file
  (Δ_same) and on windows of unrelated files (Δ_unrel, the damage). The main number is the best Δ_same with
  Δ_unrel ≤ 0.001, at n_A = 4, on the report files. Below this is called "matched damage". Base loss is the loss on the
  same windows before the step.

## What the run names mean

| Part of the name | Meaning |
|---|---|
| plain | normal next-token training |
| keys | in-batch training, the training gradient flows through the inputs of the step's matrices (the keys) but not through the backward-pass errors |
| exact | in-batch training, the training gradient also flows through the backward-pass errors (second derivatives) |
| file, random | groups of windows from one file, or windows from different random files |
| mixG, G8 | the group size is drawn from 1, 2, 4, 8 every step, or is always 8 |
| allblocks | the MLPs of all 6 blocks take the step (otherwise the top 3) |
| attn | the attention projections (query, key, value, output) of those blocks take the step too |
| learnedeta | a plain model with its weights frozen, only its 9 per-matrix step sizes trained with the in-batch objective (1000 steps, same-file groups) |
| relearned_eta | the same step-size-only training on an in-batch model, with its step sizes started again from 0.001 |
| 48k | 48k training steps (no suffix: 24k) |

The 24k runs keep their older folder names: `T_M0_plain` is plain, `T_M1_file` is keys_file_mixG, `T_C_G8_exact` is
exact_file_G8, `T_M1_random` is keys_random_mixG and `T_C_G8_exact_random` is exact_random_G8.

## Data orders

Runs with the same seed, grouping and group sizes see exactly the same batches. The 48k runs (all seed 1) use three data
orders:

| Data order | Different files per batch | Runs |
|---|---|---|
| same-file groups, size drawn from 1, 2, 4, 8 | 30 on average | plain_48k, keys_file_mixG_48k, keys_file_mixG_allblocks_48k |
| same-file groups, always size 8 | 8 | plain_file_G8_48k, keys_file_G8_48k, exact_file_G8_48k |
| random groups, size drawn from 1, 2, 4, 8 | 64 | plain_random_mixG_48k, keys_random_mixG_48k |

## Questions

### 1. How much of the gain over plain comes from having one step size per matrix?

The plain models were evaluated with one step size for all 9 plastic matrices. The in-batch models learn one step size
per matrix during training. To separate the two, we train only the step sizes of the frozen plain models.

Runs:
- plain_learnedeta_s1–s3 (24k): done.
- plain_learnedeta_48k_s1: done (results under question 4).
- keys_file_mixG_relearned_eta_s1: done. It checks that 1000 steps of step-size-only training find step sizes as
  good as the ones learned during full training. They are: −0.114 with the step sizes learned again, against −0.113 with
  the step sizes from full training. So the plain control with learned step sizes is not too weak.

So far (24k, matched damage, n_A = 4, 3 seeds except where marked):

| Model | Base loss | Δ_same | Loss after the step |
|---|---|---|---|
| plain, one step size for all 9 matrices | 1.950 | −0.002 | 1.948 |
| plain, step size per matrix learned | 1.950 | −0.052 | 1.898 |
| keys_file_mixG | 1.948 | −0.113 | 1.836 |
| exact_file_G8 | 2.035 | −0.165 | 1.870 |
| keys_random_mixG (1 seed) | 1.916 | −0.013 | 1.903 |
| exact_random_G8 (1 seed) | 1.936 | −0.018 | 1.919 |

Most of the earlier 50–100× gap comes from the step sizes: learning them makes the plain model 33× better. Training the
weights with the in-batch objective adds another 2.2× (keys) and 3.2× (exact). The step sizes learned on the plain
models are very uneven: the down projection of the top block gets about 0.0001 in every seed, while the down
projections of the two lower plastic blocks get between 0.2 and 2.

### 2. Is the random-group control fair?

The random-group models learned their step sizes on random groups, where a step does not help the other windows, so
their step sizes may be wrong for same-file text. Their Δ_same (−0.013, −0.018) is below the plain model with learned
step sizes (−0.052), which could be this.

Runs: keys_random_mixG_relearned_eta_s1 and exact_random_G8_relearned_eta_s1 (24k models, step sizes learned again
with same-file groups): done.

Answer: with step sizes learned on same-file groups, the random-group models get −0.047 (keys) and −0.059 (exact), close
to the plain model with learned step sizes (−0.052). So in-batch training with random groups does about as much as plain
training. The gain of the same-file runs comes from the same-file groups.

### 3. Where do base-loss differences come from?

At 24k, exact_file_G8 had a 0.085 higher base loss than plain, and the random-group runs had a lower base loss than plain.
The likely cause is how many different files a batch contains: windows of one file are similar, so a batch with fewer
files carries less information. The 48k validation losses (same fixed validation windows for every run) at step 15000
are ordered by files per batch:

| Run | Different files per batch | Validation loss |
|---|---|---|
| keys_random_mixG_48k | 64 | 2.041 |
| keys_file_mixG_48k | 30 on average | 2.097 |
| plain_48k | 30 on average | 2.105 |
| keys_file_G8_48k | 8 | 2.165 |
| exact_file_G8_48k | 8 | 2.198 |

Answer (48k, validation loss at the end of training, the same fixed validation windows for every run):

| Data order | Different files per batch | plain | keys |
|---|---|---|---|
| random groups, size 1–8 | 64 | 1.8305 | 1.8309 |
| same-file groups, size 1–8 | 30 on average | 1.8647 | 1.8630 |
| same-file groups, size 8 | 8 | 1.9152 | 1.9080 (exact: 1.9239) |

On the same batches, keys and plain end at the same loss (within 0.007). So the base-loss differences between runs come
from the batches: the fewer different files in a batch, the worse the model. The in-batch objective with keys gradients
costs nothing. The base loss on the report files says the same (plain against keys: 1.844 and 1.844 with random groups, 1.872 and
1.873 with same-file groups of 1–8, 1.928 and 1.919 with same-file groups of 8).

Exact gradients cost a little on their own: exact_file_G8_48k ends 0.009 above plain and 0.016 above keys on the same
batches (validation loss), and 0.007 and 0.016 above them in base loss on the report files (1.935 against 1.928 and
1.919). Most of exact's 0.085 gap at 24k was the groups of 8.

Runs: a plain run for every data order (plain_48k, plain_random_mixG_48k, plain_file_G8_48k). Each in-batch run is
compared with the plain run on the same batches:
- keys or exact against plain on the same batches: the cost of the in-batch objective itself.
- exact_file_G8_48k against keys_file_G8_48k: the cost of exact gradients compared with keys.
- the plain runs against each other: the cost of the batches.

### 4. Does the effect hold or grow with twice the training?

Runs: plain_48k, keys_file_mixG_48k, keys_file_G8_48k, exact_file_G8_48k, keys_random_mixG_48k and the 48k controls,
compared with the 24k runs. All done.

So far (matched damage, n_A = 4, 48k runs 1 seed, 24k runs 3 seeds where available):

| Model | Δ_same 24k | Δ_same 48k | Base loss 48k | Loss after the step 48k |
|---|---|---|---|---|
| plain, one step size | −0.002 | −0.001 | 1.872 | 1.871 |
| plain, step size per matrix learned | −0.052 | −0.042 | 1.872 | 1.830 |
| keys_file_mixG | −0.113 | −0.127 | 1.873 | 1.746 |
| keys_file_G8 | (not run) | −0.165 | 1.919 | 1.754 |
| exact_file_G8 | −0.165 | −0.166 | 1.935 | 1.769 |
| keys_file_mixG_allblocks (all 6 MLPs) | (not run) | −0.134 | 1.866 | 1.732 |
| keys_random_mixG (its own step sizes) | −0.013 | −0.007 | 1.844 | 1.837 |

With twice the training, the plain model with learned step sizes gets a smaller benefit from the step (−0.052 to −0.042)
and keys_file_mixG a larger one (−0.113 to −0.127), so the ratio between them grows from 2.2× to 3.0×. In the 48k
in-batch models, the learned step size of one matrix, the down projection of the middle plastic block, is far larger
than the others: 16 in keys_file_mixG_48k (the next largest is 1.3) and 22 in keys_file_G8_48k (the others are at most
0.03). Step sizes of different matrices are not directly comparable, since their gradients have different sizes.

### 5. Does it work when the MLPs of all 6 blocks take the step?

Every token-level run so far used the top 3 blocks. The goal is to have this work when all weights take the step.

Runs:
- keys_file_mixG_allblocks_48k: done (it was preempted once and resumed from its checkpoint). −0.134 at matched damage,
  n_A = 4 (−0.127 with the top 3 blocks), base loss 1.866 (plain on the same batches: 1.872). The lowest loss after the
  step of all 48k runs (1.732). 2.2× the plain model with learned step sizes for the same 18 matrices (−0.062).
- plain_learnedeta_allblocks_48k_s1: the plain 48k model with learned step sizes for all 6 blocks. Done: −0.062 at
  matched damage, n_A = 4 (−0.042 with the top 3 blocks).
- eval_plain_48k_allblocks: the plain 48k model evaluated with all 6 blocks and one step size (written to
  eval_allblocks.json in the plain_48k folder). Done: −0.001, the same as with the top 3 blocks.

### 6. How do keys and exact differ?

Answered in part by `inbatch/tests/check_first_order.py` (float64, tiny model). To first order in the step size, all
three gradient options push the weights in the same direction: toward larger inner products between the gradients of
windows of the same group. exact pushes exactly twice as hard as first_order, and keys 1.25–1.28 times as hard. The
differences come from the step size itself and from higher-order terms. See section 8 of IN_BATCH_LEARNING.md. The
base-loss part of this question is in question 3.

At 48k on the same batches (same-file groups of 8), exact and keys give the same Δ_same at matched damage (−0.166 and
−0.165 at n_A = 4, −0.203 and −0.202 at n_A = 16), while exact has a 0.016 higher base loss and takes twice as long per
step. At 24k exact_file_G8 (−0.165) looked better than keys_file_mixG (−0.113), but keys with groups of 8 was not run at
24k, and at 48k the groups of 8 alone explain that difference (keys: −0.127 with groups of 1–8, −0.165 with groups of 8).

### 7. Does it work when the attention projections take the step too?

The goal is to have the step update all linear weights of the transformer except the embeddings and the output layer.
`--plastic_attention` makes the query, key, value and output projections of every plastic block take the step too
(7 matrices per block, 42 with all 6 blocks).

Runs (keys, same-file groups of 1–8, seed 1):
- keys_file_mixG_allblocks_attn_s1 (24k): the same batches as T_M0_plain_s1 and T_M1_file_s1.
- keys_file_mixG_allblocks_attn_48k_s1: the same batches as plain_48k_s1 and keys_file_mixG_allblocks_48k_s1 (all 6
  MLPs, no attention), so the two 48k runs differ only in the attention projections.
- plain_learnedeta_allblocks_attn_s1 and plain_learnedeta_allblocks_attn_48k_s1: the plain models with learned step
  sizes for the same 42 matrices.

Status: the float64 tests pass with plastic attention (1 and 2 plastic blocks), and a 60-step smoke run trains and
evaluates. With all 6 blocks, a step takes 0.22 s with the attention projections and 0.15 s without them (A100, mixed
group sizes), and 19 GB. All four runs are submitted.

The plain controls are done (matched damage, n_A = 4): with learned step sizes for all 42 matrices, −0.072 at 24k
(−0.052 for the top 3 MLPs) and −0.061 at 48k (−0.062 for all 6 MLPs, −0.042 for the top 3 MLPs). So for the plain
48k model, the attention projections add nothing beyond the 6 MLPs.

keys_file_mixG_allblocks_attn_s1 (24k) is done. Seed 1 on the same batches, report files, n_A = 4:

| Model | Δ_same, matched damage | Δ_same, Δ_unrel ≤ 0.005 | Base loss | Loss after the step (matched damage) |
|---|---|---|---|---|
| plain, step sizes learned for the 42 matrices | −0.072 | −0.104 | 1.950 | 1.878 |
| keys, top 3 MLPs (T_M1_file_s1) | −0.110 | −0.182 | 1.944 | 1.834 |
| keys, all 6 blocks with attention | −0.115 | −0.192 | 1.955 | 1.840 |

So at 24k it trains stably and gives the same benefit as the top 3 MLPs at matched damage (a little more at larger
damage), but its base loss is 0.011 higher, so the loss after the step is 0.006 higher. It is 1.6× the plain model
with learned step sizes for the same 42 matrices (the top 3 MLPs: 2.1×). The learned step sizes of the attention
projections are small (at most 0.07) except the query and key of the first block (0.13 and 0.11). The largest is the
down projection of block 4 (5.4), as in the other runs. Step sizes of different matrices are not directly comparable.
A step takes 0.22 s and 19 GB (top 3 MLPs: 0.14 s, 12.5 GB). At 24k there is no keys run with all 6 MLPs and no
attention, so the 24k run cannot separate the attention projections from the extra blocks; the 48k run can.

## Ideas not run yet

- One forward and one backward pass per step: order the data so that consecutive batches contain windows of the same
  files, run the forward pass with the plastic weights moved by −η times the previous step's gradient, and update the
  unmoved weights. This gives the first_order gradient at about the cost of plain training, for all weights.
- Mixing random-group batches into same-file training, or larger batches, to get back the batch diversity, if question 3
  confirms that the batches cause the base-loss cost.

## Done

- The 24k in-batch models re-evaluated with step-size multipliers down to 0.03 (eval_lowmult.json). The matched-damage
  numbers did not change. It only fixed the table at the chosen step size, where one keys seed had no setting within
  the damage budget.
- The 24k plain models re-evaluated with absolute step sizes down to 1e-5 (eval_lowgrid.json).

## How to get the numbers

The 24k runs:

    .venv/bin/python -m inbatch.summarize --configs T_M0_plain T_M1_file T_C_G8_exact T_M1_random T_C_G8_exact_random \
        plain_learnedeta keys_file_mixG_relearned_eta keys_random_mixG_relearned_eta exact_random_G8_relearned_eta \
        --eval eval_lowmult.json,eval_lowgrid.json,eval.json --baseline T_M0_plain

The 48k runs (the plain model with all 6 blocks: `--configs plain_48k --eval eval_allblocks.json`):

    .venv/bin/python -m inbatch.summarize --configs plain_48k keys_file_mixG_48k keys_file_G8_48k keys_random_mixG_48k \
        plain_learnedeta_48k plain_learnedeta_allblocks_48k --baseline plain_48k

The run commands are in `inbatch/runs.sh`. The runs are in `$SCRATCH/continual-context-learning/inbatch_runs`.
