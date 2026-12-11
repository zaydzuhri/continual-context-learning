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

keys_file_mixG_allblocks_attn_48k_s1 is done. Seed 1 on the same batches as the other 48k runs, report files:

| Model (48k) | Base loss | Δ_same, n_A = 1, Δ_unrel ≤ 0.001 | n_A = 1, ≤ 0.005 | n_A = 4, ≤ 0.001 | n_A = 4, ≤ 0.005 | s/step |
|---|---|---|---|---|---|---|
| plain | 1.872 | −0.000 | −0.000 | −0.001 | −0.001 | 0.026 |
| plain, learned step sizes, all 6 MLPs | 1.872 | −0.039 | −0.047 | −0.062 | −0.096 | |
| plain, learned step sizes, 42 matrices | 1.872 | −0.038 | −0.046 | −0.061 | −0.094 | |
| keys, top 3 MLPs | 1.873 | −0.082 | −0.117 | −0.127 | −0.199 | 0.090 |
| keys, all 6 MLPs | 1.866 | −0.085 | −0.121 | −0.134 | −0.206 | 0.136 |
| keys, all 6 blocks with attention | 1.872 | −0.085 | −0.125 | −0.131 | −0.207 | 0.215 |

At 48k, making the attention projections plastic too gives the same benefit as the 6 MLPs alone (within ±0.004), and
the base loss is 0.006 higher (1.872, the plain model's). So, as for the plain model, the attention projections add
nothing measurable beyond the MLPs on this data, and they cost 1.6× the step time. They do not hurt either. Using all
linear weights as the default is still fine if the reason is simplicity (one rule for every linear layer), but on this
evidence the MLPs carry the effect.

### 8. What happens with several SGD steps on the same text at test time?

The models are trained for one step. At deployment one may want to step on a text until it is learned. `inbatch/multistep.py`
takes K = 1, 2, 4, ..., 32 plain SGD steps on the same write windows (each at the weights the previous steps reached,
the same rule as the one-step evaluation), with a per-step size of m times the trained step sizes
(m = 1/16, 1/8, 1/4, 1/2, 1), on the same files and windows as the one-step evaluation (report files). After every K it
measures the change in loss on the write windows themselves (Δ_write, how well the text is memorized), Δ_same, Δ_ident
and Δ_unrel. Summary: `python -m inbatch.summarize_multistep --runs <names>`. In the terms of the knowledge-editing
literature, Δ_write is reliability (efficacy), Δ_same and Δ_ident are generalization, Δ_unrel is locality.

Matched damage, n_A = 1 (one window), report files. "1 step" is the best single step (the one-step evaluation's finer
grid), "≤ 32 steps" the best over every per-step size and K:

| Model | Δ_same, 1 step, Δ_unrel ≤ 0.001 | ≤ 32 steps | 1 step, Δ_unrel ≤ 0.005 | ≤ 32 steps |
|---|---|---|---|---|
| plain, one step size (24k) | −0.001 | −0.003 | −0.001 | −0.010 |
| plain, learned step sizes, top 3 MLPs (24k) | −0.035 | −0.041 | −0.047 | −0.074 |
| keys_file_mixG, top 3 MLPs (24k) | −0.071 | −0.075 | −0.112 | −0.136 |
| plain, learned step sizes, 42 matrices (24k) | −0.044 | −0.053 | −0.052 | −0.091 |
| keys_file_mixG_allblocks_attn (24k) | −0.080 | −0.082 | −0.121 | −0.144 |
| plain, learned step sizes, all 6 MLPs (48k) | −0.039 | −0.047 | −0.047 | −0.080 |
| keys_file_mixG_allblocks (48k) | −0.085 | −0.089 | −0.121 | −0.140 |
| keys_file_G8 (48k) | −0.099 | −0.106 | −0.141 | −0.156 |
| exact_file_G8 (48k) | −0.104 | −0.111 | −0.151 | −0.164 |

What we see:
- Several steps on the same window help, but little at tight damage: 3–7% for the in-batch models and 10–22% for the
  plain models with learned step sizes at Δ_unrel ≤ 0.001. At Δ_unrel ≤ 0.005 the gain is 9–21% for the in-batch models
  and 44–75% for those plain models.
- The in-batch models stay ahead with several steps. Against the plain model with learned step sizes on the same
  matrices, at Δ_unrel ≤ 0.001: 1.8 times (top 3 MLPs, 24k), 1.5 times (42 matrices, 24k), 2.8 times (top 3 MLPs, 48k)
  and 1.9 times (all 6 MLPs, 48k), against 2.0, 1.8, 3.0 and 2.2 times with one step. So the training for one step
  carries over to several steps, as MAML found (Finn et al. 2017: a model meta-trained with one step "continues to
  improve with additional gradient steps").
- With n_A = 1, the 24k model with plastic attention gets −0.080, against −0.071 for the top 3 MLPs. (At n_A = 4 they
  are the same, question 7.)
- Memorizing the text is not the same as learning from it. At half the trained step size (keys, top 3 MLPs, 24k), the
  write window's loss falls from 1.93 by 0.58, 0.92, 1.32, 1.66, 1.83, 1.89 after 1, 2, 4, 8, 16, 32 steps, so it is
  almost memorized after 16 steps. Δ_same is best after 8 steps (−0.154) and then gets worse (−0.133 after 32), while
  the damage keeps growing (+0.0006, +0.0017, +0.0044, +0.0093, +0.0161, +0.0237).
- The in-batch models' steps are more selective: they memorize more per unit of damage. Within Δ_unrel ≤ 0.005, keys
  lowers the write window's loss by 1.33 (top 3 MLPs, 24k) and 1.37 (all 6 MLPs, 48k), the plain models with learned step
  sizes on the same matrices by 0.60 and 0.69.
  After 32 steps at half the trained step size, the damage is +0.024 for keys (top 3, 24k) and +0.082 for the plain model
  with learned step sizes, although keys memorized more.

Why several steps help little at tight damage (to second order in the step size). K steps of size η on the write loss
$L_w$ give

$$\theta_K = \theta - K\eta\, g_w + \tfrac{1}{2} K(K-1)\, \eta^2 H_w g_w + O(\eta^3),$$

while one step of size $K\eta$ gives $\theta - K\eta\, g_w$. So to first order, K steps of size η are the same as one
step of size Kη. Their effect on other text is $-K\eta \langle g_r, g_w \rangle$ to first order, which is the inner
product that in-batch training increases. That is why the training for one step carries over. The steps differ in the
second term. It pulls the weights back along the directions in which the write loss curves up most, where a single large
step overshoots. Overshooting is a large part of the damage. So several smaller steps give about the same first-order
gain with less damage, and they matter more when more damage is allowed, as seen above. Training with one step never
practices a step taken after another step on the same text. One-pass training in order (question 9) does practice a
sequence of steps, one per window.

With several windows (n_A = 4), the steps can also be taken one window at a time, in order (`multistep.py
--sequential`), which is the rule one-pass training in order uses. Δ_same at matched damage, report files:

| Model | Δ_unrel ≤ 0.001: one step on the sum | one step per window | Δ_unrel ≤ 0.005: one step on the sum | one step per window | ≤ 8 passes, either rule |
|---|---|---|---|---|---|
| plain, learned step sizes, top 3 MLPs (24k) | −0.052 | −0.057 | −0.083 | −0.097 | −0.060 / −0.112 |
| keys_file_mixG, top 3 MLPs (24k) | −0.110 | −0.111 | −0.182 | −0.192 | −0.114 / −0.219 |
| plain, learned step sizes, all 6 MLPs (48k) | −0.062 | −0.068 | −0.096 | −0.110 | −0.070 / −0.129 |
| keys_file_mixG_allblocks (48k) | −0.134 | −0.134 | −0.206 | −0.217 | −0.140 / −0.248 |
| one pass, halves (24k) | −0.080 | −0.080 | −0.140 | −0.151 | −0.081 / −0.157 |
| one pass, in order (24k) | −0.075 | −0.079 | −0.141 | −0.164 | −0.080 / −0.170 |
| one pass, in order, keys option (24k) | −0.084 | −0.088 | −0.160 | −0.182 | −0.090 / −0.186 |
| one pass, across training steps (24k) | −0.098 | −0.102 | −0.182 | −0.203 | −0.103 / −0.204 |

("One step on the sum" is from the one-step evaluation's finer grid. The last column is the best over up to 8 passes
over the 4 windows, which is about the same for both rules, at Δ_unrel ≤ 0.001 / ≤ 0.005.) One pass of one step per
window is as good as one step on the sum at tight damage and better at looser damage, for the same reason as above: it
is several smaller steps. (For the one-pass rows, "one step on the sum" is from multistep.py's coarser grid.) The
one-pass models trained with one step per window in order gain about as much from it as the others, so training with
that rule does not make the model depend on it.

**Compared with in-context learning** (`inbatch/incontext.py`). Each read window is split into a 128-token prefix and
the 128 tokens after it. With the prefix in context, the loss of the second half falls by 0.48 for every model (0.479 to
0.488). One SGD step on the prefix alone, with the second half then scored alone, gets this share of that gain (best
Δ_same at matched damage, report files):

| Model | Δ_unrel ≤ 0.001 | Δ_unrel ≤ 0.005 |
|---|---|---|
| plain, learned step sizes, top 3 MLPs (24k) | 11% | 21% |
| plain, learned step sizes, all 6 MLPs (48k) | 12% | 22% |
| keys_file_mixG, top 3 MLPs (24k) | 20% | 41% |
| keys_file_mixG (48k) | 21% | 43% |
| keys_file_mixG_allblocks_attn, 42 matrices (24k) | 22% | 44% |
| keys_file_G8 (48k) | 22% | 53% |
| exact_file_G8 (48k) | 24% | 50% |
| T_C_G8_exact (24k) | 24% | 57% |
| one pass, halves (24k) | 15% | 26% |
| one pass, in order (24k) | | 37% |
| one pass, in order, keys option (24k) | 22% | 38% |
| one pass, across training steps (24k) | 25% | 43% |
| one pass, halves, attention form (24k) | 15% | 27% |
| one pass, halves, G = 8 (24k) | 29% | 47% |
| one pass, first window writes, G = 8 (24k) | | 22% |
| one pass, across training steps, first half writes (24k) | 18% | 32% |
| one pass, halves (48k) | 17% | 30% |
| one pass, halves, G = 8 (48k) | 17% | 31% |

So one step on 128 tokens recovers about half of what the same tokens do in context, at a damage of 0.005 to unrelated
text, for the models trained with 8 windows per group (two-pass, and one pass with halves at 24k). An empty cell: no
step size within that damage. At 48k, halves with G = 8 recovers much less (31%) than the two-pass models with G = 8
(50–53%), a larger gap than in Δ_same at matched damage (94% of `keys` at ≤ 0.005). Not understood yet (one run).

Not done yet: the same with a step size that shrinks over the steps (MAML's RL experiments halved it after the first
step), and with Adam-like normalized steps (dynamic evaluation, Krause et al. 2018).

### 9. Can in-batch learning cost about as much as normal training?

The method is in [ONE_PASS_IN_BATCH_LEARNING.md](ONE_PASS_IN_BATCH_LEARNING.md). Every window is run forward and
backward once. Within a training step, the windows of each group are run in rounds, and a round runs with the step made
of the gradients of the group's earlier rounds, which their own backward passes produced. Across training steps, every
batch row is a stream of windows of one file, and the step is carried to the next training step.

Step time on an A100, 60-step smoke runs (top 3 MLPs unless noted):

| Objective | s/step | Times plain |
|---|---|---|
| plain | 0.026 | 1 |
| two-pass keys | 0.088 | 3.4 |
| one pass, halves (2 rounds) | 0.035 | 1.35 |
| one pass, in order (one window per round) | 0.056 | 2.2 |
| one pass, across training steps (stream) | 0.049 | 1.9 |
| two-pass keys, all 6 blocks with attention (24k run) | 0.215 | |
| one pass in order, all 6 blocks with attention | 0.117 | |

The stream version is slower than its arithmetic: it keeps one copy of the plastic matrices per batch row (64), and is
limited by memory traffic. The in-order version runs up to 8 small micro-batches per step on this small model.

Runs (24k, seed 1). The within-step runs see the same batches as T_M0_plain_s1 and T_M1_file_s1 (two-pass keys):
- onepass_file_mixG_s1: in order, first-order.
- onepass_halves_file_mixG_s1: 2 rounds.
- onepass_keys_file_mixG_s1: in order, with the keys option (the step's part of the input gradients counted twice).
- onepass_unrel_file_mixG_s1: in order, with probability 0.5 a group's first window gets the step of a group of the
  previous batch (the unrelated term).
- onepass_file_mixG_allblocks_attn_s1: in order, all linear weights of the 6 blocks.
- onepass_stream_mixG_s1 and plain_stream_mixG_s1 (the plain model on the same stream batches), and
  plain_stream_learnedeta_s1 (its step sizes learned, like plain_learnedeta).

Later runs: onepass_halves_file_mixG_s2/_s3 (seeds), onepass_halves_file_mixG_allblocks_attn_s1 (42 matrices),
onepass_halves_keys_file_mixG_s1, onepass_halves_keys_unrel_file_mixG_s1, onepass_stream_drop{0.2,0.4}_mixG_s1 and
onepass_stream_keys{,_drop0.2}_mixG_s1 (across steps, with step dropout and keys), onepass_halves_file_mixG_48k_s1 and
onepass_halves_file_mixG_allblocks_48k_s1 (on the 48k batches, to compare with the two-pass 48k runs at about the same
compute), onepass_stream_staleness_mixG_s1 (measures how out of date the carried step is).

Results so far (full tables in [ONE_PASS_IN_BATCH_LEARNING.md](ONE_PASS_IN_BATCH_LEARNING.md), section 6), one window,
Δ_unrel ≤ 0.001:

| Objective (24k) | Base loss | Δ_same | Step time (× plain) |
|---|---|---|---|
| plain, step sizes learned afterwards | 1.950 | −0.035 | 1 |
| two-pass `keys` (3 seeds) | 1.948 | −0.074 | 3.4 |
| one pass, halves (3 seeds) | 1.953 | −0.059 | 1.35 (1.13 at 768 wide, attention form) |
| one pass, in order | 1.945 | −0.060 | 2.2 |
| one pass, in order, keys option | 1.955 | −0.067 | 2.2 |
| one pass, across training steps | 1.968 | −0.078 | 1.9 (1.26 with 1024-token windows) |
| one pass, halves, attention form | 1.951 | −0.060 | 1.24 (1.09–1.18 at 768 and 1024 wide) |
| one pass, across training steps, write/read split (3 seeds) | 1.968 | −0.076 | 2.0 (1.5 at 768 wide, attention form) |
| two-pass `exact`, G = 8 (3 seeds) | 2.035 | −0.107 | about 8 |
| one pass, halves, G = 8 (3 seeds) | 2.030 | −0.099 | 1.35 |

- One pass gets 79–91% of the two-pass benefit at the same number of steps, for 1.1–2 times the cost of plain training
  (two-pass: 2.1–3.4 times, 8.4 with all linear weights plastic).
- The unrelated-step option diverged in both runs (NaN after about 1000 steps): early in training, another file's step
  lowers the loss of any text, so the term rewards larger and larger step sizes. Dropped.
- In order with 42 plastic matrices (2 runs, both at step 6687), across steps with the keys option (2 runs) and one
  rerun of across steps without keys also diverged. Halves never did. The cause: with steps applied one window after
  another, each window's gradient is taken at weights already moved by the step, so a step that is too large gives a
  large loss, a large gradient and a still larger step. The logged largest step relative to its matrix stays about 5%
  and then jumps to 10⁷–10⁹ within a few training steps.
- The fix that keeps the deployment rule exactly is the write/read split: the first windows of a group run at the
  model's own weights and make the step, the later ones only read it (`--onepass_write half` or `1`, within a step or
  across steps). Runs: onepass_stream_half_mixG_s1, onepass_stream_write1_mixG_s1 (both also measure staleness),
  onepass_write1_attnform_file_mixG_s1 (within a step, one window writes), onepass_halves_attnform_file_mixG_s1
  (halves in the attention form, to check that it matches the copies form).
- The carried step across training steps is out of date: recomputed at the current parameters it differs by 30–50%
  (cosine 0.85–0.96), and it gives 5–11% less benefit than the recomputed step. This is about the same with and without
  the sequential rule, so it is the drift of the parameters, not the amplification by sequential steps.
- More group-mates: onepass_halves_file_G8_s1/_s2/_s3, onepass_write1_file_G8_s1 (G = 8, which was the best change for
  two-pass), onepass_halves_file_G8_48k_s1, onepass_stream_half_G8_s1 and onepass_stream_half_G16_s1 (across steps).
  Halves with G = 8 gets 92% of two-pass `exact` with G = 8 (−0.099 ± 0.013 against −0.107 ± 0.003), 83% of `keys`
  with G = 8 at 48k. One writing window is much worse than halves (−0.062 with G = 8), although it trains exactly the
  one-window deployment step: halves trains more pairs of a writing and a reading window. Across steps, G = 8 gains
  less (−0.078) and G = 16 has a poor base loss (2.066).
- The 42-matrix case with G = 8: halves (attention form) −0.107, two-pass `keys` −0.128 (one window, Δ_unrel ≤ 0.001),
  84%, at 2.4 against 7.3 times the cost of plain training. At ≤ 0.005 halves is ahead (−0.150 against −0.139).
- 768 × 12 (one seed): halves gets −0.038, two-pass `keys` −0.057, plain with learned step sizes −0.032 (one window,
  Δ_unrel ≤ 0.001), so halves keeps only 67% of the two-pass benefit at this size. Its learned step damages unrelated
  text much more (validation: +0.088 against +0.011 at the trained step sizes). Test: the unrelated term from the same
  batch in the attention form (`--onepass_unrel p`: the reading windows of a fraction p of the groups read another
  group's step), onepass_halves_attnform_unrel{0.25,0.5}_file_mixG_s1: worse, the more groups read another group's step
  (−0.053 and −0.048 against −0.060). The 768 run with it was cancelled. But two-pass without its unrelated term
  (keys_file_mixG_nounrel_s1) gets −0.062 and −0.086 (1 and 4 windows), the same as halves (−0.060 and −0.082): the gap
  between halves and two-pass is the unrelated term, which two-pass adds with an extra forward pass. Weighting the
  reading loss 2 and 4 times (onepass_halves_attnform_wread{2,4}_file_mixG_s1) trades base loss for benefit (base loss
  +0.017 and +0.048, Δ_same −0.064 and −0.067). Adding the unrelated term to halves helps little: with two-pass's term
  weights −0.055, with a second pass of the reading windows on another group's step (1.5 passes) −0.062 (four windows
  −0.089 against −0.082). Runs: onepass_halves_attnform_unrel0.5_wread2_file_mixG_s1 and
  onepass_halves_attnform_unrelpass_file_mixG_s1. At 768 × 12 the unrelated pass helps much more
  (w768_onepass_halves_attnform_unrelpass_file_mixG_s1): Δ_same −0.055 for one window and −0.085 for four, against
  −0.038 and −0.054 for halves and −0.057 and −0.086 for two-pass, with a base loss of 1.792 (halves 1.781, two-pass
  1.778). At the trained step sizes, the step's damage to unrelated text falls from +0.089 (halves) to +0.031 (two-pass:
  +0.012). Two-pass without the unrelated term at 768 (w768_keys_file_mixG_nounrel_s1) gets −0.047 and −0.074, so at
  768 the unrelated term explains about half of the gap between halves and two-pass (at 384, all of it). The unrelated
  pass with keys at 768 (w768_onepass_halves_attnform_keys_unrelpass_file_mixG_s1) gets −0.045 and −0.064, worse than
  without keys (at 384 it was better), so keys is not reliably useful for one pass. All one seed.
- Larger model (768 wide, 12 layers, 24k steps on the 1B-token data): w768_plain_s1, w768_keys_file_mixG_s1 (two-pass),
  w768_onepass_halves_attnform_file_mixG_s1.

### 10. Can in-batch learning work across training steps, at about the cost of plain training?

Yes (2026-12-10; 384 × 6, all linear weights plastic, mixed group sizes, 24k steps). The method, the results and the
comparison with two-pass `keys` and plain training are in
[ACROSS_STEPS_IN_BATCH_LEARNING.md](ACROSS_STEPS_IN_BATCH_LEARNING.md). In short: the bucket objective (the later
windows of every file read the summed step of all writing windows of the previous training step) with learned
per-unit step sizes and a quarter of every group writing gets a loss after one plain SGD step of 1.831 (3 seeds),
against 1.866 to 1.875 for two-pass `keys` (one seed each) and 1.906 for the plain model with learned step sizes, at
1.17 times the step time of plain training (two-pass `keys`: 7.8 times). The full log of the day, with the ideas that
did not help (pipelines with mixed reads, whitened / K-FAC / Adam steps, lookahead, centering, ReGLU, and more), is
[archive/ACROSS_STEPS_LOG_2026-12-10.md](archive/ACROSS_STEPS_LOG_2026-12-10.md); their code is in the archive on
$SCRATCH named there. One side note kept from that log: at evaluation only, a K-FAC step (the plain step
preconditioned by the inverse covariances of the inputs and output gradients) gives 30 to 100% more gain at the same
damage than the plain step, for every model; the user decided to keep the test-time step plain SGD.

## Ideas not run yet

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
