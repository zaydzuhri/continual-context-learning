# One-pass in-batch learning

Work in progress (started 2026-12-09, overnight). The goal is in-batch learning at about the cost of normal training: one
forward pass and one backward pass per window. The notation is the one of [IN_BATCH_LEARNING.md](IN_BATCH_LEARNING.md)
(sections 3 to 8). Results are in [IN_BATCH_LEARNING_ANALYSES.md](IN_BATCH_LEARNING_ANALYSES.md), question 9.

**Summary so far.**
- Every window can be run forward and backward once: the windows of a group are run in two rounds (two micro-batches,
  like gradient accumulation), and the second round runs with one SGD step on the first round's gradients, which the
  first round's backward pass produced anyway. This is "halves". The step can be applied as linear attention over the
  first round's tokens, so no per-group weights are built.
- Cost: 1.1 to 1.35 times plain training with the top 3 MLPs plastic, 1.75 to 2.4 times with all linear weights plastic
  (two-pass: 2.1 to 3.6 and 7.3 to 9.1 times).
- Benefit: 75 to 92% of the two-pass benefit at the same number of steps for the 384 × 6 model (Δ_same for one window
  at matched damage), with a base loss within 0.01 of two-pass. But only 67% for the 768 × 12 model (one seed), where
  an unrelated term from the same batch does not help (it makes halves worse), and a larger weight on the reading
  windows' loss is being tested. More group-mates help one pass as much as they help two-pass: with groups of
  8, halves gets −0.099 ± 0.013 against −0.107 ± 0.003 for two-pass `exact` (3 seeds each).
- Steps applied one window after another (in order, and across training steps without the split) can run away and
  diverge. Halves never did: every gradient that makes a step is taken at the model's own weights, and the step that is
  trained is exactly the deployment step (the write/read split).
- Across training steps with the write/read split (each batch row is a stream of one file's windows, the step is
  carried to the next training step), with mixed group sizes, the step is as useful as the two-pass one (−0.076 against
  −0.074, 3 seeds each), with a base loss about 0.01 worse than plain training on the same batches. With groups of 8 it
  gains less than halves within a step (−0.078 against −0.099). The carried step is 5 to 11% less useful than one
  recomputed at the current parameters. It costs 1.5 to 2 times plain training in the present implementation, more
  than halves. So halves within a training step is the recommended form.

**Terms.**
- *Round*: a micro-batch of the windows of every group that run at the same time. *Halves*: two rounds. *In order*: one
  window per round.
- *Write/read split*: the windows of the first round (or the first windows of a group across training steps) *write*:
  they run at the model's own weights and their gradients make the step. The others *read*: they run with the step, and
  their gradients only train the model.
- *Across training steps* (`--stream`): every batch row is a stream of the windows of one file, one window per training
  step, and the row's step is carried from one training step to the next.
- *Copies form* and *attention form*: the two ways to apply a step, with per-group weight copies or as linear attention
  over the writing windows' tokens (section 2).
- *Δ_same at matched damage*, *loss after*: see section 6.

## 1. Why the two-pass objective needs two passes

In the two-pass objective, every window of a group reads a step made of the gradients of all its group-mates. Those
gradients come from a forward and a backward pass of every window at $\theta$ (pass 1). Only then can the windows be run
again with their stepped weights (pass 2), and backpropagated. Every window is run forward twice and backward twice (three
times forward with the unrelated term).

But a backward pass of every window happens in normal training anyway, and it produces the window's gradient as a side
product (the keys $U_j$ and values $D_j$ of every plastic matrix). If a window's backward pass came before the forward pass
of the window that reads its step, the second pass would not be needed.

## 2. The idea: run the windows of a group one after another

Order the windows of each group, $r = 0, 1, \dots, G-1$ (the sampler already puts them in a random order). Run window $r$
of every group with the step made of the group's earlier windows:

$$W_m^{(k,r)} = W_m - \eta_m \sum_{j < r} \mathrm{sg}\left(D_{m,k,j}^\top U_{m,k,j}\right),$$

where $D_{m,k,j}^\top U_{m,k,j}$ is window $(k,j)$'s gradient of matrix $m$, taken in window $(k,j)$'s own backward pass at
the weights $W^{(k,j)}$ it ran with, and $\mathrm{sg}$ is the stop-gradient. Then backpropagate window $r$'s loss: this
gives the training gradient of window $r$, and window $r$'s own keys and values, which go into the step of the windows
after it. Window 0 runs with the model's own weights.

So each window is run forward once and backward once. Within a group, the windows are plain SGD steps on the plastic
matrices, in order: window $r$ is predicted by the model after one SGD step on each of the windows before it.

The objective is

$$J(\theta) = \frac{1}{B} \sum_{k} \sum_{r=0}^{G-1} \ell_{k,r}\left(W^{(k,r)}\right),$$

and the training gradient is its gradient with the steps held constant (the `first_order` option of the two-pass
objective, section 8 of IN_BATCH_LEARNING.md). The learned step sizes $\eta_m$ get their gradient as usual.

More generally, the windows of a group can be split into $R$ rounds, $1 < R \le G$. Round $p$ reads the summed
gradients of the group's windows of all earlier rounds, and the windows within a round don't read each other. Two
choices are natural:

- $R = G$, one window per round ("in order"): the most pairs of group-mates, and the steps are plain SGD in order.
- $R = 2$ ("halves"): the first half of the group runs at the model's own weights and writes a step, and the second half
  reads it. The step the second half reads is exactly the deployment step on $G/2$ windows: one SGD step on their summed
  gradients, all taken at the model's own weights. And there are only two micro-batches, whatever $G$ is.

Halves is one case of a **write/read split** (`--onepass_write k`): in each group, the first $k$ windows run at the
model's own weights and write the step, and the others only read it. No reading window's gradient joins a step, so no
gradient is ever taken at weights moved by a step, and every step that is trained is exactly a deployment step on $k$
windows. `--onepass_write 1` trains the one-window deployment step on every other window of the group. The split
matters for stability: the sequential rules (in order, and across steps without the split) can run away, see section 6.

There are two ways to schedule the rounds:

- **Within a training step** (`--objective onepass`, with `--onepass_rounds`). The batch is the same as for the two-pass
  objective, $K$ groups of $G$ windows. It is run as $R$ micro-batches, like gradient accumulation: micro-batch $p$ holds
  round $p$ of every group. The parameter gradients add up over the micro-batches, and the optimizer steps once after the
  whole batch. All windows run at the same parameters, so the computed gradient is exactly $\nabla J$ (checked in float64
  by `inbatch/tests/check_onepass.py`). The cost is that the micro-batches are smaller than the batch, which uses a small
  GPU less well when $R$ is large. With $R = 2$ the micro-batches are half the batch. For a model large enough that
  training uses micro-batches anyway, it costs nothing.
- **Across training steps** (`--objective onepass --stream`, `data.StreamSampler`). Every row of the batch is a stream
  of windows: the $G$ windows of one group, one per training step, then the next group. The batch holds windows of $B$
  different files. The step of each row is carried from one training step to the next (the way Transformer-XL carries
  cached hidden states of the previous segment, with a stop-gradient). The batches stay full, but a window's step was
  computed with parameters up to $G-1$ optimizer updates old. With `--onepass_write`, the first windows of each group
  write and the later ones read, as above.

**What a step costs.** There are two ways to apply a group's step to its later windows (`--onepass_form`).

- **Copies** (`copies`, `model.GroupLinear`, the default). Each group runs with its own copy of every plastic matrix,
  $W_m - \eta_m S_{m,k}$, where $S_{m,k}$ is the group's summed gradient so far ($K$ copies, built on the fly). A linear
  layer in normal training costs three matrix products per window: the output in the forward pass, and in the backward
  pass the gradient of the input and the gradient of the weights. Here it is the same three, with the weight gradient
  computed per group instead of summed over the batch. That per-group gradient $g_{m,k}$ then serves three purposes at
  once: it is added to $S_{m,k}$ (the step for the group's later windows), its sum over the groups is the gradient of
  $W_m$, and $-\sum_k \langle S_{m,k}, g_{m,k} \rangle$ is the gradient of $\eta_m$. So the arithmetic is that of normal
  training. The extra cost is memory traffic: $K$ copies of the plastic matrices per round, whatever the number of tokens.
  It is small when every group has many tokens per round (long windows, large $G$) and large when there are many small
  groups. A second, smaller problem: the copies are rounded to bf16, so a step much smaller than the weights loses some
  of its precision.
- **Attention** (`attention`, `model.GroupKVLinear`; across training steps only with the write/read split,
  `objective.stream_attention`, where every row keeps its writing windows' inputs and output gradients). A gradient step on a linear layer,
  applied to new inputs, is linear attention over the step's tokens: $(W - \eta D^\top U) u = W u - \eta D^\top (U u)$,
  with the inputs $U$ of the earlier tokens as keys and their output gradients $D$ as values (section 7 of
  IN_BATCH_LEARNING.md, and Irie et al. 2022, "The dual form of neural networks revisited"). So the first round is a
  normal linear layer whose backward pass also keeps its inputs and output gradients, per group. A later round is a
  normal linear layer plus one linear attention read of its group's earlier tokens: two extra batched matrix products in
  the forward pass and two in the backward pass, of size (the round's tokens) × (the group's earlier tokens) ×
  $(d_\text{in} + d_\text{out})$. The weight gradient is one matrix product over the whole batch, as in normal training,
  and the gradient of $\eta_m$ comes from the two score matrices, $-\sum (u U^\top) \odot (g_y D^\top)$. No per-group
  weights are ever built, and the step's part of the output is computed separately, so it is not rounded into the
  weights. Its cost relative to the layer is about $T_\text{earlier} (d_\text{in} + d_\text{out}) / (d_\text{in}
  d_\text{out})$, which is small for wide models and short groups.

Both forms give the same values and gradients (float64, `inbatch/tests/check_onepass.py`). Measured costs are in
section 6.

## 3. How it relates to the two-pass objective

To first order in the step size (one $\eta$ for all matrices, for readability), with $g_{k,j}$ the gradient of window
$(k,j)$ with respect to the plastic matrices at $\theta$,

$$J \approx L_{\text{plain}} - \frac{\eta}{B} \sum_k \sum_{j < r} \langle g_{k,r}, g_{k,j} \rangle.$$

(The gradients at the stepped weights differ from those at $\theta$ by $O(\eta)$, which only changes the $O(\eta^2)$
terms.) So $J$ rewards aligned gradients of group-mates, like the cross term of the two-pass objective, with every pair
of group-mates counted once. The training gradient follows only the reading window's side of each pair, as with the
`first_order` option. Because the windows of a group are in a random order, each side of a pair is followed half the
time, so in expectation the push toward aligned gradients is

$$-\frac{\eta}{2B} \sum_k \sum_{\{i, j\}} \nabla \langle g_{k,i}, g_{k,j} \rangle,$$

summed over the unordered pairs of group-mates.

With the default weights of the two-pass objective (plain, cross and unrelated terms, 1/3 each), the cross term gives
$-\frac{2\eta}{3B} \sum \nabla \langle g_{k,i}, g_{k,j} \rangle$ with `exact`, half of that with `first_order`, and
1.25 to 1.28 times `first_order` with `keys`. So per pair of group-mates, at the same $\eta$, the one-pass objective in
order ($R = G$) pushes 1.5 times as hard as the two-pass `first_order` option, about 1.2 times as hard as `keys`, and 0.75
times as hard as `exact`. With halves ($R = 2$), a pair of group-mates is split across the halves with probability
$G/(2(G-1))$, so the push is that fraction of the in-order push (1 for $G = 2$, 0.57 for $G = 8$). All have the same plain
gradient. The learned step sizes adapt to the strength anyway.

This matches the expansion of Nichol et al. (2018, the Reptile paper): for one inner step, the expected first-order MAML
gradient is the plain gradient minus $\alpha$ times the term that increases the inner product between gradients of
different minibatches of the same task, and the expected MAML gradient has twice that term.

## 4. The three problems of the earlier idea

The idea in the analyses file was to run the forward pass with the weights moved by the previous training step's
gradient. It had three problems. This is how the one-pass objective handles them.

**The step is one optimizer update out of date.** Within a training step, it isn't: all windows run at the same
parameters, and the gradient is exact. Across training steps, the step is up to $G-1$ updates old. The error in the
step is of the order of $\eta$ times the parameter change over those updates, so it vanishes as the learning rate goes to
zero. (Memorizing Transformers, Wu et al. 2022, discuss the same kind of staleness for keys and values cached from
earlier training steps. Transformer-XL caches the previous segment's hidden states and recomputes their keys and values
with the current weights.)

**The model without any step is never trained directly.** The first window of every group runs with the model's own
weights, so it is trained directly. With group sizes drawn from 1, 2, 4, 8, that is 47% of the windows within a training
step (halves: more than half). Across training steps, every row is in a group most of the time, and only 27% of the
windows ran without a step: there `--onepass_drop q` runs each other window without its step with probability $q$
(its gradient still joins the step), so that about $q$ of the windows train the model without a step.

The unrelated term of the two-pass objective can be added by giving the first window of a group the step of a group of
the previous batch, with probability `--onepass_unrel`. It does not work: both runs with it diverged (section 6). Early
in training, a gradient step taken on any file lowers the loss on every other file (the model is still learning what is
common to all of them), so the windows that ran with another file's step had a lower loss than those with no step (3.18
against 3.60 at step 1250), and the term rewarded larger and larger step sizes. In the two-pass objective, the unrelated
step comes from the same batch at the same parameters, and the plain term is computed on every window.

**It is first-order only.** It is, like the `first_order` option. At the character level, `first_order` and `keys` gave
the same results (IN_BATCH_LEARNING_RESULTS.md, Phase 2). The `keys` option can also be had for free, in expectation,
because of the random order. For a pair of windows $j$ before $r$, the `keys` option adds the gradient through window $j$'s
keys, which would need window $j$'s graph (gone by the time window $r$ runs). But the gradient through window $r$'s keys,
for the reverse pair, is the same quantity to first order as the gradient that already reaches window $r$'s queries: both
inject $-\eta \, D_r \, g_{m,j}$ (window $r$'s output gradients times window $j$'s gradient) at the inputs of matrix $m$ in
window $r$'s graph. So doubling the step's contribution to the input gradients in window $r$'s backward pass adds the
reverse pair's keys term, and over the random order this gives the pair structure of the `keys` option. (The doubled
term also changes the output gradients that later windows use as their step, by $O(\eta)$, which changes the step at
$O(\eta^2)$.) This is `--onepass_keys`. The `exact` option has no such shortcut: its extra term goes through the backward
pass of the writing window.

## 5. Deployment

With one window, the deployment step is the same as for the two-pass models: one SGD step on that window, from the
model's own weights. With several windows, the rule that matches training in order is to take the steps one window at a
time, in order. The two-pass rule (one step on the summed gradients, all at the model's own weights) is the same to first
order, and it is exactly the rule that the write/read split trains.

## 6. Results

All runs: token data (`pycode_tok`), the 384 × 6 model, windows of 256 tokens, batch 64, 24k steps, same-file groups of
1, 2, 4 or 8 windows, top 3 MLPs plastic unless noted, seed 1 unless noted. The within-step runs see the same batches as
T_M0_plain_s1 (plain) and T_M1_file_s1 (two-pass, `keys`). Δ_same at matched damage is the best Δ_same over step sizes
with Δ_unrel at most the given level (report files), as in the analyses file. "Loss after" is the base loss plus Δ_same
(one window, Δ_unrel ≤ 0.001). Step time is relative to plain training, from the timing runs below (copies form).

| Objective | Base loss | Δ_same, 1 window, ≤ 0.001 | 1 window, ≤ 0.005 | 4 windows, ≤ 0.001 | Loss after | Step time |
|---|---|---|---|---|---|---|
| plain (T_M0_plain_s1) | 1.950 | −0.000 | −0.001 | − | 1.950 | 1 |
| plain, step sizes learned afterwards (plain_learnedeta_s1) | 1.950 | −0.035 | −0.047 | −0.052 | 1.915 | 1 |
| two-pass `keys` (T_M1_file_s1) | 1.944 | −0.071 | −0.112 | −0.110 | 1.873 | 3.4 |
| one pass, halves (3 seeds) | 1.953 ± 0.006 | −0.059 ± 0.001 | −0.098 ± 0.006 | −0.080 ± 0.001 | 1.894 | 1.35 |
| one pass, halves, attention form | 1.951 | −0.060 | −0.097 | −0.082 | 1.891 | 1.24 |
| one pass, first window of each group writes, attention form | 1.954 | −0.054 | −0.092 | −0.069 | 1.900 | 1.26 |
| one pass, halves, `--onepass_keys` | 1.954 | −0.060 | −0.102 | −0.085 | 1.894 | 1.5 |
| one pass, in order | 1.945 | −0.060 | −0.106 | −0.079 | 1.885 | 2.2 |
| one pass, in order, `--onepass_keys` | 1.955 | −0.067 | −0.116 | −0.089 | 1.888 | 2.2 |
| one pass, across training steps | 1.968 | −0.078 | −0.135 | −0.103 | 1.890 | 1.9 |
| one pass, across training steps, first half of each group writes (3 seeds) | 1.968 ± 0.009 | −0.076 ± 0.003 | −0.126 ± 0.004 | −0.108 ± 0.004 | 1.892 | 1.9 |
| one pass, across training steps, first window of each group writes | 1.963 | −0.068 | −0.117 | −0.091 | 1.895 | 1.9 |
| plain, across training steps (same batches), step sizes learned afterwards | 1.956 | −0.029 | −0.044 | −0.043 | 1.927 | 1 |

With every group of 8 windows (`--G_choices 8`, so a batch holds 8 files):

| Objective | Base loss | Δ_same, 1 window, ≤ 0.001 | 1 window, ≤ 0.005 | 4 windows, ≤ 0.001 | Loss after | Step time |
|---|---|---|---|---|---|---|
| two-pass `exact` (T_C_G8_exact, 3 seeds) | 2.035 ± 0.014 | −0.107 ± 0.003 | −0.153 ± 0.002 | −0.165 ± 0.006 | 1.928 | about 8 |
| one pass, halves (3 seeds) | 2.030 ± 0.005 | −0.099 ± 0.013 | −0.137 ± 0.008 | −0.153 ± 0.030 | 1.931 | 1.35 |
| one pass, first window of each group writes | 2.029 | −0.062 | −0.103 | −0.086 | 1.967 | 1.35 |
| one pass, across training steps, first half of each group writes | 1.998 | −0.078 | −0.130 | −0.114 | 1.920 | 2.0 |

With all 6 blocks plastic, attention projections included (42 matrices):

| Objective | Base loss | Δ_same, 1 window, ≤ 0.001 | 1 window, ≤ 0.005 | 4 windows, ≤ 0.001 | Step time |
|---|---|---|---|---|---|
| plain, step sizes learned afterwards | 1.950 | −0.044 | −0.052 | −0.072 | 1 |
| two-pass `keys` | 1.955 | −0.080 | −0.121 | −0.115 | 7.6 |
| one pass, halves | 1.956 | −0.061 | −0.100 | −0.087 | 2.3 |
| one pass, in order | diverged (NaN at step 6750) | | | | 4.5 |
| one pass, halves, G = 8, attention form | 2.022 | −0.107 | −0.150 | −0.170 | 2.4 (G = 8) |
| two-pass `keys`, G = 8 | 2.017 | −0.128 | −0.139 | −0.229 | 7.3 (G = 8) |

With G = 8 and all 42 matrices, halves gets 84% of the two-pass benefit for one window at Δ_unrel ≤ 0.001, more than
two-pass at ≤ 0.005 (−0.150 against −0.139), and 74% for four windows, at a third of the cost. The two-pass step is
very selective here: at its chosen step size it does no measurable damage (Δ_unrel −0.0001), so its benefit hardly grows
with the damage allowed.

What this shows:

- Every one-pass variant learns a step that is about twice as useful as the plain model's learned step, at a fraction of
  the two-pass cost. Halves gets 79% of the two-pass benefit (−0.059 against −0.074, both over 3 seeds; the halves seeds agree to
  ±0.001) for 1.35 times the plain step time at this size (two-pass: 3.4 times). In order gets 82%, with the keys option
  91%.
- The comparison is at the same number of steps, which favours the two-pass objective: in its time, halves could run
  2.5 times as many steps. Runs at 48k steps are below.
- Across training steps, the step is the most useful of all (−0.078, more than the two-pass −0.071), but the base loss
  is 0.012 worse than the plain model on the same batches (1.968 against 1.956), so the loss after the step is about the
  same as in order and halves. Only 27% of its windows ran without a step (47% within a training step), which is the
  likely reason: the objective puts more weight on the step and less on the model without it. The step dropout runs
  (below) trade base loss against benefit about one for one. The stream batches themselves cost 0.006 (plain on stream batches: 1.956 against 1.950), because
  a row keeps the same file for several training steps.
- The keys option makes the step of in order 11% more useful and costs 0.010 of base loss. For halves it adds little
  (2% for one window, 6% for four).
- **Groups of 8 close most of the gap.** With G = 8, halves gets 92% of the two-pass `exact` benefit (−0.099 ± 0.013
  against −0.107 ± 0.003, 3 seeds each), against 79% of `keys` with mixed group sizes, and its loss after the step is
  about the same (1.931 against 1.928) at about a sixth of the cost. (The step time of `exact` is estimated from the full
  runs: 2.3 times that of `keys`.) The base loss of both is poor because a batch then holds only 8 files (question 3 of
  the analyses file; plain training on such batches: 1.928 against 1.872 at 48k).
- Across training steps, the batches with G = 8 hold 64 files, but a row keeps its file for 8 training steps, so a few
  consecutive batches still hold few files. Its base loss is better than within a step (1.998 against 2.030) but still
  far from plain (1.956 on the across-steps batches with mixed group sizes), and its step is less useful than within a
  step (−0.078 against −0.099), about the same as across steps with mixed group sizes (−0.076).
- **Halves is better than one writing window, even for the one-window step.** With G = 8, a group trains 4 × 4 = 16
  pairs of a writing and a reading window with halves, and 1 × 7 = 7 with one writing window, and halves learns a much
  more useful one-window step (−0.095 against −0.062). With mixed group sizes (−0.060 against −0.054) and across
  training steps (−0.076 against −0.068) the same holds.
  The number of trained pairs, $k(G-k)$ for $k$ writing windows, is largest for halves.
- **Across training steps, the write/read split is as good as the two-pass objective**: −0.076 ± 0.003 and
  −0.108 ± 0.004 (1 and 4 windows, 3 seeds) against −0.074 ± 0.003 and −0.113 ± 0.007, with a base loss about 0.01
  worse than plain training on the same batches (1.968 ± 0.009 against 1.956, one plain seed). The sequential version had
  about the same step (−0.078) and base loss (1.968, one seed), but it can run away.

**At 48k steps** (on the 1B-token data, `--data_name pycode_tok_1b`, evaluated on the same report files):

| Objective (48k) | Base loss | Δ_same, 1 window, ≤ 0.001 | 1 window, ≤ 0.005 | 4 windows, ≤ 0.001 | Loss after |
|---|---|---|---|---|---|
| plain, step sizes learned afterwards (plain_learnedeta_48k_s1) | 1.872 | −0.028 | −0.040 | −0.042 | 1.844 |
| two-pass `keys` (keys_file_mixG_48k_s1) | 1.873 | −0.082 | −0.117 | −0.127 | 1.791 |
| one pass, halves (onepass_halves_file_mixG_48k_s1) | 1.881 | −0.062 | −0.107 | −0.096 | 1.819 |
| one pass, halves, all 6 MLPs (onepass_halves_file_mixG_allblocks_48k_s1) | 1.869 | −0.062 | −0.108 | −0.087 | 1.807 |
| two-pass `keys`, all 6 MLPs (keys_file_mixG_allblocks_48k_s1) | 1.866 | −0.085 | −0.121 | −0.134 | 1.781 |
| plain, G = 8 batches (plain_file_G8_48k_s1) | 1.928 | | | | |
| two-pass `keys`, G = 8 (keys_file_G8_48k_s1) | 1.919 | −0.099 | −0.141 | −0.165 | 1.820 |
| two-pass `exact`, G = 8 (exact_file_G8_48k_s1) | 1.935 | −0.104 | −0.151 | −0.166 | 1.831 |
| one pass, halves, G = 8 (onepass_halves_file_G8_48k_s1) | 1.925 | −0.082 | −0.133 | −0.125 | 1.843 |

With twice the steps, halves improves its step only a little (−0.059 to −0.062), while two-pass improves more (−0.074 to
−0.082), so halves gets 75% of the two-pass benefit at 48k (73% with all 6 MLPs, 83% of `keys` with G = 8). Its base loss is 0.008 worse than plain at 48k (0.003 at
24k). At about equal compute (halves at 48k steps costs about 65k plain steps, two-pass at 24k about 82k), halves at 48k
is far ahead in loss after the step (1.819 against 1.874), because of the base loss. (The 24k runs trained on the
smaller `pycode_tok` data, so part of that base-loss difference is the data.)

**A larger model** (768 × 12, 24k steps on the 1B-token data, top 3 MLPs plastic, mixed group sizes, one seed):

| Objective (768 × 12) | Base loss | Δ_same, 1 window, ≤ 0.001 | 1 window, ≤ 0.005 | 4 windows, ≤ 0.001 | Loss after | Step time |
|---|---|---|---|---|---|---|
| plain, step sizes learned afterwards (w768_plain_learnedeta_s1) | 1.779 | −0.032 | −0.049 | −0.051 | 1.747 | 1 |
| two-pass `keys` (w768_keys_file_mixG_s1) | 1.778 | −0.057 | −0.091 | −0.086 | 1.721 | 2.5 |
| one pass, halves, attention form (w768_onepass_halves_attnform_file_mixG_s1) | 1.781 | −0.038 | −0.072 | −0.054 | 1.743 | 1.09 |
| one pass, halves, attention form, G = 8 (w768_onepass_halves_attnform_file_G8_s1) | 1.845 | −0.075 | −0.126 | −0.109 | 1.770 | 1.16 |
| halves, attention form, unrelated pass (w768_onepass_halves_attnform_unrelpass_file_mixG_s1) | 1.792 | −0.055 | −0.085 | −0.085 | 1.737 | about 1.5 |
| two-pass `keys` without the unrelated term (w768_keys_file_mixG_nounrel_s1) | 1.778 | −0.047 | −0.074 | −0.074 | 1.731 | about 1.9 |
| halves, attention form, unrelated pass, `--onepass_keys` (w768_onepass_halves_attnform_keys_unrelpass_file_mixG_s1) | 1.794 | −0.045 | −0.073 | −0.064 | 1.749 | about 1.5 |

(The step times of the last two rows are from the full runs: 0.148 and 0.193 s/step, against 0.110 for halves and 0.249
for two-pass.)

At this size halves keeps only 67% of the two-pass benefit at Δ_unrel ≤ 0.001 (79% at ≤ 0.005), and at tight damage it
is barely better than the plain model with learned step sizes. The validation losses at the end of training show why:
at the trained step sizes, the step of halves damages unrelated text much more (unrelated loss 1.863 against 1.774
without a step) than that of two-pass (1.784 against 1.772), while it helps related text about as much (1.599 and
1.603). So halves learns large, unselective steps, and matched damage then allows only a fraction of them. The two-pass
objective has the unrelated term, which trains against that damage. Halves has none: the earlier one-pass unrelated
option (a step from the previous batch) diverged. The attention form can add it from the same batch, as two-pass does:
with `--onepass_unrel p`, the reading windows of a fraction p of the groups read the step of another group of the same
batch (a permutation of the groups' keys and values; checked in float64). At 384 × 6 it makes halves worse, the more
the larger p: Δ_same (one window, ≤ 0.001) −0.060, −0.053 and −0.048 for p = 0, 0.25 and 0.5 (four windows: −0.082,
−0.076, −0.071). So, as at the character level, the unrelated term does not make the step better at matched damage, and
the larger damage at the trained step sizes only means that halves learns larger step sizes. What the runs do show is
that the benefit grows with the share of windows that train with their own group's step. In halves that share is half
the windows, against all of them in two-pass (the cross term).

But two-pass without its unrelated term (`--w_unrel 0`, keys_file_mixG_nounrel_s1) gets −0.062 for one window and
−0.086 for four (with it: −0.074 and −0.113), the same as halves (−0.060 and −0.082). So halves matches the two-pass
objective without the unrelated term, and at 384 × 6 the remaining gap is the unrelated term (at 768 × 12, about half
of it, see below). In two-pass that term is an extra
forward pass of every window, on top of the cross term. In halves it can only replace reading windows that would have
read their own group's step, which costs more than it gives. Weighting the reading windows' loss more
(`--onepass_w_read` 2 and 4) trades base loss for benefit, as step dropout did: base loss 1.951, 1.968, 1.999 and
Δ_same −0.060, −0.064, −0.067 (four windows −0.082, −0.091, −0.095) for weights 1, 2, 4, so the loss after the step gets
worse (1.891, 1.905, 1.932). Two more ways to add the unrelated term to halves did not recover the two-pass benefit
at 384 × 6:
- half of the groups reading another group's step, with the reading loss weighted 2 times (the three terms then have
  the weights of two-pass, on half as many windows each): base loss 1.962, Δ_same −0.055 (four windows −0.085).
- `--onepass_unrel_pass`, which runs the reading windows a second time with another group's step, so that the
  unrelated term comes on top, as in two-pass (about 1.5 passes instead of 3; checked in float64): base loss 1.956,
  Δ_same −0.062 (four windows −0.089), at 1.5 times the cost of halves.

So the unrelated term helps two-pass (−0.062 to −0.074) much more than it helps halves (−0.060 to −0.062). Why is not
clear. Two-pass's steps are made of more windows (G − 1 group-mates, and all G windows of the unrelated group, against
G/2 in halves), and two-pass uses the `keys` gradient: through it, the unrelated windows' losses also train the windows
that make the step, so the step itself can become more selective. With the first-order gradient of halves, the
unrelated loss only trains the reading side. Halves with the unrelated pass and `--onepass_keys` supports this: Δ_same
−0.067 for one window and −0.104 for four, 91 and 92% of two-pass (plain halves: 81 and 73%). But its base loss is
0.010 worse (1.961), so the loss after the step is the same as plain halves (1.894 against 1.891), at 1.5 times the
cost. Two-pass with the first-order gradient (firstorder_file_mixG_s1) gets −0.066 and −0.100 (base loss 1.945), so in
two-pass the `keys` gradient and the unrelated term each add about 0.01 to Δ_same:

| Objective (384 × 6, mixed group sizes) | Base loss | Δ_same, 1 window, ≤ 0.001 | 4 windows, ≤ 0.001 | s/step (full runs) |
|---|---|---|---|---|
| plain | 1.950 | | | 0.027 |
| two-pass, `keys`, with the unrelated term (T_M1_file, 3 seeds) | 1.948 | −0.074 | −0.113 | 0.121 |
| two-pass, `keys`, without it | 1.952 | −0.062 | −0.086 | 0.062 |
| two-pass, first-order, with it | 1.945 | −0.066 | −0.100 | 0.087 |
| one pass, halves, first-order, attention form | 1.951 | −0.060 | −0.082 | 0.036 |
| halves, first-order, unrelated pass | 1.956 | −0.062 | −0.089 | 0.046 |
| halves, `--onepass_keys`, unrelated pass | 1.961 | −0.067 | −0.104 | 0.046 |
| halves, `--onepass_keys` | 1.955 | −0.060 | −0.086 | 0.033 |
| halves, `--onepass_keys`, half the groups read another group's step, reading loss × 2 (one pass) | 1.961 | −0.063 | −0.092 | 0.035 |
| halves, `--onepass_keys`, a quarter of the groups read another group's step (one pass) | 1.956 | −0.060 | −0.087 | 0.037 |

(Step times from the full runs, which ran on different GPUs and include some logging; the 60-step timing runs above
are the cleaner comparison.)

So the keys option alone does nothing for halves, and the unrelated term alone does little, but together they add
about 0.007 for one window and 0.02 for four: the unrelated term helps once its gradient also reaches the windows that
make the step. In one pass (the unrelated term replacing half of the reading groups), the gain is smaller (−0.063 and
−0.092). In every variant that gains, the base loss is about 0.01 worse, so the loss after the step stays about the
same as plain halves (1.89).

At 768 × 12 the unrelated pass helps much more (table above): without keys, it raises halves from 67% to 96% of the
two-pass benefit for one window (−0.055 against −0.057) and to the same benefit for four windows (−0.085 against
−0.086). Its base loss is 0.011 worse than halves, so the loss after the step improves by 0.006 (1.737 against 1.743;
two-pass 1.721). At the trained step sizes, it cuts the step's damage to unrelated text from +0.089 to +0.031 (two-pass
+0.012), so it does what the unrelated term is for. The 384 × 6 model's halves step was already selective (it kept
75–92% of the two-pass benefit without the term), which may be why the term added little there. One seed.

Two-pass without the unrelated term at 768 × 12 gets −0.047 for one window and −0.074 for four. So at this size the
unrelated term explains about half of the gap between halves and two-pass (−0.038, −0.047, −0.057), unlike at 384 × 6,
where it explained all of it. The term also helps halves more than two-pass at this size (+0.017 against +0.010), the
opposite of 384 × 6 (+0.002 against +0.012). At the trained step sizes, two-pass's step damages unrelated text by
+0.058 without the term and +0.012 with it. The unrelated pass with `--onepass_keys` is worse at 768 × 12 than without
it (−0.045 against −0.055 for one window), although it was better at 384 × 6 (−0.067 against −0.062). So the keys
option is not reliably useful for one pass, and the unrelated pass without it is the best one-pass variant at 768 × 12.
All of these are one seed.

With G = 8 at 768 × 12, halves's step doubles (−0.075 against −0.038) and is more useful than the two-pass step with
mixed group sizes (−0.057), but the batches of 8 files cost 0.064 of base loss, so the loss after the step is worse.

**Several steps on the same window at deployment** (`multistep.py`, question 8 of the analyses file). The best Δ_same
with up to 32 steps, against one step (one window, Δ_unrel ≤ 0.005): two-pass −0.112 → −0.136 (+21%), halves −0.097 →
−0.111 (+15%), in order −0.106 → −0.114 (+7%), in order with keys −0.116 → −0.125 (+8%), across steps −0.135 → −0.138
(+2%), plain with learned step sizes −0.047 → −0.074 (+58%). At Δ_unrel ≤ 0.001, more steps gain nothing for any
one-pass model. The models trained with one step per window in order (in order, across steps) gain the least from more
steps at deployment, but their single step is already as good as the two-pass model's best multi-step result.

**Compared with in-context learning** (`inbatch/incontext.py`, question 8). Every read window is split into a 128-token
prefix and the 128 tokens after it. In context, the prefix lowers the loss of the second half by 0.48. One SGD step on
the prefix alone (then the second half scored alone) gets, at Δ_unrel ≤ 0.001 and ≤ 0.005: plain with learned step
sizes 11% and 21% of that, two-pass 20% and 41%, halves 15% and 26%, across steps 25% and 43%.

**Cost** (A100, training step time relative to plain training on the same batch, top 3 MLPs plastic, copies form,
from 60-step runs; `inbatch/tests/onepass_timing.sh`):

| Model, batch × window | plain (s/step) | halves | in order | across steps | two-pass `keys` |
|---|---|---|---|---|---|
| 384 × 6, 64 × 256 | 0.026 | 1.35 | 2.2 | 1.9 | 3.4 |
| 768 × 12, 64 × 256 | 0.097 | 1.30 | 1.78 | 1.98 | 2.5 |
| 1024 × 16, 64 × 256 | 0.215 | 1.25 | 1.66 | 1.81 | 2.1 |
| 384 × 6, 16 × 1024 | 0.027 | 1.21 | 1.97 | 1.26 | 3.4 |
| 768 × 12, 16 × 1024 | 0.102 | 1.12 | 1.36 | 1.24 | 2.4 |

With all linear weights plastic (768 × 12, 16 × 1024): halves 1.87, two-pass 8.4. At 64 × 256 the all-linear runs of the
768 and 1024 models ran out of memory in the copies form (the per-group copies of 84 or 112 matrices).

Halves in the attention form (`inbatch/tests/onepass_timing_attention.sh`, same setup, mixed group sizes):

| Model, batch × window | plain (s/step) | top 3 MLPs | all linear weights | top 3 MLPs, one window writes | all linear, one window writes |
|---|---|---|---|---|---|
| 384 × 6, 64 × 256 | 0.026 | 1.24 | 2.10 | 1.26 | 2.13 |
| 768 × 12, 64 × 256 | 0.097 | 1.09 | 1.88 | 1.09 | 1.80 |
| 1024 × 16, 64 × 256 | 0.189 | 1.11 | 1.75 | 1.10 | 1.71 |
| 768 × 12, 16 × 1024 | 0.105 | 1.18 | 2.41 | 1.15 | 2.13 |

(Two-pass `keys` with all linear weights, 768 × 12, 64 × 256: 8.8.) Across training steps with the write/read split
(`inbatch/tests/stream_timing.sh`, first half of each group writes, top 3 MLPs): 2.0 times plain in the copies form and
2.1 in the attention form for the 384 × 6 model, 2.1 and 1.5 for the 768 × 12 model, against 1.35 and 1.15 for halves
within a step in the attention form with G = 8. Across steps costs more because every row runs the read (the writing
rows with zero values), every row's keys are padded to the longest, and the keys are copied into new buffers every step.
With all linear weights plastic, the 768 × 12 model ran out of memory across steps (the kept keys of 84 matrices).

With groups of 8 (`inbatch/tests/onepass_timing_G8.sh`, 64 × 256), times plain:

| Model | halves, copies | halves, attention | all linear, copies | all linear, attention | two-pass `keys` | two-pass `keys`, all linear |
|---|---|---|---|---|---|---|
| 384 × 6 | 1.29 | 1.33 | 2.16 | 2.41 | 3.56 | 7.3 |
| 768 × 12 | 1.21 | 1.16 | 2.33 | 2.15 | 2.55 | 9.1 |

So with all linear weights plastic, halves costs a bit over twice plain training with either form, against about 9
times for two-pass. With all linear weights plastic, the read of the
earlier tokens costs about $1.5\, T_\text{earlier} / d$ times the layer's own matrix products (18 $d$ per token per
earlier token, against 12 $d^2$ per token), which is about 1 for these models, and shrinks with the width. The copies
form has the opposite trade-off (its cost grows with the number of groups, not with their tokens), so the cheaper form
can be chosen per model.

Where the overhead of halves goes (`inbatch/tests/bench_onepass.py`, random tokens, 768 × 12, 64 × 256): plain training
split into two micro-batches costs 1.05 times plain. Halves in the copies form costs 1.78 (G = 2), 1.36 (G = 4) and
1.25 (G = 8) times plain: the copies cost the most when there are many small groups. In the attention form, halves costs
1.13 (G = 2) and 1.15 (G = 4) times plain. So, apart from the per-group bookkeeping, one-pass halves costs what gradient
accumulation over two micro-batches costs. (The 384 × 6 model is too small for this: there, even eight plain
micro-batches cost 3.1 times one batch, from kernel launches.)

**Stability.** In order with 42 plastic matrices diverged (NaN at step 6750, and again at step 6688 when rerun), and
so did three runs across training steps: two with the keys option (steps 3000 and 12750) and one without (step 2532, the
rerun of the across-steps run that measures staleness; the first run of that configuration survived 24k steps). Halves,
and in order with the top 3 MLPs, trained stably in every run. The diagnostic at the divergence of the across-steps runs:
the largest step relative to its matrix (`step_rel_max`, over rows and matrices) is about 5% in every logged step, and
then 7·10⁹ (keys) and 4·10⁷ (no keys) at the step that breaks, with a row loss of 10³³ and 10²⁵. So one row's step ran
away within a few training steps. In order with 42 matrices breaks at the same training step in both runs (step 6687):
there, the windows of the first round have loss 2.4 and those of the later rounds 5·10²⁴, so the steps ran away over
the 8 rounds of one batch.

The reason is that the steps are sequential: in order and across steps, each window's gradient is taken at weights
already moved by the earlier windows' step, and joins the step. A step that is too large gives a large loss on the next
window, a large gradient, and a still larger step. With the keys option, the doubled step in the backward pass also
inflates the output gradients that the lower matrices' steps are made of. Halves has no such loop: every gradient in a
step is taken at the model's own weights, and there is one step, as at deployment.

In formulas: with the windows' losses near $\theta$ approximated by quadratics with Hessians $H_r$, the sequential rule
moves the plastic weights by $\delta_{r+1} = (I - \eta H_r)\,\delta_r - \eta g_r$, so a direction in which $\eta$ times
the curvature exceeds 2 grows geometrically with the number of windows. One step on gradients taken at $\theta$ moves
them by $-\eta \sum_r g_r$, linear in $\eta$: too large a step size overshoots, and the loss rises quadratically,
which the training gradient of $\eta$ then corrects. Training pushes the step sizes up as long as larger steps help
(in the TTT-E2E runs, too, the best inner step size was near the edge of stability), so with the sequential rule, a batch
with an unusually sharp file can cross the edge and break the run before the optimizer can react.

**The write/read split.** The same structure works across training steps (`--stream --onepass_write half` or `1`): in
each row's group, the first windows write (they run with no step, and their gradients make the step) and the later ones
only read it. Then every step is made of gradients taken at the model's own weights (at the parameters of the training
step that wrote them), no window's gradient is taken at weights moved by a step, and training uses exactly the deployment
rule. Within a training step, `--onepass_rounds 2 --onepass_write 1` makes one window per group write and the others read
its step: every reading window then trains exactly the one-window deployment step, which question 8 of the analyses file
asks to put the emphasis on. Results are pending.

**Staleness across training steps** (`--staleness_every`, `objective.stream_staleness`: recompute each row's step at the
current parameters, from its stored earlier windows, and compare). For the sequential rule, early in training:

| Training step | Relative difference of the steps | Cosine | Loss with no step | With the carried step | With the recomputed step |
|---|---|---|---|---|---|
| 250 | 0.08 | 0.997 | 5.133 | 4.878 | 4.872 |
| 1000 | 0.24 | 0.973 | 3.849 | 3.476 | 3.451 |
| 2500 | 0.45 | 0.911 | 2.565 | 2.321 | 2.299 |

So at the peak learning rate, the carried step is noticeably out of date: it gives about 8% less benefit than the
recomputed one (0.244 against 0.266 at step 2500). Part of the difference is the sequential rule itself, which amplifies
small differences in the early windows' gradients. The runs with the write/read split measure it without that.

**Step dropout across training steps** (`--onepass_drop`; these two runs had a bug, since fixed: a dropped window also
restarted its row's step). Base loss and benefit trade about one for one: base loss 1.968, 1.966, 1.959 and Δ_same
(1 window, ≤ 0.001) −0.078, −0.073, −0.066 for dropout 0, 0.2, 0.4, so the loss after the step stays at 1.890 to 1.893.

**Deployment with one step per window** (`multistep.py --sequential`, 4 windows): it helps every model by about the same
small amount, whether the model was trained with one step per window or not (in order: −0.075 to −0.079 at ≤ 0.001 and
−0.141 to −0.164 at ≤ 0.005; two-pass: −0.108 to −0.111 and −0.176 to −0.192).
