# One-pass in-batch learning

Work in progress (started 2026-12-09, overnight). The goal is in-batch learning at about the cost of normal training: one
forward pass and one backward pass per window. The notation is the one of [IN_BATCH_LEARNING.md](IN_BATCH_LEARNING.md)
(sections 3 to 8). Results are in [IN_BATCH_LEARNING_ANALYSES.md](IN_BATCH_LEARNING_ANALYSES.md), question 9.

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
  computed with parameters up to $G-1$ optimizer updates old.

**What a step costs.** Each group runs with its own copy of every plastic matrix, $W_m - \eta_m S_{m,k}$, where
$S_{m,k}$ is the group's summed gradient so far ($K$ copies, built on the fly). A linear layer in normal training costs
three matrix products per window: the output in the forward pass, and in the backward pass the gradient of the input and
the gradient of the weights. Here it is the same three, with the weight gradient computed per group instead of summed
over the batch. That per-group gradient $g_{m,k}$ then serves three purposes at once: it is added to $S_{m,k}$ (the step
for the group's later windows), its sum over the groups is the gradient of $W_m$, and $-\sum_k \langle S_{m,k},
g_{m,k} \rangle$ is the gradient of $\eta_m$ (`model.GroupLinear`). So the arithmetic is that of normal training. The
extra cost is memory traffic: the $K$ copies of the plastic matrices, which for large models would favour the linear
attention form of section 7 of IN_BATCH_LEARNING.md (its cost relative to the layer is about $T (d_\text{in} +
d_\text{out}) / (d_\text{in} d_\text{out})$, which shrinks as the model gets wider).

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
weights, so it is trained directly. With group sizes drawn from 1, 2, 4, 8, that is 47% of the windows. (At the character
level, dropping the plain term of the two-pass objective, `w_plain 0`, cost nothing.) The unrelated term of the
two-pass objective has no counterpart yet. It could be added by giving the first window of a group the step of the
previous group in its row.

**It is first-order only.** It is, like the `first_order` option. At the character level, `first_order` and `keys` gave
the same results (IN_BATCH_LEARNING_RESULTS.md, Phase 2). The `keys` option can also be had for free, in expectation,
because of the random order. For a pair of windows $j$ before $r$, the `keys` option adds the gradient through window $j$'s
keys, which would need window $j$'s graph (gone by the time window $r$ runs). But the gradient through window $r$'s keys,
for the reverse pair, is the same quantity to first order as the gradient that already reaches window $r$'s queries: both
inject $-\eta \, D_r \, g_{m,j}$ (window $r$'s output gradients times window $j$'s gradient) at the inputs of matrix $m$ in
window $r$'s graph. So doubling the step's contribution to the input gradients in window $r$'s backward pass adds the
reverse pair's keys term, and over the random order this gives the pair structure of the `keys` option. (The doubled
term also changes the output gradients that later windows use as their step, by $O(\eta)$, which changes the step at
$O(\eta^2)$.) Not implemented yet. The `exact` option has no such shortcut: its extra term goes through the backward pass
of the writing window.

## 5. Deployment

With one window, the deployment step is the same as for the two-pass models: one SGD step on that window, from the
model's own weights. With several windows, the rule that matches training is to take the steps one window at a time, in
order. The two-pass rule (one step on the summed gradients, all at the model's own weights) is the same to first order.

## 6. Results

(to be filled in)
