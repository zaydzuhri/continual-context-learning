# Theory: TTT-E2E and the cheaper outer loops

This document describes what every architecture in `architecture/` computes, with the math. Results are in `RESULTS.md`, and the
history and setup are in `NOTES.md`.

## 1. Setup and notation

- A training sequence has $T = 256$ tokens, split into $n = T/b = 16$ **chunks** of $b = 16$ tokens: $c = 1, \dots, n$.
- The attention is a sliding window of $w = 32$ tokens, in all 6 blocks.
- The **fast weights** $W$ are what TTT updates: the 3 matrices of the SwiGLU MLP of each of the last 3 blocks,
  $W = \{W_1^l, W_2^l, W_3^l\}_{l=4,5,6}$, with
  $\mathrm{MLP}(u) = W_3\,\big(\mathrm{silu}(W_1 u) \odot W_2 u\big)$.
- $\phi$ is the trained starting value of the fast weights: the normal parameters of those MLPs.
- $\theta$ is every other parameter (embeddings, attention, norms, the other MLPs, lm head).
- $\ell_c(W)$ is the mean next-token cross-entropy on the $b$ tokens of chunk $c$, predicted with fast weights $W$.
  Through the attention, chunk $c$ also sees the keys and values of the $w$ tokens before it, from the kv cache.
- $\eta = 1$ is the inner (TTT) learning rate.

## 2. Test-time training (the same for every architecture, unless stated)

At test time the model goes through the sequence one chunk at a time:

$$
\text{score chunk } c \text{ with } W_{c-1}, \qquad
W_c = W_{c-1} - \eta_c \, \nabla_W \ell_c(W_{c-1}), \qquad W_0 = \phi .
$$

Chunk $c$ is predicted **before** TTT trains on it, so the loss of $\ell_c(W_{c-1})$ is a true test loss.

**Inner gradient clipping.** As in the official code, the gradient of each sequence (all 9 matrices together) is clipped
to norm 1, which is the same as a per-chunk learning rate
$\eta_c = \eta / \max\big(1, \lVert \nabla_W \ell_c(W_{c-1}) \rVert\big)$. Without it, the inner loop diverges at $\eta = 1$.

**The kv cache is constant for the inner gradient.** The keys and values of earlier chunks were computed with older fast
weights, and $\nabla_W \ell_c$ only goes through the tokens of chunk $c$ itself.

**An alternative test rule: parallel** (`eval_checkpoint.py --test_rule parallel`). Every step is taken at $\phi$:

$$
\text{score chunk } c \text{ with } \phi - \sum_{s<c} \eta_s\, \nabla_W \ell_s(\phi), \qquad
\eta_s = \eta / \max\big(1, \lVert \nabla_W \ell_s(\phi) \rVert\big).
$$

- This is V6's training objective used at test time, i.e. the fast weight layers of Clark et al. (2022), with our MLPs.
- A chunk's step needs only $\phi$ and the chunk (and the keys and values of earlier tokens, from a pass at $\phi$), not
  the steps before it. So a whole prompt's steps can be computed in one pass, and a chunk can be scored as soon as the
  earlier steps are summed.
- It only works for a model trained exactly through it (V6 `--exact`): RESULTS.md, "A different approach".
- The handoff keeps the sequential rule. Everything else in this document is about it.

## 3. The outer loops (training)

Every architecture trains $\theta$ and $\phi$ with AdamW on some outer loss, then is evaluated with the same test-time TTT
(section 2). Only the outer loss and its gradient differ.

### V1, TTT-E2E (`ttt_e2e`): the full meta-gradient

$$
\mathcal{L}_{\mathrm{E2E}}(\theta, \phi) = \frac{1}{n} \sum_{c=1}^{n} \ell_c(W_{c-1}),
\qquad W_{c-1} = W_{c-1}(\theta, \phi) \text{ by the inner loop above.}
$$

The gradient goes back through every inner step, including the second-order term. With $W$ flattened into one vector,
$g = \nabla_W \ell_c(W_{c-1})$, $H = \nabla^2_W \ell_c(W_{c-1})$ (symmetric) and $\hat g = g / \lVert g \rVert$, the product
rule on $W_c = W_{c-1} - \eta_c\, g$ gives $\partial W_c / \partial W_{c-1} = I - \eta_c H - g\, (\nabla \eta_c)^\top$, so

$$
\frac{\partial W_c}{\partial W_{c-1}} =
\begin{cases}
I - \eta\, H & \lVert g \rVert < 1 \ (\eta_c = \eta \text{ is constant}), \\[4pt]
I - \dfrac{\eta}{\lVert g \rVert}\,\big(I - \hat g \hat g^\top\big)\, H & \lVert g \rVert > 1,
\end{cases}
$$

using $\nabla_W \lVert g \rVert = H \hat g$ in the clipped case. A clipped step always has length $\eta$, so a change of
$W_{c-1}$ can only rotate it: the projector removes the component along $\hat g$. Backprop never forms these
$P \times P$ matrices; it multiplies vectors by their transposes, and every $H v$ is one double backward (`create_graph`).
This needs gradients of gradients through the attention, and it is sequential across the 16 chunks.

### V0, TTT-naive (`ttt_naive`): no meta-learning

$$
\mathcal{L}_0(\theta, \phi) = \frac{1}{n} \sum_{c} \ell_c(\phi).
$$

This is a plain sliding-window transformer. TTT only happens at test time, on a model that was never trained for it. It is
the floor for the fraction-recovered metric (section 6).

### V2, first-order (`ttt_truncated`, `meta_steps = 1`)

V2 runs the same sequential inner loop as V1, but treats every inner step as a constant: $\partial W_c / \partial W_{c-1} := I$.
The implementation is a straight-through cut before every chunk:

$$
\tilde W_{c-1} = \phi + \mathrm{sg}(W_{c-1} - \phi),
$$

where $\mathrm{sg}$ is stop-gradient. $\tilde W_{c-1}$ has the value of $W_{c-1}$ and derivative $I$ with respect to $\phi$. So

$$
\nabla_\phi \mathcal{L}_{\mathrm{V2}} = \frac{1}{n}\sum_c \nabla_W \ell_c(W_{c-1}),
$$

the inner gradients themselves, at the adapted weights. This is (first-order MAML =) Reptile: it moves $\phi$ toward where
TTT goes. There are no gradients of gradients, but it is still sequential.

- Our version keeps the outer graph through the kv cache: the attention of chunk $c$ to earlier chunks still gets its
  gradient. Only the dependence of the updates on $\phi$ is cut.
- The handoff's sanity identity $\nabla_\phi = (\phi - W_n)/(\eta n)$ doesn't hold here, because of the clipping and
  because $\ell_c$ also reaches $W$ through the keys and values of earlier chunks.

### V5, truncated (`ttt_truncated --meta_steps k`)

V5 cuts every $k$ chunks instead of every chunk. It is exact within blocks of $k$ inner steps and first-order across
them. $k = 1$ is V2, and $k \ge n$ is V1; the float64 tests check both.

### V4, one-step (`ttt_one_step`): parallel, one update per chunk

Every chunk $c$ is scored with **one** inner step from $\phi$, taken on an earlier **source** chunk $s = c - o$:

$$
W^{(c)} = \phi - \eta_s \nabla_W \ell_s(\phi), \qquad
\mathcal{L}_{\mathrm{V4}} = \frac{1}{n}\sum_c \ell_c\big(W^{(c)}\big),
$$

and chunks with $c \le o$ are scored with $\phi$.

- All the $\nabla_W \ell_s(\phi)$ are taken at $\phi$, so they don't depend on each other. All chunks go at once.
- The default $o = \lceil w/b \rceil + 1 = 3$ picks the most recent chunk the attention of $c$ can't see directly (if
  attention can see the source, the step carries little signal). With 6 stacked layers the receptive field is
  $6 \cdot 31 = 186$ tokens, so the source is still visible indirectly. $o = 1$ is the handoff's ablation.
- **First-order (V4):** $\mathrm{sg}$ on the step, $W^{(c)} = \phi - \mathrm{sg}(\eta_s \nabla_W \ell_s(\phi))$.
- **Exact (V3, `--exact`):** the gradient goes through the step, a double backward through the attention.

### V6, parallel (`ttt_parallel`): every earlier chunk's step, all at $\phi$

V6 is new; it is not in the handoff. V4 sees one update per chunk, while test time accumulates up to 15. V6 keeps V4's
parallelism but gives chunk $c$ the sum of the steps of **all** chunks up to $c - o$ (default $o = 1$, as at test time):

$$
W^{(c)} = \phi - \sum_{s \le c - o} \eta_s \nabla_W \ell_s(\phi),
\qquad \mathcal{L}_{\mathrm{V6}} = \frac{1}{n}\sum_c \ell_c\big(W^{(c)}\big).
$$

This is the test-time loop (section 2) with every inner gradient taken at $\phi$ instead of at $W_{s-1}$. To first order,

$$
\nabla \ell_s(W_{s-1}) = \nabla \ell_s(\phi) + \nabla^2 \ell_s(\phi)\,(W_{s-1} - \phi) + \dots,
$$

so V6 drops the curvature correction between steps. It is also the "mini-batch TTT" of the TTT-Linear paper, with the
whole sequence as one mini-batch whose updates are applied causally. It is first-order by default, and exact with
`--exact`.

### V7, Picard (`ttt_picard --picard_iters K`): V6, iterated toward the test-time trajectory

V7 is new too. V6's weights are not the ones test time produces, because every step is taken at $\phi$. V7 corrects this
with **Picard (fixed-point) iterations**, each of them parallel over the chunks. Write $\Delta_s^{(k)}$ for the step of chunk
$s$ after iteration $k$:

$$
\Delta_s^{(0)} = 0, \qquad
W_{s-1}^{(k-1)} = \phi - \sum_{r < s} \Delta_r^{(k-1)}, \qquad
\Delta_s^{(k)} = \eta_s^{(k)}\, \nabla_W \ell_s\big(W_{s-1}^{(k-1)}\big),
$$

and then every chunk is scored with the weights of the last iteration:

$$
\mathcal{L}_{\mathrm{V7}} = \frac{1}{n}\sum_c \ell_c\big(W_{c-1}^{(K)}\big).
$$

- **$K = 1$ is V6.** All steps are taken at $\phi$.
- **Each iteration makes one more chunk exact.** Chunk 1 is always at $\phi$, which is exact, so its step is exact after
  iteration 1. Chunk 2's weights $\phi - \Delta_1$ are then exact, so its step is exact after iteration 2, and so on.
  With $K = n - 1$ every chunk is scored with exactly the test-time weights $W_{c-1}$, and the loss *is* the TTT-E2E loss.
  - With first-order (default), its gradient is then exactly V2's.
  - With `--exact` (the graph goes through all the iterations), its gradient is exactly V1's: after $n-1$ iterations the
    loss is the same function of $(\theta, \phi)$ as V1's, so it has the same derivative.

  The float64 tests check $K = 0$ (= V0), $K = 1$ (= V6), and $K = n-1$ (= V2, = V1).
- **The keys and values follow the iterations too.** Each iteration first runs a forward pass where every chunk uses its
  weights $W_{s-1}^{(k-1)}$. This gives the context: exactly what the kv cache would hold at test time if those weights
  were the true ones. Then it runs the context-attention pass of section 4 at those weights, to get the steps.
- **First-order (default):** the steps are constants. The iterations then run without an outer graph, and only the final
  scoring pass is differentiated:
  $\mathcal{L} = \frac1n \sum_c \ell_c\big(\phi - \mathrm{sg}(\textstyle\sum_{r<c} \Delta_r^{(K)})\big)$.
- **Cost:** about $1 + 2K$ passes over the TTT blocks, each with the $T \times T$ linear attention of V6. That is far less
  than V2's 16 sequential chunk passes when $K$ is small.

  Small $K$ helps when the inner gradients change slowly along the trajectory. The error after $K$ iterations is of the
  order of the $K$-th power of $\eta \lVert \nabla^2 \ell \rVert$ (a Neumann series), times the number of steps.

### V8, parallel with recent steps exact (`ttt_parallel_mixed --meta_steps m`)

V8 has V6's loss: chunk $c$ is scored with $\phi - \sum_{s<c} \Delta_s(\phi)$, every step $\Delta_s(\phi) = \eta_s
\nabla_W \ell_s(\phi)$ taken at $\phi$. Only the gradient differs. It goes *exactly* through the steps of the $m$
chunks just before $c$, and treats the older ones as constants:

$$
W^{(c)} = \phi \;-\; \sum_{c-m \le s < c} \Delta_s(\phi) \;-\; \mathrm{sg}\Big(\sum_{s < c-m} \Delta_s(\phi)\Big).
$$

- $m = 0$ is V6 (first-order), and $m \ge n-1$ is V6 `--exact`. The float64 tests check both.
- **Why.** The second-order term of a step is MAML's "what to store": $-\eta H_s g_t$, how chunk $s$'s update should change
  so that chunk $t$ benefits. First-order drops it, and recall suffers.
- The fully exact V6 games the proxy instead. Its gradient can shape all $c-1$ steps that are summed at $\phi$, and it
  learns a sequence-independent update that only helps under that sum (RESULTS.md, diagnostics).
- V8 keeps the second-order signal only from the most recent steps. That is where "store now, use soon" lives, and where
  the proxy is closest to the real trajectory.
- **Cost.** Like V6 `--exact`, because all the steps are built with `create_graph`: 0.21–0.23 s and 4.9 GB on an RTX 8000.

### V9, Picard with recent steps exact (`ttt_picard_mixed --picard_iters K --meta_steps m`)

V9 is to V7 what V8 is to V6. V8 takes every step at $\phi$, and with more than ~2 exact steps it starts to game that
proxy. V5 is exact within 4 steps of the *real* trajectory, and doesn't game. V9 puts V8's exact window on steps taken
where test-time TTT takes them.

1. $K-1$ first-order Picard iterations (V7) give every chunk $s$ approximate test-time weights, as constants:
   $\tilde W_{s-1} = \phi - \mathrm{sg}\big(\sum_{r<s} \Delta_r^{(K-1)}\big)$.
2. A last iteration takes every chunk's step there, keeping its graph (a gradient of a gradient):
   $\Delta_s = \eta_s \nabla_W \ell_s(\tilde W_{s-1})$.
3. Chunk $c$ is scored like in V8:

$$
W^{(c)} = \phi \;-\; \sum_{c-m \le s < c} \Delta_s \;-\; \mathrm{sg}\Big(\sum_{s < c-m} \Delta_s\Big).
$$

- The loss is V7's with $K$ iterations. The gradient goes through each recent step's direct dependence on $\phi$ (and on
  the lower blocks), at the corrected weights. It ignores how the corrections themselves depend on $\phi$.
- $K = 1$ is V8, and $m = 0$ is V7 (first-order). With $K = n-1$ the loss is TTT-E2E's. The float64 tests check all three.
- **Cost:** $K-1$ first-order iterations (cheap, no graph) plus one V8 step. See section 5.
- **Result:** with $K=2$ and $m = 4$ or $15$, it went to NaN within 50 steps (0.30 s/step on an RTX 8000), like V7 `--exact`.
  Not pursued further.

### V10, parallel with exact keys (`ttt_parallel_keys`)

V10 has V6's loss. Its gradient keeps the part of the dropped "write" term that needs no gradient of a gradient
(section 7). In the dual form chunk $c$ computes

$$
x\, W^{(c)\top} = x\, \phi^\top - \sum_{s<c} \big(x\, U_s^\top\big)\; \eta_s(U_s)\; \mathrm{sg}(D_s) ,
$$

and the outer gradient goes through the keys $U_s$ (the inputs of the matrix at chunk $s$, plain activations) and through
the clipping $\eta_s$, which depends on them. It does not go through the values $D_s$ (gradients at the outputs).
- The model can learn **where** to write, i.e. which features of chunk $s$ an update is keyed on so that later queries
  hit it, but not **what** to write.
- It is exact (no Taylor expansion) for every pair of chunks, not only the recent ones like V8.
- **Risk:** like V6 `--exact`, it may game the proxy, e.g. with a key component shared across sequences. Its control C10
  checks this.
- **Cost:** 0.16 s and 3.7 GB per step (RTX 8000), against 0.11 s / 2.7 GB for V6 and 0.22 s / 4.8 GB for V8.
- **Tests:** the loss equals V6's. The gradient equals autograd and finite differences of the loss with every $D_s$ frozen
  at its value.
- **Result:** F = 0.93 and R = 0.81 (V6: 0.94 and 0.60, V8: 0.94 and 0.80). The control C10 gets F best 0.03. Exact
  through the keys of all the steps doesn't game the proxy, while exact through keys and values (V6 `--exact`) does. So
  the recall gap of first-order training is about where to write, and the gaming comes through the values.

### The controls: C2, C4, C6, C7, C8, C10 (`*_other_seq`)

Each variant's control scores sequence $j$ with updates computed on sequence $\pi(j) = j + 1 \bmod B$ of the batch:
- C2: the TTT weights of the other sequence's own chain.
- C4: the one-step update of the other sequence's chunk $s$.
- C6: the sum of the other sequence's steps.
- C7: the other sequence's steps after its own $K$ Picard iterations ($K = n-1$ gives C2).
- C8: V8 with the other sequence's steps (same gradient structure).
- C10: V10 with the other sequence's steps (the gradient goes through that sequence's keys).

The updates then carry no information about the scored sequence. A Reptile-style outer loop can help ordinary LM training
by itself, the way the Lookahead optimizer or DiLoCo do. So if a variant ≈ its control, its gain is that optimizer effect,
not the model learning to use within-sequence updates.

## 4. How the parallel variants compute the inner gradients

### The context pass

For V3, V4 and V6 we need $\nabla_W \ell_s(\phi)$ for every chunk $s$ in one pass, each one exactly the inner gradient of
the sequential loop. At test time chunk $s$ sees the earlier chunks through a kv cache that is constant for its inner
gradient. To reproduce that:

1. A normal forward pass at $\phi$ gives every token's keys and values: the **context**.
2. A second pass over the TTT blocks: the queries of chunk $s$ attend to the keys and values of its own tokens from this
   pass, and to those of the other chunks from the context pass. The values are identical (everything is at $\phi$), but
   the loss of chunk $s$ now only reaches the fast weights through chunk $s$'s own tokens.
3. One backward of $\sum_s \ell_s$ then gives, at every token, the gradient of **its own chunk's** loss.

The blocks below the TTT blocks don't depend on $W$, so their output is computed once and shared by all passes.

### Low-rank steps (dual form)

A fast-weight matrix $W \in \mathbb{R}^{\text{out} \times \text{in}}$ maps the input $u_i$ of token $i$ to $y_i = W u_i$.
Its gradient on chunk $s$ is a sum of $b$ outer products:

$$
\nabla_W \ell_s = \sum_{i \in s} \delta_i u_i^\top = D_s^\top U_s,
\qquad \delta_i = \frac{\partial \ell_s}{\partial y_i},
$$

with $D_s \in \mathbb{R}^{b \times \text{out}}$ and $U_s \in \mathbb{R}^{b \times \text{in}}$ stacking the rows of the chunk. It
has rank at most $b = 16$, so a token $v$ of the scored chunk never needs the updated matrix:

$$
\big(W - \eta_s D_s^\top U_s\big) v = W v - \eta_s D_s^\top (U_s v),
\qquad\text{or for all rows at once:}\quad
V\big(W - \eta_s D_s^\top U_s\big)^{\!\top} = V W^\top - \eta_s\,(V U_s^\top)\,D_s .
$$

The clipping norm is computed the same way, with $b \times b$ matrices:

$$
\lVert D_s^\top U_s \rVert_F^2 = \operatorname{tr}\!\big(D_s^\top U_s U_s^\top D_s\big) = \sum_{i,j} (D_s D_s^\top)_{ij}\,(U_s U_s^\top)_{ij}.
$$

$D$ comes from a backward to the matrix outputs $y$ (`autograd.grad` with respect to $h_1, h_2$ and the MLP output), and $U$ is the
matrix inputs from the forward. With `create_graph` (V3, exact V6) the outer gradient goes through both.

This is an exact rewrite, not an approximation. The float64 tests compare it with building one copy of the weights per
chunk: loss and gradients agree to 1e-14. The cost at batch 32 drops from 0.71 s / 16 GB to 0.11 s / 2.8 GB per step.

**V6 is a causal linear attention.** With a chunk-causal mask $M_{ij} = [\,\mathrm{chunk}(j) \le \mathrm{chunk}(i) - o\,]$ and
$\eta$ folded into the rows of $D$,

$$
Y = V W^\top - \big( (V U^\top) \odot M \big)\, (\eta \odot D),
$$

a $T \times T$ product per matrix: the cost of one more attention layer.

## 5. Costs (batch 32, seq_len 256, per training step)

`tests/check_models.py` and `tests/time_steps.py` measure the step time (forward and backward) and the peak memory.

| | V0 | V1 | V2 | V5 (k=4) | C2 | V4 | V3 | V6 | V6 exact | V7 K=2 | V7 K=3 | V7 K=2 exact |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RTX 8000 | 0.06 s | 0.69–0.85 s | 0.51–0.65 s | 0.79 s | 0.83 s | 0.11 s | 0.20 s | 0.12 s | 0.21 s | | | |
| L40S | | 0.41–0.47 s | 0.32 s | | | 0.04 s | | 0.05 s | | 0.07 s | 0.09 s | 0.16 s |
| memory | 1.7 GB | 12.8 GB | 7.5 GB | 12.0 GB | 12.3 GB | 2.8 GB | 4.9 GB | 2.8 GB | 4.9 GB | 2.3 GB | 2.3 GB | 8.2 GB |

The sequential variants (V1, V2, V5, C2) are launch-bound: 16 chunks, each with several small kernels. Their time depends
on the node's CPU as much as on the GPU, hence the ranges. The parallel ones (V4, V6, V7) are a few large matrix products.
First-order V7 runs its iterations without an outer graph, so it needs less memory than V6.

## 6. Evaluation

All models are evaluated with test-time TTT (section 2) on 40 fixed validation batches of 32 sequences.

- **Loss per position**, and $L_{\mathrm{lq}}$, the mean over the last quarter of the positions (192–255), where
  long context matters most.
- **Fraction of TTT-E2E's gain recovered:**
  $$F = \frac{L_{\mathrm{lq}}(\mathrm{V0}) - L_{\mathrm{lq}}(\mathrm{Vx})}{L_{\mathrm{lq}}(\mathrm{V0}) - L_{\mathrm{lq}}(\mathrm{V1})}.$$
  $F = 1$ matches V1, and $F = 0$ is no better than plain TTT on a model not trained for it. **F best** compares every
  model (V0 and V1 included) at its own best test-time lr from the sweep below.
- **TTT off** ($\eta = 0$ at test time): whether the meta-objective hurts the base model.
- **Test-time $\eta$ sweep** (0.5×, 1×, 2×): first-order and one-step models may prefer another $\eta$.
- **Recall probe:**
  - Sequences are $[A, F, A]$: a 64-token validation passage $A$, 128 tokens of other text $F$, then $A$ again.
  - The second $A$ starts 192 tokens after the first, beyond the 186-token reach of the stacked attention. So only
    memory outside the attention (TTT, or full attention) can make it easier.
  - Reported: the loss on $A$ the first time, the second time, and the difference (`recall_gain`).
  - **R**, the recall analogue of $F$, with $r$ the loss on the second copy:
    $$R = \frac{r(\mathrm{V0}) - r(\mathrm{Vx})}{r(\mathrm{V0}) - r(\mathrm{V1})}.$$
  - `eval_checkpoint.py --recall_gap 896 --seq_len 1024` puts the second copy 896 tokens later, so the memory has to
    survive 56 more TTT steps.

### Diagnostics (`diagnose.py`)

These run on a trained checkpoint, on 4 fixed validation batches.

1. **Picard gap.** The loss of $K$ Picard iterations, $\frac1n\sum_c \ell_c(W^{(K)}_{c-1})$, for $K = 0, 1, 2, 3, 4, 6, 8$,
   next to the test-time TTT loss (which equals $K = n-1$). It measures how far the parallel approximations (V6 is $K=1$)
   are from the trajectory the model actually sees at test time.
2. **Gradient alignment.** The cosine between the inner gradients at $\phi$ of two chunks:
   $\cos(g_s, g_t)$ with $g_s = \nabla_W \ell_s(\phi)$. It is reported for $s < t$ of the same sequence by distance
   $t - s$, and for chunks of different sequences. With low-rank gradients, the inner products are cheap:
   $\langle D_s^\top U_s, D_t^\top U_t \rangle = \sum_{ij} (D_s D_t^\top)_{ij} (U_s U_t^\top)_{ij}$.
   MAML's cross terms reward $g_s \cdot g_t$, so meta-learning should raise the same-sequence cosines above the
   different-sequence ones.
3. **What first-order drops.** One inner step on $s$ and the outer loss on $t$ give the meta-gradient (Nichol et al.)
   $$
   g_{\mathrm{MAML}} \approx \bar g_t - \eta\, \underbrace{H_t\, g_s}_{\text{kept by first-order}} - \eta\, \underbrace{H_s\, g_t}_{\text{dropped}} ,
   $$
   with gradients and Hessians at $\phi$. Both terms are measured summed over all pairs $s < t$ of a sequence and
   averaged over the batch, as gradients on the fast weights:
   $\sum_{s<t} H_t g_s = \nabla_W \sum_{s<t} g_t \cdot \mathrm{sg}(g_s)$ and
   $\sum_{s<t} H_s g_t = \nabla_W \sum_{s<t} g_s \cdot \mathrm{sg}(g_t)$. The script reports their norms and the cosine
   between them. If the dropped term is small, or points the same way as the kept one, first-order loses little.
   - The kept term teaches the model to *use* stored updates.
   - The dropped term teaches it *what to store*.

**How to read it** (from the handoff):
- A cheap variant with $F$ near 1 that beats its control means the expensive outer loop isn't needed.
- V3 ≫ V4: the second-order term matters.
- V2 ≫ V4: training through many updates matters.
- V2 ≈ C2: the gain is a generic optimizer effect.

## 7. What the literature says about these results

A literature pass (2026-12-08) found prior theory for most of what we see. The pieces:

### Why first-order is enough for the loss: read and write terms

For two chunks $s < t$ and one step $W = \phi - \eta g_s(\phi)$, with gradients and Hessians at $\phi$:

$$
\nabla_\phi\, \ell_t\big(\phi - \eta g_s(\phi)\big) \;=\; (I - \eta H_s)\, \nabla \ell_t(W)
\;\approx\; g_t \;-\; \eta\, \underbrace{H_t g_s}_{\text{read}} \;-\; \eta\, \underbrace{H_s g_t}_{\text{write}} .
$$

- **First-order** evaluates $\nabla\ell_t$ at the updated weights, so it keeps $g_t - \eta H_t g_s$. That is the **read**
  term: make chunk $t$ benefit from the update it receives.
- It drops the **write** term $H_s g_t$: make chunk $s$'s update one that chunk $t$ can use.
- Their sum is $-\eta\, \nabla(g_s \cdot g_t)$, the gradient-alignment term of Reptile, MER and Fish.
- **Nichol et al. (2018)** show that first-order MAML and Reptile still increase $g_s \cdot g_t$. The argument swaps $s$
  and $t$: if the pairs $(s, t)$ and $(t, s)$ are equally likely (exchangeable minibatches),
  $\mathbb{E}[H_t g_s] = \mathbb{E}[H_s g_t]$, and the read term alone carries the alignment, with half the weight the
  exact gradient gives it: $\mathbb{E}[g_t] - \tfrac{\eta}{2}\,\mathbb{E}[\nabla(g_s \cdot g_t)]$ instead of
  $\mathbb{E}[g_t] - \eta\,\mathbb{E}[\nabla(g_s \cdot g_t)]$.
- **Chunks of natural text are roughly exchangeable** in this sense: the same kinds of tokens occur early and late. This
  predicts first-order ≈ exact on the loss. That is what we see: F = 0.94 for V2 and V6, kept and dropped terms of equal
  norm with cosine 0.75–0.90 (diagnostics).
- **But this does not explain the recall gap (tested).** The hypothesis was that recall breaks exchangeability: the
  passage at $s$ writes, the repeat at $t$ reads, never the other way around.
  - `diagnose.py --recall` measures both terms on the recall probe, over the (first copy, second copy) chunk pairs.
  - For every model they are as aligned there as over all pairs: cos 0.85–0.94, equal norms.
  - The reason: an exact repeat is symmetric at $\phi$. Both copies are the same text, and the attention can't connect
    them, so $g_s \approx g_t$ and $H_s g_t \approx H_t g_s$.
  - So to leading order in $\eta$, first-order keeps the right direction for recall too. The recall gap must come from
    the terms beyond this expansion.
  - That is plausible here: the steps are clipped to unit norm (section 7, clipping), so they are not small. The exact
    gradient is $(I - \eta H_s)\nabla\ell_t(W)$ at the *updated* weights $W$, where the second copy's gradient already
    reflects what was stored.
- **What we know empirically:** keeping the write term exactly (no expansion in $\eta$) helps recall. That is either
  through all of it for the 2 most recent steps (V8: R = 0.80), or through its key part for all steps (V10: R = 0.81).
- The same pattern appears in **PERK**
  (Chen et al. 2025, test-time learning of a LoRA memory, meta-trained by truncated unrolling). Their ablation table reportedly has the same order: full unroll > last step exact > fully first-order on
  a BABILong task (read through a summarizing fetch, not checked line by line).

### Keys and values: splitting the write term

The dual form of a gradient step (Irie et al. 2022; Clark et al. 2022) is the form V6 computes. A matrix's gradient on
chunk $s$ is $D_s^\top U_s$, so a later input $x$ gets

$$
x\, \big(W - \eta\, D_s^\top U_s\big)^\top = x W^\top - \eta\, (x\, U_s^\top)\, D_s .
$$

This is linear attention with **queries** $x$, **keys** $U_s$ (the matrix's inputs at chunk $s$: activations) and **values**
$D_s$ (the gradients at its outputs). The write term goes through both:
- through $U_s$: *where* the update is written. Its gradient is ordinary backprop through activations.
- through $D_s$: *what* is written. Its gradient needs a gradient of a gradient.

V10 (`ttt_parallel_keys`) keeps the first and drops the second. It is exact through the keys for every pair of chunks,
not only to leading order in $\eta$, at about V6's cost (0.17 s vs 0.12 s per step, RTX 8000).

**Clipping** also damps the second-order terms. When $\|g_s\| > 1$ the step is $-\eta\, g_s / \|g_s\|$, and its Jacobian
is

$$
-\frac{\eta}{\|g_s\|}\,\big(I - \hat g_s \hat g_s^\top\big)\, H_s .
$$

The write term is then scaled by $1/\|g_s\|$ and loses its component along $g_s$. Diagnostics report how often clipping
is active.

### Why exact gradients through the parallel proxy fail here, but not in FWL

- **Fast Weight Layers** (Clark et al. 2022) use V6's form: every earlier token's gradient taken at the slow weights,
  written as linear attention. They train it with second-order gradients and **evaluate with the same parallel rule**,
  and it works (WikiText-103).
- **DeltaTTT** (Li et al. 2026) reports that a fixed-base parallel TTT (all gradients at the start weights) beats its
  serial counterpart for nonlinear memories, again when the rule used for training is also used at test time.
- In our setup the test rule is sequential. V6 `--exact` learns an update that pays off only under the parallel rule:
  - its chunk gradients are aligned across sequences (cos 0.22);
  - its parallel-rule loss is 0.876, against 0.981 for the real sequential TTT.
- One reading (Goodhart): a direction $c$ shared by every chunk's gradient gives the proxy a position-indexed weight
  change, $W_t \approx \phi - \eta (t-1) c$, for free. The clipped sequential loop doesn't reproduce it.
- First-order can't do this. With a stop-gradient the steps stay the true gradients, so the parallel and sequential sums
  agree to $O(\eta^2)$.
- **Liu et al. (2026)** go further: trained TTT layers with key-value binding are equivalent to learned linear attention.
  Flipping the inner step to gradient *ascent* keeps their quality. A second-order outer loop can turn the inner update
  into an arbitrary learned operator, which then need not transfer to a different test-time rule.

### Truncation and finishing

- **Truncation:** under contracting inner dynamics, the bias of $k$-step truncated backprop decays exponentially in $k$
  (Shaban et al. 2019). This fits V5 (exact within 4 steps) at F = 0.98.
- **Finishing:** TNT (Li et al. 2025) trains Titans with large chunks for throughput, then fine-tunes at the inference
  chunk size for a small share of compute, and recovers or beats the original. It is the same recipe as our hybrids:
  V6 or V8, then V1 for the last 10–20% of the steps.

### References

- Nichol, Achiam, Schulman (2018), On First-Order Meta-Learning Algorithms: https://arxiv.org/abs/1803.02999
- Riemer et al. (2019), Learning to Learn without Forgetting by Maximizing Transfer and Minimizing Interference (MER):
  https://arxiv.org/abs/1810.11910
- Irie, Csordás, Schmidhuber (2022), The Dual Form of Neural Networks Revisited: https://arxiv.org/abs/2202.05798
- Clark et al. (2022), Meta-Learning Fast Weight Language Models (FWL): https://arxiv.org/abs/2212.02475
- Sun et al. (2024), Learning to (Learn at Test Time), TTT layers: https://arxiv.org/abs/2407.04620
- Shaban et al. (2019), Truncated Back-propagation for Bilevel Optimization: https://arxiv.org/abs/1810.10667
- Li et al. (2025), TNT: Improving Chunkwise Training for Test-Time Memorization: https://arxiv.org/abs/2511.07343
- Chen et al. (2025), PERK: Long-Context Reasoning as Parameter-Efficient Test-Time Learning: https://arxiv.org/abs/2507.06415
- Liu et al. (2026), Test-Time Training with KV Binding Is Secretly Linear Attention: https://arxiv.org/abs/2602.21204
- Li et al. (2026), DeltaTTT: Layerwise Optimization for Nonlinear Recurrent Memory: https://arxiv.org/abs/2610.08553
- Krause et al. (2018, 2019), Dynamic Evaluation of Neural Sequence Models / of Transformer LMs (V0 is dynamic
  evaluation): https://arxiv.org/abs/1709.07432, https://arxiv.org/abs/1904.08378
