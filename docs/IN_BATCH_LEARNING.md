# In-batch learning

This document explains how in-batch learning works, from the motivation to the exact training objective and the way we
test it. It contains no results and no implementation details. The results are in
[IN_BATCH_LEARNING_RESULTS.md](IN_BATCH_LEARNING_RESULTS.md). The original project handoff, with the first run plan, is
[HANDOFF_IN_BATCH_LEARNING.md](HANDOFF_IN_BATCH_LEARNING.md).

## 1. Overview

In-batch learning is a way to pretrain a language model so that one plain gradient step on a piece of new text makes the
model better at predicting related text.

- **During training**, each window of text in a batch is predicted by the model as it would be after one SGD step on
  other windows of the same batch that come from the same document. The loss of that prediction is an ordinary
  next-token loss, and its gradient trains the model to get the most out of such a step.
- **At deployment**, the model takes exactly that SGD step on new text. We call this step consolidation. After it, the
  new text no longer needs to be in the context.

The name comes from in-context learning (ICL). With ICL, a model learns from the earlier tokens of its context, through
attention. With in-batch learning, the model learns from the other windows of its batch, through its weights.

## 2. Motivation

Language models should keep learning from what they see during long use (agent sessions, tool output, user feedback) and
keep it in their weights.

- ICL already learns quickly from the context, but what it learns is lost once the text leaves the context.
- Moving what was learned into the weights is what we call consolidation.
- Plain SGD on the new text is a poor consolidation rule. One step on a piece of text stores it in roughly the form it
  was seen in, and the stored knowledge is often not usable in other forms. Examples: knowledge that is memorized but
  can't be extracted (Allen-Zhu and Li), edits that don't carry over to their implications (RippleEdits), and the
  reversal curse.
- The working alternatives all spend extra compute on each piece of text to create more training signal from it:
  many epochs, synthetic rephrasings, self-distillation.

Gradient descent did produce one very sample-efficient learner, namely ICL. Three things made that happen:

1. **The objective.** Next-token prediction on documents rewards using the earlier context everywhere.
2. **The learner is inside the computation that the loss is differentiated through.** Attention over the context is part
   of the forward pass, so ordinary gradients shape how the model uses its context.
3. **The data.** Text is bursty and diverse, which favors learning from context (Chan et al., Raventós et al.).

For learning in the weights, point 2 is missing. The windows of a batch affect each other only through the next weight
update, and that update happens outside the computation the loss is differentiated through. No part of training asks
whether an update on one window helps predict another.

In-batch learning adds exactly that question to the loss. The loss of each window is computed after a step on its
related batch-mates, so the gradient of the loss shapes how much the model gains from one SGD step on related text.

In meta-learning terms this is one-step MAML. A group of related windows plays the role of a task, and each window of the
group in turn is the query. It differs from the meta-learning setups we tried before in four ways: there is one step, it
is computed exactly and in parallel, it uses natural data, and the learner at deployment is plain SGD.

## 3. Setup and notation

**Model.** $f_\theta$ is a transformer language model with parameters $\theta$.

**Window.** A window is a sequence of $T+1$ consecutive tokens $x_j = (x_{j,1}, \dots, x_{j,T+1})$. The model reads the
first $T$ tokens and predicts the next token at every position.

**Loss of a window.** The loss of window $j$ is its mean next-token negative log-likelihood:

$$\ell_j(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta\left(x_{j,t+1} \mid x_{j,1}, \dots, x_{j,t}\right).$$

**Batch and groups.** A batch has $B$ windows, split into $K$ groups of $G$ windows each, so $B = KG$.

- $\mathcal{G}_k$ is the set of windows in group $k$, for $k = 1, \dots, K$.
- $g(i)$ is the group that window $i$ belongs to.
- The group-mates of window $i$ are the other windows of its group, $\mathcal{G}_{g(i)} \setminus \{i\}$.

By default, the $G$ windows of a group come from the same source file. They don't overlap, so no token appears in two
windows of the same group. Files are picked with probability proportional to their length. Two other ways of building
groups are used for comparison:

- random grouping: the $G$ windows come from $G$ different, randomly chosen files;
- directory grouping: the $G$ windows come from $G$ different files in the same directory.

**Plastic matrices.** The plastic matrices $W_1, \dots, W_M$ are the weight matrices that the step changes. All other
parameters stay fixed during the step. By default they are the three MLP matrices of each of the top 3 blocks, so
$M = 9$. In each of these blocks, the MLP computes, for every token,

$$a_1 = W^{(1)} u, \qquad a_2 = W^{(2)} u, \qquad z = \mathrm{silu}(a_1) \odot a_2, \qquad o = W^{(3)} z,$$

where $u$ is the MLP's input. So the input of $W^{(1)}$ and $W^{(2)}$ is $u$, and the input of $W^{(3)}$ is $z$.

Optionally, the four attention projections of each plastic block are plastic too. With $n$ the block's normalized input
at a token and $c$ the attention output before the output projection,

$$q = W^{(Q)} n, \qquad k = W^{(K)} n, \qquad v = W^{(V)} n, \qquad a = W^{(O)} c.$$

So the input of $W^{(Q)}$, $W^{(K)}$ and $W^{(V)}$ is $n$, and the input of $W^{(O)}$ is $c$. Everything below holds for
any of these matrices, since each one is applied to every token separately. The embeddings and the output layer are
never plastic.

**Step sizes.** Every plastic matrix $W_m$ has its own step size $\eta_m > 0$. The step sizes are learned along with the
other parameters (as $\eta_m = e^{\lambda_m}$, with $\lambda_m$ trained).

## 4. The step

For a set of windows $A$, let $\theta_A$ be the parameters after one plain SGD step on the windows in $A$, applied to the
plastic matrices only:

$$W_m \;\leftarrow\; W_m - \eta_m \, c_A \sum_{j \in A} \nabla_{W_m} \ell_j(\theta) \qquad \text{for } m = 1, \dots, M,$$

with every other parameter unchanged. All the gradients are taken at $\theta$, as in any SGD step. The constant $c_A$ sets
how the step depends on the amount of text:

- sum normalization (the default): $c_A = 1$, so more windows make a larger step, like SGD on more data;
- mean normalization: $c_A = 1/|A|$, so the step size doesn't depend on the number of windows.

For an empty set, $\theta_\emptyset = \theta$.

## 5. The training objective

The objective has three terms. Each is a mean over the $B$ windows of the batch.

**Plain term.** The ordinary language-model loss:

$$L_{\text{plain}} = \frac{1}{B} \sum_{i=1}^{B} \ell_i(\theta).$$

**Cross term.** Each window is scored after a step on its group-mates. Its own gradient is left out of the step
(leave-one-out):

$$L_{\text{cross}} = \frac{1}{B} \sum_{i=1}^{B} \ell_i\left(\theta_{\mathcal{G}_{g(i)} \setminus \{i\}}\right).$$

**Unrelated term.** Each window is scored after a step on all the windows of a different group:

$$L_{\text{unrel}} = \frac{1}{B} \sum_{i=1}^{B} \ell_i\left(\theta_{\mathcal{G}_{\pi(g(i))}}\right), \qquad \pi(k) = k - 1 \bmod K.$$

The map $\pi$ pairs every group with a different group, so the step never contains the window being scored.

**Total.** The training loss is the weighted mean of the three terms:

$$L = \frac{w_{\text{plain}} L_{\text{plain}} + w_{\text{cross}} L_{\text{cross}} + w_{\text{unrel}} L_{\text{unrel}}}{w_{\text{plain}} + w_{\text{cross}} + w_{\text{unrel}}},$$

with all three weights equal to 1 by default.

**Group size.** At every training step, $G$ is drawn from $\{1, 2, 4, 8\}$, and $K = B/G$. With $G = 1$ a window has no
group-mates, so $L_{\text{cross}} = L_{\text{plain}}$. With $K = 1$ there is no other group, and the unrelated term is
left out.

The reason for each part:

- **Leave-one-out.** If window $i$'s own gradient were part of its step, the objective would reward memorizing the text
  the model just stepped on, and predicting that same text again.
- **The cross term** is what trains the model to benefit from a step on related text.
- **The unrelated term.** The cross term alone rewards helping related text and never penalizes hurting other text. The
  unrelated term measures that damage and trains against it.
- **Same-file groups.** Relatedness comes only from how batches are built, so the method needs no curated data. Every
  corpus has documents. Pieces of one document in one group are the batch-level counterpart of the earlier and later
  tokens of one document that ICL learns from. With random grouping, a window's group-mates share nothing specific with it, so a step
  on them can only teach what is common to all the text (general style and common names). Random grouping is therefore a
  control for whether gains come from the windows being related.
- **No overlap between windows of a group.** A shared token would let a window's step contain part of the window's own
  text.
- **Random group size.** At deployment, the amount of new text varies. Training with several group sizes keeps the model
  from depending on one fixed amount. Groups of size 1 also keep training the plain model.
- **Learned step sizes.** The best step size differs between matrices and changes as the model trains.

## 6. Computing the objective exactly with two passes

The objective looks like it needs a separate model copy for each window. It can instead be computed exactly with two
passes over the batch.

**Gradient of one plastic matrix.** A plastic matrix $W$ (size out $\times$ in) is applied to each token separately:
$y_{j,t} = W u_{j,t}$, where $u_{j,t}$ is its input at token $t$ of window $j$. Let
$\delta_{j,t} = \partial \ell_j / \partial y_{j,t}$ be the gradient of the window's loss with respect to that output.
Stack them into $U_j \in \mathbb{R}^{T \times \text{in}}$ (rows $u_{j,t}^\top$) and
$D_j \in \mathbb{R}^{T \times \text{out}}$ (rows $\delta_{j,t}^\top$). The gradient of window $j$'s loss is a sum of
outer products over its tokens:

$$\nabla_W \ell_j = \sum_{t=1}^{T} \delta_{j,t} \, u_{j,t}^\top = D_j^\top U_j.$$

**Pass 1.** Run all $B$ windows through the model at $\theta$. For every plastic matrix, record the inputs $U_j$, and get
the output gradients $D_j$ from one backward pass of $\sum_j \ell_j$. The windows don't interact in this pass, so $D_j$
contains window $j$'s own gradient only. Pass 1 also gives $\ell_j(\theta)$, which is the plain term.

**Pass 2.** Run every window $i$ through the model again, with each plastic matrix replaced by its stepped version

$$W_m - \eta_m \, c_{A_i} \sum_{j \in A_i} D_{m,j}^\top U_{m,j},$$

where $A_i$ is the set of windows in window $i$'s step (its group-mates for the cross term, the other group for the
unrelated term), and $U_{m,j}$, $D_{m,j}$ are the pass-1 inputs and output gradients of matrix $W_m$.

**Why this is exact for any depth.** One SGD step computes every gradient at $\theta$, so the stepped parameters
$\theta_{A_i}$ are fully determined by pass 1. Pass 2 is then an ordinary forward pass of the model with parameters
$\theta_{A_i}$. When an earlier plastic matrix is changed, the later layers in pass 2 see the changed inputs, as they
should.

## 7. The step as linear attention

Take one plastic matrix and an input $u$ at some token of window $i$ in pass 2. Applying the stepped matrix gives (with
$c_A = 1$ for readability)

$$\left(W - \eta \sum_{j \in A} D_j^\top U_j\right) u \;=\; W u \;-\; \eta \sum_{j \in A} \sum_{t=1}^{T} \delta_{j,t} \left(u_{j,t}^\top u\right).$$

The second term is linear attention with no softmax and no normalization (Irie, Csordás and Schmidhuber 2022):

- the query is the current input $u$;
- the keys are the inputs $u_{j,t}$ that the windows in the step gave to this matrix in pass 1;
- the values are the output gradients $\delta_{j,t}$ of those windows.

So in-batch learning is a form of attention across the windows of a batch, applied at every plastic matrix. This is
what puts the learner inside the computation the loss is differentiated through, as attention over the context does for
ICL.

Other methods connect the examples of a batch with softmax attention over activations (Non-Parametric Transformers,
TRIME, Memorizing Transformers, In-Context Pretraining). A softmax over stored items can't be folded into a fixed-size
weight matrix, so those methods act like a larger context. The sum above can be folded into $W$ exactly. What the model
learns to use is therefore a real weight update, and at deployment it is applied as an ordinary SGD step.

**Three ways to write the same step.** For the cross term, the stepped matrix of window $i$ can be written in three
equivalent ways, which give the same numbers:

1. **A weight copy per window.** Build $W - \eta \sum_{j \in A} D_j^\top U_j$ for every window.
2. **Attention over the group-mates' tokens.** The formula above, with keys and values from the $(G-1)T$ tokens of the
   group-mates.
3. **The group's summed gradient minus the window's own part.** Let $S_k = \sum_{j \in \mathcal{G}_k} D_j^\top U_j$ be
   the summed gradient of group $k$. Then
   $$\left(W - \eta \left(S_{g(i)} - D_i^\top U_i\right)\right) u \;=\; \left(W - \eta S_{g(i)}\right) u \;+\; \eta \sum_{t=1}^{T} \delta_{i,t} \left(u_{i,t}^\top u\right).$$
   This needs one stepped matrix per group, plus an attention over the window's own $T$ tokens. The second term exactly
   cancels window $i$'s contribution to $S_{g(i)}$, so window $i$'s gradient has no effect on its own prediction.

For the unrelated term, every window of group $k$ uses the same matrix $W - \eta S_{\pi(k)}$.

## 8. What the training gradient flows through

The loss $L$ depends on $\theta$ in two ways. It depends on $\theta$ directly, through the forward passes. It also depends
on $\theta$ through the step, because the keys $U_j$ and the values $D_j$ are themselves computed from $\theta$ in pass 1.
How much of the second dependence the training gradient follows is a choice, with three options. They can be written
with a stop-gradient $\mathrm{sg}(\cdot)$, which returns its argument unchanged in the forward pass and passes no
gradient back through it. In pass 2, the stepped matrix (section 6) is

- `exact`: $W_m - \eta_m \, c_{A_i} \sum_{j \in A_i} D_{m,j}^\top U_{m,j}$, with no stop-gradient;
- `keys`: $W_m - \eta_m \, c_{A_i} \sum_{j \in A_i} \mathrm{sg}(D_{m,j})^\top U_{m,j}$;
- `first_order`: $W_m - \eta_m \, c_{A_i} \sum_{j \in A_i} \mathrm{sg}\left(D_{m,j}^\top U_{m,j}\right)$, a stop-gradient
  on the whole weight gradient.

In all three, $W_m$ and $\eta_m$ get their gradients as usual. A stop-gradient on $D_{m,j}$ cuts every path through it:
through the layers above the matrix and the output layer, which produce it in the backward pass, and through its
dependence on the activations of the layers below. In the linear attention view of section 7, `keys` passes the
gradient through the query and the keys and treats the values as constants, which is where its name comes from.

For one window that reads the step of one group-mate, the options differ in which parts of that step the training
gradient reaches:

| Option | Keys $U_j$ | Values $D_j$ | What the model can learn |
|---|---|---|---|
| `first_order` | treated as constants | treated as constants | how to use an update it is given |
| `keys` (default) | the gradient flows through them | treated as constants | also where in the input space an update is written |
| `exact` | the gradient flows through them | the gradient flows through them | also what is written |

The value of the loss is the same with all three options. Only its gradient differs. The values $D_j$ are gradients, so
the `exact` option needs second derivatives, which makes it the most expensive.

**To first order in the step size, the three options differ only in strength.** Let $g_j$ be window $j$'s gradient with
respect to the plastic matrices, and $\langle g_i, g_j \rangle$ the sum of the elementwise products of two such gradients
over all plastic matrices. Expanding each loss of the cross term to first order in $\eta$ (with one $\eta$ for all
matrices, for readability) gives

$$L_{\text{cross}} \approx L_{\text{plain}} - \frac{\eta}{B} \sum_{i=1}^{B} \; \sum_{j \in \mathcal{G}_{g(i)} \setminus \{i\}} \langle g_i, g_j \rangle.$$

So, to first order, the cross term rewards group-mates whose gradients point in the same direction. The `exact` option
gives the gradient of this expression. The `first_order` option gives exactly half of it, in the same direction. The
reason is that every pair of group-mates appears twice in the sum, once with each window reading the other's step. The
`first_order` option follows only the reading window's side of each appearance, but the two appearances together cover
both windows of the pair. The `keys` option lies in between. The options differ in more than strength only when the step
changes the loss by a lot, where the higher-order terms of the expansion matter.

**Why `keys` is the default.** By the result above, the extra gradient paths of `exact` mostly make the same push
toward aligned gradients stronger. That alone is not worth the cost of second derivatives. What `exact` adds beyond
strength goes through the values $D_j$. A value is the error signal at a plastic matrix's output, and it is produced by
a backward pass through the layers above the matrix and through the output layer. Following the training gradient into
the values trains those layers to make error signals that are useful as stored content. The forward pass never uses
these error signals, so this is a second job for those layers, on top of making predictions, and the two jobs can
compete. This is the likely reason that `exact` gives a slightly worse model before any step.

The keys work differently. A matrix's input $u$ is used as a key when a window writes a step, as a query when a window
reads one, and by the forward pass to make predictions. When the training gradient shapes $u$ so that related text gives
similar inputs, the same change helps writing and reading, and it only changes quantities that the forward pass uses
anyway.

In runs on the same batches, `exact` gave the same gain from the step as `keys`, a slightly worse model before the step,
and about twice the cost per training step (see [IN_BATCH_LEARNING_ANALYSES.md](IN_BATCH_LEARNING_ANALYSES.md),
question 6). So `keys` is the default.

With the `exact` option there is a possible exploit. The model could add the same component to every output gradient
$\delta_{j,t}$, whatever the window. The sum over group-mates would then turn that component into an extra shift whose
size grows with $G$, unrelated to the content of the group-mates. To detect this, we track the cosine similarity
between the gradients of windows in different groups, which should stay near 0.

## 9. Deployment: consolidation

Given new text, consolidation works as follows:

1. Split the text into windows of the same length as in training. Call this set of windows $A$.
2. Run pass 1 on $A$ at the current parameters $\theta$.
3. Replace $\theta$ by $\theta_A$. This is one plain SGD step on the plastic matrices, with the trained step sizes
   $\eta_m$ and the same normalization $c_A$ as in training.
4. Predict later text with the new parameters. The consolidated text doesn't need to be in the context.

This is the training step for a group made of the new windows. The model was trained to benefit from exactly this rule,
so the rule at deployment must match training in every detail: the same plastic matrices, the same step sizes, the same
normalization, and plain SGD with no momentum, Adam scaling or clipping. The linear-attention form of section 7 also
depends on the step being a sum of outer products, which plain SGD gives and Adam's per-entry scaling does not.

Over a long deployment the model takes many steps in sequence:
$\theta \to \theta_{A_1} \to (\theta_{A_1})_{A_2} \to \dots$, each one at the current parameters. Training only ever
covers a single step from $\theta$.

## 10. How we test it

**Comparison model.** The plain model is trained on the same grouped data with only the plain term. It has no trained
step size, so it gets a grid of step sizes at deployment.

**Held-out text.** Whole repositories are held out of training. Their files are split into tuning files, used to choose
step sizes, and report files, used for the reported numbers.

**Write and read windows.** For each held-out file:

- the write windows are $n_A$ windows of the file that the model consolidates, with $n_A \in \{1, 2, 4, 8, 16\}$;
- the read windows are 4 other windows of the same file. They are never in the context and never in the step.

No two of these windows overlap. Training groups have at most 7 group-mates, so $n_A = 16$ tests an amount of text the
model was never trained on.

**Measures.** Each measure is a change in mean loss, after the step minus before. A negative number means the step
helped.

- $\Delta_{\text{same}}$: on the read windows of the same file.
- $\Delta_{\text{pkg}}$: on windows of other held-out files in the same directory (transfer to related files).
- $\Delta_{\text{unrel}}$: on windows of unrelated held-out files (damage to other text).
- Identifier tokens: $\Delta_{\text{same}}$ restricted to the tokens of the read windows that belong to identifiers
  (names of variables, functions, classes and so on) which also appear in the write windows. We report it for all such
  identifiers, and separately for the ones that are rare in the training files (they occur in fewer than 0.5% of the
  training files). The rare ones measure whether the model learned specific facts about the file, as opposed to
  adapting to its general style.
- Base loss: the loss of the read windows with no step at all. In-batch training should not make it much worse.

**Step size at deployment.** For in-batch models, the step size is the trained $\eta_m$ times a multiplier from a grid.
For the plain model, it is one absolute value from a grid, used for all plastic matrices. Each model's setting is chosen
on the tuning files and reported on the report files.

**Many steps in sequence.** Consolidate $k$ files one after another ($k \in \{1, 4, 16\}$, 4 write windows per file),
each step at the current parameters. Then measure every file's read windows, to see how the gain depends on how many steps ago its file was
consolidated, and measure the damage to unrelated text after all $k$ steps.

## 11. Limitations and open questions

- **One step.** Training covers a single step from $\theta$. A long deployment takes many steps, at parameters that keep
  drifting.
- **Capacity.** The step acts like linear attention with no softmax. We expect weaker exact recall than ICL.
- **What counts as related.** Same-file grouping is the default. Directory grouping, or grouping by retrieval, may be a
  better notion of related text.
- **Which matrices are plastic.** The MLPs of the top half of the blocks by default. All blocks, and the attention
  projections, are options.
- **Sum or mean normalization.** It is still open which one should be the long-term choice.
- **Weight of the unrelated term.** At deployment most later text is unrelated to the consolidated text, which may call
  for a larger weight.

## References

- Irie, Csordás and Schmidhuber 2022, The dual form of neural networks revisited: https://arxiv.org/abs/2202.05798
- von Oswald et al. 2023, Transformers learn in-context by gradient descent: https://arxiv.org/abs/2212.07677
- Finn et al. 2017, Model-agnostic meta-learning (MAML): https://arxiv.org/abs/1703.03400
- Chan et al. 2022, Data distributional properties drive emergent in-context learning: https://arxiv.org/abs/2205.05055
- Raventós et al. 2023, Pretraining task diversity and the emergence of in-context learning: https://arxiv.org/abs/2306.15063
- Allen-Zhu and Li 2024, Physics of language models 3.1 (knowledge storage and extraction): https://arxiv.org/abs/2309.14316
- Cohen et al. 2024, RippleEdits (edits that don't carry over to implications): https://arxiv.org/abs/2307.12976
- Kim et al. 2024, Knowledge entropy decay during pretraining: https://arxiv.org/abs/2410.01380
- Dohare et al. 2024, Loss of plasticity in deep continual learning: https://www.nature.com/articles/s41586-024-07711-7
- Shi et al. 2024, In-Context Pretraining: https://arxiv.org/abs/2310.10638
- Zhong et al. 2022, TRIME (training language models with memory augmentation): https://arxiv.org/abs/2205.12674
- Kossen et al. 2021, Non-Parametric Transformers: https://arxiv.org/abs/2106.02584
