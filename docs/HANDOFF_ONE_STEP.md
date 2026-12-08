# HANDOFF: Cheaper outer loops for TTT-E2E (one-step and first-order MAML)

For the agent working on the TTT-E2E toy notebook.

**Scope:**
- Train the same model with cheaper versions of TTT-E2E's outer loop.
- Keep test-time TTT exactly as it is.
- Compare the results.

Nothing here has been tested. Check every assumption about the notebook against the code before implementing.

## Goal

TTT-E2E trains its starting weights by backpropagating through the whole chain of test-time updates. This is MAML with one inner step per chunk. Training is slow because:

- it runs sequentially across chunks;
- it needs gradients of gradients.

The paper names these as the main costs (no FlashAttention support for gradients of gradients, and gradient checkpointing through time).

**Question:** how much of TTT-E2E's gain over plain TTT survives if the outer loop is made cheaper? Two simplifications, separately and combined:

- **First-order:** drop the gradients of gradients.
- **One-step:** each scored chunk sees only one update, so all chunks can be processed in parallel.

These simplifications apply to training only. Test-time TTT stays exactly as in the notebook for every variant.

## Notation and assumptions to check

- **θ:** all trained parameters that TTT does not update.
- **TTT weights:** the parameters TTT updates at test time. In the paper, these are the MLPs in the last quarter of blocks.
  - W is their current value.
  - φ is their trained starting value.
- **α:** the TTT (inner) learning rate, plain SGD.
- **Chunks:** a sequence has chunks 1..T. ℓ_t(θ, W) is the mean next-token loss on chunk t.

**Assumed inner loop, per sequence:**

```
W_0 = φ
for t = 1..T:
    score ℓ_t(θ, W_{t−1})
    W_t = W_{t−1} − α ∇_W ℓ_t(θ, W_{t−1})
```

**Assumed outer loss:** L = (1/T) Σ_t ℓ_t(θ, W_{t−1}), backpropagated through all inner steps. This is V1 below.

**Check in the notebook first:**

1. Is chunk t scored *before* the update on chunk t? Assumed yes.
2. Is the inner gradient the gradient of the same loss that gets scored? The V2 shortcut below relies on this.
3. How is the attention context handled when the inner gradient is computed? For example, are cached keys/values from earlier tokens held constant? Every variant must compute the inner gradient the same way.
4. Is anything learned that only affects the inner update (per-layer learning rates, gradient scaling, etc.)?
   - First-order variants give these zero gradient.
   - Freeze them, either at V1's trained values or at a fixed constant, and use the same values for all variants.
5. What are the attention window size and the chunk size? V3 and V4 need these to choose source chunks.
6. How are per-sequence TTT weights implemented: batched tensors, or `torch.func`/`vmap`?

## Variants

| | Variant | Differentiates through | Parallel across chunks | Gradients of gradients | Memory |
|---|---|---|---|---|---|
| V0 | No meta-learning (plain TTT) | nothing (no inner loop in training) | – | no | low |
| V1 | Full TTT-E2E (existing) | all T inner steps, exactly | no | yes | high |
| V2 | Full-unroll first-order (= Reptile) | all T steps, Jacobians replaced by identity | no | no | low |
| V3 | One-step exact | one inner step per scored chunk | yes | yes | medium |
| V4 | One-step first-order | one inner step, Jacobian replaced by identity | yes | no | low |
| V5 | Truncated (k) | exact within blocks of k chunks, identity across blocks | no | yes | ~k chunks |

**Priority:**

1. V2 and V4 (cheapest), each with its control.
2. V3.
3. V5.

### V0: no meta-learning

- Train θ and φ with the ordinary next-token loss and no inner loop: the TTT weights stay fixed at φ during training, with the same attention setup.
- Evaluate with the normal test-time TTT.
- This is the floor. Reuse it if the notebook already has it.

### V2: full-unroll first-order (do early)

Run the inner loop as usual, but treat each inner update as a constant, so dW_{t−1}/dφ = I. Each chunk's backward pass then gives three things at once:

- the inner gradient for the TTT step;
- the outer gradient for θ;
- the outer gradient for φ.

```python
W_val = phi.detach().clone()
phi_grad = torch.zeros_like(phi)
for t in range(T):
    W = W_val.clone().requires_grad_(True)
    loss_t = chunk_loss(theta, W, seq, t)    # scored before updating on chunk t
    (loss_t / T).backward()                  # theta.grad += d(loss_t / T)/d theta
    phi_grad += W.grad                       # outer gradient for phi (= grad of loss_t / T)
    W_val = W_val - alpha * T * W.grad       # inner SGD step: alpha * grad of loss_t
phi.grad = phi_grad
optimizer.step()
```

- Batch over sequences the way the notebook already does (per-sequence TTT weights), and average `phi_grad` over the batch.
- **Sanity check:** `phi_grad` should equal (φ − W_T)/(α·T).
  - This identity is why first-order MAML here is the same as Reptile: run TTT through the sequence, then move φ toward where TTT ended.
  - The check only holds if the inner loss equals the scored loss (check 2 above).
- **Cost:**
  - one forward/backward per chunk;
  - no graph kept across chunks;
  - no gradients of gradients;
  - still sequential.

### V4: one-step first-order (parallel)

For each scored chunk t, pick one source chunk s, take one inner step from φ on s, and score t at the resulting weights.

**Choosing s:**

- **Default:** the most recent chunk that no token of chunk t can see through attention: s = t − ⌈window / chunk⌉ − 1. If s were visible, attention could do the job and the outer gradient would carry little signal.
- **Ablation:** s = t − 1. This matches the test-time order, but chunk t can partly see it.
- **Chunks with no valid s:** score them at φ, so the outer loss still covers every chunk.

```python
# every (s, t) pair is independent -> batch them
g_s = inner_grad(theta, phi, seq, s)     # exactly like the notebook's inner gradient; no create_graph
W_t = phi - alpha * g_s.detach()         # value = one TTT step; dW_t/dphi = I
loss = mean over t of chunk_loss(theta, W_t, seq, t)
loss.backward(); optimizer.step()
```

**Implementation notes:**

- **Computing the g_s:** every g_s is taken at φ, so they don't depend on each other.
  - Compute them as a batch, where each element is chunk s with its context, or with `torch.func.vmap` over chunks.
  - Do **not** run one backward over the summed loss of all chunks. That mixes the chunks' gradients together.
- **Scoring each chunk t:** each t has its own W_t.
  - Treat each (s, t) pair as a separate sequence in the batch: the context of t plus chunk t, run with W_t, scoring only chunk t.
  - At test time, context tokens were computed with older TTT weights. Follow whatever convention the notebook uses for cached context.
- **Cost:** about two forward/backward passes per chunk, all parallel.

### V3: one-step exact

- Same as V4, but keep the graph through the inner step: compute `g_s` with `torch.autograd.grad(..., create_graph=True)` and don't detach it.
- This needs a double backward through attention, so use the plain (math) attention path, not FlashAttention.
- θ and φ now also get the second-order terms.

### V5: truncated (optional, after V1–V4)

Sequential like V1, but keep the exact graph only within blocks of k chunks. Across block boundaries, gradients pass to φ through an identity Jacobian.

```python
W_val = phi.detach().clone()
for block in split(range(T), k):
    W = phi + (W_val - phi.detach())     # value = W_val; dW/dphi = I
    block_loss = 0
    for t in block:
        loss_t = chunk_loss(theta, W, seq, t)
        block_loss = block_loss + loss_t / T
        g, = torch.autograd.grad(loss_t, W, create_graph=True)
        W = W - alpha * g
    block_loss.backward()
    W_val = W.detach()
optimizer.step()
```

- k = 1 reproduces V2, and k = T reproduces V1. These are good sanity checks.
- Try k = 2, 4 and 8.
- This separates two questions: how many inner steps the outer loop sees exactly, and what first-order loses.

### Controls (needed to read V2 and V4)

**Why they're needed:**

- Reptile-style training uses the same update rule as the Lookahead optimizer and single-worker DiLoCo.
- Those optimizers improve ordinary LM training by themselves (see SNOO).
- So a gain from V2 or V4 could be a generic optimizer effect rather than the model learning to use updates from earlier in the same sequence.

**C2 (for V2):** score sequence b with the TTT weights produced by running the inner loop on a *different* sequence π(b) in the batch (a permutation along the batch).

- Each sequence's inner steps still use its own chunks.
- This costs one extra forward/backward per chunk.
- The V2 sanity check does not apply here.

**C4 (for V4):** take the source chunk s from a different sequence in the batch.

Evaluate both controls with normal TTT. If V2 ≈ C2 (or V4 ≈ C4), the within-sequence meta-learning isn't happening.

## Training setup

- **Same starting point for all variants.**
  - If the notebook pretrains first and then adds the TTT stage, branch every variant from the same checkpoint.
  - Otherwise, use the same initialization, seed and data order.
- **Same number of training tokens for all variants.** Also log wall-clock time and peak memory per step, so variants can be compared at equal wall-clock too.
- **Training and test TTT must match:** same α, chunk size, set of TTT weights, and inner-gradient definition.
- **Long-range dependencies in the training data.** Training data needs dependencies that reach past the attention window. Otherwise the outer loss can be minimized while ignoring the updates (Yin et al. 2020). If the notebook's data is mostly short-range, mix in some synthetic recall sequences, using the same mix for every variant.
- **Seeds:** run 2–3 seeds for the main comparisons.

## Evaluation (identical for all variants)

1. **Loss vs. position** on held-out long sequences, with test-time TTT. Add two reference curves: full attention, and sliding-window attention without TTT.
2. **Fraction of TTT-E2E's gain recovered:** (L_V0 − L_Vx) / (L_V0 − L_V1), where L is the average loss over the last quarter of positions.
3. **Exact recall:** place key–value pairs or a passkey early, beyond the attention window, and query them later. Report accuracy vs. distance.
4. **Loss with TTT turned off at test time.** This shows whether the meta-objective hurts the base model. Pico-MAML saw perplexity improve only for its smallest model.
5. **Small test-time α sweep:** 0.5×, 1× and 2× the training α. First-order and one-step models may prefer a different α.
6. **Training cost:** time per step and peak memory.

## Diagnostics (cheap, useful)

**Gradient alignment:**

- Measure the cosine of g_s and g_t (gradients on the TTT weights at φ) for chunk pairs from the same sequence, and for pairs from different sequences.
- Do this at several checkpoints for each variant.
- Meta-learning should raise the same-sequence number relative to the different-sequence one.

**Size of the term first-order drops.** On a few (s, t) pairs at φ, compute both terms with a double backward:

- Kept term: H_t g_s = ∇_W ( g_t · stopgrad(g_s) )
- Dropped term: H_s g_t = ∇_W ( g_s · stopgrad(g_t) )

Report both norms and the cosine between the two terms. If the dropped term is small, or points the same way as the kept one, first-order is losing little.

## How to read the results

- **V4 or V2 recovers most of V1's gain and beats its control:** the expensive outer loop isn't needed.
- **V3 ≫ V4:** the second-order term matters. Look at cheaper ways to keep it (Hessian-free MAML, implicit MAML) or at V5 with small k.
- **V2 ≫ V4:** training through many updates matters more than the second-order terms. Look at V5 or longer horizons.
- **V2 ≈ C2:** the gains are a generic optimizer effect.
- **Judge recall separately:** a variant can match on loss and still lose recall.

## Background: why these variants

**Math** (notation from Nichol et al. 2018), with one inner step on data A and the outer loss on data B:

```
phi'     = phi - alpha * grad L_A(phi)
g_MAML   = (I - alpha * Hess L_A(phi)) grad L_B(phi')
g_FOMAML = grad L_B(phi')
```

Taylor expansion around φ, where ḡ and H̄ are the gradients and Hessians at φ:

```
g_MAML   ≈ ḡ_B - α H̄_B ḡ_A - α H̄_A ḡ_B
g_FOMAML ≈ ḡ_B - α H̄_B ḡ_A
```

What the terms mean:

- **ḡ_B** is ordinary training.
- **The two cross terms** together are the gradient of −α·ḡ_A·ḡ_B, so MAML rewards A's and B's gradients pointing the same way.
- **The kept term (H̄_B ḡ_A)** adjusts the weights so B makes better use of the update A produced. In other words, it learns to *use* what was stored.
- **The dropped term (H̄_A ḡ_B)** adjusts the weights so A produces a more useful update. In other words, it learns *what to store*.

How much first-order loses:

- In few-shot benchmarks, A and B are interchangeable, so the two cross terms are equal on average and first-order keeps half the signal.
- There, FOMAML ≈ MAML on MiniImageNet, but not everywhere: on Omniglot 20-way 1-shot it scored 89.4% vs. MAML's 95.8%.
- Here, A (an earlier chunk) and B (a later chunk) are *not* interchangeable, so the dropped term may matter more. The diagnostic above checks this.

The expansion only holds for small α × (number of steps). Over a long sequence, treat it as a rough guide.

**Parallels:**

- **V2 belongs to a well-tested family.** V2 is Reptile, which uses the same update rule as:
  - FedAvg (Jiang et al. 2019);
  - the Lookahead optimizer (Zhang et al. 2019);
  - DiLoCo (Douillard et al. 2023).

  All of them run several optimizer steps, then move the starting weights toward the result. DiLoCo has been trained and evaluated on LLMs up to 10B (Charles et al. 2025). Single-worker DiLoCo/SNOO improves ordinary LLM pretraining, by 1.5–2.5× in compute in the SNOO paper. So V2-style training should be stable. Whether it teaches the model to use within-sequence updates depends on what goes in the inner loop, which is why the controls are needed.
- **What gets aligned depends on what's inside one inner loop:**
  - random minibatches: Lookahead, DiLoCo, and plain SGD's implicit regularization (Smith et al. 2021; Dandi et al. 2022);
  - different domains: Fish;
  - one task: Reptile;
  - one sequence: this project.
- **Evidence the Reptile structure gives updatable weights:** models trained with FedAvg are much easier to personalize than models trained with a standard optimizer (Jiang et al.). That held when each inner loop saw one client's data.
- **V4 is SAM in reverse:**
  - SAM takes the gradient after a step *up* on the same batch (≈ L + ρ‖g‖, which avoids sharp regions).
  - V4 takes B's gradient after a step *down* on A (≈ L − (α/2)·ḡ_A·ḡ_B).
  - With A = B it would reward large gradients, which is another reason A and B must be different chunks.

**History and risks:**

- **Where MAML failed and where it worked.**
  - It mostly failed on few-shot image classification, because adaptation barely mattered there and the learned features did the work (Raghu et al. 2020; Tian et al. 2020).
  - It worked where adaptation was essential, for example meta-learned starting weights for neural fields (Tancik et al. 2021).
  - TTT is in the second group: in TTT-E2E's toy setup, plain TTT was only slightly better than no TTT, and meta-learning is what made it work.
- **Short-horizon bias** (Wu et al. 2018): one-step objectives never train the model to cope with many accumulated updates. V4 may underperform for this reason alone, and V5 checks it.
- **First-order error floor** (Fallah et al. 2020): first-order MAML cannot reach arbitrary accuracy.
- **Ignored updates:** the model can learn to ignore the updates when long-range dependencies are rare (Yin et al. 2020).
- **Horizon vs. exactness:** in Tancik et al., Reptile with 12 inner steps beat MAML, which memory limited to 3 steps. That hints the number of steps trained through can matter more than exact gradients.

## Out of scope here

- Changing the test-time protocol: attention window, steps per chunk, distillation targets.
- Architecture changes, such as anything that makes updates independent of the current weights so test time can be parallelized.
- Agent and RL settings.

**Possible follow-ups after this:**

- A DiLoCo-style outer optimizer for φ in V2: Nesterov momentum on φ's update. DiLoCo's best setting was outer learning rate 0.7 and momentum 0.9.
- A one-step version whose source is *all* chunks before the attention window, using the sum of their gradients at φ. It stays parallel but sees more history. This is my own suggestion, not from the literature.

## References

- TTT-E2E: End-to-End Test-Time Training for Long Context (2025): https://arxiv.org/abs/2512.23675
- Finn et al., MAML (2017): https://arxiv.org/abs/1703.03400
- Nichol et al., On First-Order Meta-Learning Algorithms (Reptile; FOMAML analysis) (2018): https://arxiv.org/abs/1803.02999
- Fallah et al., Convergence Theory of Gradient-Based MAML (2020): https://arxiv.org/abs/1908.10400
- Wu et al., Understanding Short-Horizon Bias in Stochastic Meta-Optimization (2018): https://arxiv.org/abs/1803.02021
- Yin et al., Meta-Learning without Memorization (2020): https://arxiv.org/abs/1912.03820
- Raghu et al., Rapid Learning or Feature Reuse? (ANIL) (2020): https://arxiv.org/abs/1909.09157
- Tian et al., Rethinking Few-Shot Image Classification (2020): https://arxiv.org/abs/2003.11539
- Tancik et al., Learned Initializations for Coordinate-Based Neural Representations (2021): https://arxiv.org/abs/2012.02189
- Zhang et al., Lookahead Optimizer (2019): https://arxiv.org/abs/1907.08610
- Jiang et al., Improving Federated Learning Personalization via MAML (2019): https://arxiv.org/abs/1909.12488
- Douillard et al., DiLoCo (2023): https://arxiv.org/abs/2311.08105
- Charles et al., Scaling Laws for DiLoCo (2025): https://arxiv.org/abs/2503.09799
- Kallusky et al., SNOO (2025): https://arxiv.org/abs/2510.15830
- Shi et al., Gradient Matching for Domain Generalization (Fish) (2022): https://arxiv.org/abs/2104.09937
- Smith et al., On the Origin of Implicit Regularization in SGD (2021): https://arxiv.org/abs/2101.12176
- Dandi et al., Implicit Gradient Alignment in Distributed and Federated Learning (2022): https://arxiv.org/abs/2106.13897
- Pico-MAML: Learning Dynamics of Meta-Learning in Small Model Pretraining (2025): https://arxiv.org/abs/2508.02189