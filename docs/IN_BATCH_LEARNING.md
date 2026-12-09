# HANDOFF: In-batch learning (training a slow learner the way ICL was trained)

For the agent working overnight in the `continual-context-learning` repo. This is a **new project**, separate from the TTT-E2E work in this repo. It reuses the repo's model code, data and job scripts, but none of the TTT-E2E variants.

Nothing here has been tried yet. Every claim about what will happen is a hypothesis. Read the whole file before writing code.

**Name.** The project is called **in-batch learning**, by analogy with in-context learning. ICL learns from the earlier tokens of its context, through attention. Here the model learns from the *other sequences of its batch*, through its weights.

---

## TL;DR

**The idea.** During pretraining, predict each sequence with the model **as it would be after one plain SGD step on the other, related sequences of its batch group**. Training is ordinary next-token loss and stays fully parallel.

**At deployment,** consolidating new text is exactly that same SGD step: one plain gradient step on the new text, then the text can leave the context.

**What this tests:** whether gradient descent can shape a good "slow learner" (weights that learn usefully from one exposure) the same way it shaped in-context learning. ICL was shaped by a mechanism inside the forward pass, attention over the context. Here a mechanism across the batch, tied to the weights, plays that role.

**Tonight:**
1. Build grouped data, the training objective, a deployment-time evaluation, and float64 exactness/leakage tests.
2. Run the main comparison, 3 seeds each: a normally pretrained model, an in-batch model trained with same-file groups, and an in-batch model trained with random groups.
3. Run the controls and ablations.
4. Write up results.

---

## 1. How we got here

This section is the reasoning; the next ones are the spec. Keep it in the repo docs, because it explains the design choices.

**Goal.** Language models should keep learning from what they see during long use (agent sessions, tool output, user feedback) and carry it into their weights.

- In-context learning (ICL) is already an excellent fast learner.
- What's missing is **consolidation**: moving what was learned in context into the weights, so it survives once the context is gone and generalizes like ICL does.
- We assume integration into weights is needed.
- We don't draw a hard line between facts and skills; consolidation should cover both, like ICL does.

**Why it's hard: it's a sample-efficiency problem for the slow learner.** One observation (e.g. one tool error, seen once) has to change behavior in many future situations.

- Replay and synthetic data multiply training *signals*, never *observations*.
- Plain SGD on raw text stores the text in the form it was seen, but doesn't make it usable in other forms:
  - knowledge can be "memorized but not extractable" ([Allen-Zhu & Li, Physics of LMs 3.1](https://arxiv.org/abs/2309.14316));
  - knowledge editing fails to propagate to implications ([Cohen et al., RippleEdits](https://arxiv.org/abs/2307.12976));
  - the reversal curse.
- Context distillation (training the model without the context to match itself with the context) generalizes only about as far as the queries it was trained on. [Cartridges](https://arxiv.org/abs/2506.06266) needs heavy synthetic self-study.
- The field's working methods all spend compute per observation to make more training signal out of it:
  - many epochs plus strong regularization ([Kim et al. 2025](https://arxiv.org/abs/2509.14786));
  - many updates per sample plus resets in RL ([D'Oro et al. 2023](https://openreview.net/forum?id=OpC-9aBBVJe));
  - synthetic data (ARC, [Active Reading](https://arxiv.org/abs/2508.09494));
  - self-distillation ([SDFT](https://arxiv.org/abs/2601.19897)).
- No known learning rule makes one exposure integrate the way ICL does.

**The key observation: gradient descent *produced* ICL,** the most sample-efficient learner we have. Three ingredients did it:

1. **The objective.** Next-token prediction on documents rewards using earlier context everywhere. Every document is a small task.
2. **The inner learner sits inside the computation the loss is differentiated through.** Attention over the context is in the forward pass, so ordinary first-order gradients shape it.
3. **Data properties:** burstiness and diversity ([Chan et al. 2022](https://arxiv.org/abs/2205.05055); [Raventós et al. 2023](https://arxiv.org/abs/2306.15063) on the task-diversity threshold).

**Why no slow learner emerged the same way.** Ingredient 2 is missing for the weights.

- Sequences in a batch are connected through the weights: all contribute to one SGD update, and later batches use it. But that connection is **outside** what the loss is differentiated through.
- Nothing ever asks "does the update from sequence A help on sequence B?"
- Modern pretraining is single-pass and shuffled, so not even the weak implicit pressure from consecutive steps links related text.

The evidence fits:

- the ability to absorb new knowledge **declines** during pretraining ([knowledge entropy decay](https://arxiv.org/abs/2410.01380); [loss of plasticity](https://www.nature.com/articles/s41586-024-07711-7));
- ICL improves during pretraining.

There is also evidence that how well weights learn *can* be shaped by data:

- **Allen-Zhu & Li's "celebrity helps minority":** adding augmented biographies for *other* people raised QA accuracy on people seen in only one form from 4.4% to 86.8%. That means the model learned to *write* single-form facts in a usable format.
- **Anticipatory recovery** under structured, repeated document order ([Yang et al. 2024](https://arxiv.org/abs/2403.09613)).
- **Scale:** larger models memorize faster ([Tirumala et al. 2022](https://arxiv.org/abs/2205.10770)).

**The idea.** Give the **batch dimension** the role the context dimension plays for ICL: a mechanism that connects sequences across the batch, is tied to the weights, and sits inside the loss's computation.

That mechanism exists exactly: the **dual form of gradient descent** ([Irie, Csordás & Schmidhuber 2022](https://arxiv.org/abs/2202.05798)). A linear layer trained by gradient descent equals unnormalized linear attention over its training data, with:

- keys = the layer's inputs;
- values = the error signals at its outputs.

So "process sequence i with the weights after one SGD step on sequences j ≠ i" is "in-batch linear attention over (input, error) pairs at every plastic matrix." It is exact, parallel, and shaped like attention.

- **Leave-one-out:** sequence i never sees its own gradient. Otherwise the objective rewards memorizing text you just trained on.
- **Relatedness** comes from **batching** (pieces of the same file, files of the same package), not from hand-designed data. This mirrors retrieval-grouped batching of arbitrary corpora ([In-Context Pretraining](https://arxiv.org/abs/2310.10638)).

**Same file vs. random groups.** The method has to work on arbitrary data with no curation.

- **Same-file grouping meets that bar.** Every corpus has documents. Grouping pieces of one document is the batch-level counterpart of what ICL trains on: earlier and later tokens of one document.
- **Fully random groups are a different question.** They are the counterpart of shuffling text *across* documents. Nothing in sequence i depends on its group-mates, so an update can only teach what's generic to all Python code (common identifiers, idioms, style). The pressure to write specifics in a reusable way disappears.

So we expect `M1_random` to gain much less than `M1_file` on specifics. Run it anyway as a full arm with 3 seeds:

- if it helps at all, there's a generic benefit worth knowing about;
- if it matches `M1_file`, the gains don't come from relatedness, and that changes how we read everything else.

**Honest framing.** Mathematically this is **one-step MAML**: the "task" is a group of related sequences, and each sequence in turn is held out as the query. What's different from the meta-learning we were unhappy with:

- one step, not an unrolled chain;
- computed exactly and in parallel;
- natural data;
- the deployed learner is plain SGD.

**How this differs from existing cross-example attention.**

- [Non-Parametric Transformers](https://arxiv.org/abs/2106.02584), [TRIME](https://arxiv.org/abs/2205.12674), Memorizing Transformers and In-Context Pretraining all connect examples through **softmax attention over activations**. That makes a bigger ICL, i.e. retrieval, not a slow learner.
- Softmax over stored items can't be folded into fixed-size weights.
- The dual-form term *can*: summing its outer products into W gives the same outputs. So what the model learns to exploit is a real weight update.

**One lesson carried over from the TTT-E2E work in this repo:** a model trained exactly through some update rule learns *that rule*. So the deployment rule must be **exactly** the trained rule:

- same loss normalization;
- same η (step size);
- same plastic matrices;
- plain SGD (no Adam, no clipping unless it's also in training).

---

## 2. Terms used here

- **Plastic matrices:** the linear maps that consolidation updates. Default: the three MLP matrices (`lin_1`, `lin_2`, `lin_3`) of the top 3 blocks. Option: all blocks.
- **Group:** G sequences grouped together in one batch (batch = K groups × G). Default: G non-overlapping windows of the same source file. Comparison arm: G windows from random files.
- **In-batch objective:** the loss of each sequence after one SGD step on its group-mates (leave-one-out).
- **Unrelated-query term:** the loss of a sequence after one SGD step on a *different* group. It penalizes damage to unrelated text.
- **Consolidation step (deployment):** one plain SGD step, on the plastic matrices only, on new text, with the trained η.
- **Write windows / read windows (evaluation):**
  - write windows: the text we consolidate;
  - read windows: other text from the same file, never in context, scored after consolidation.
- **η:** the consolidation step size, a learned positive scalar per plastic matrix.

---

## 3. Formulation

### Objective

```
l_j(θ)  = mean over the T tokens of sequence j of the next-token NLL          (fixed normalization)
θ_{-i}  = θ − η · Σ_{j in group(i), j≠i} ∇_θ l_j(θ)                           (plastic matrices only)
L(θ)    = w_plain · mean_i l_i(θ)
        + w_cross · mean_i l_i(θ_{-i})
        + w_unrel · mean_k l_k(θ − η · Σ_{j in group π(g(k))} ∇ l_j(θ))      (π: a derangement of the groups)
        (divide by w_plain + w_cross + w_unrel)
```

The default is "sum" normalization over group-mates, matching an SGD step on more data. Option "mean" divides by the number of group-mates. With G = 1 a sequence has no group-mates, and the cross term equals the plain loss.

### Dual form for one plastic matrix

For `y = W u` (W is out × in), the per-sequence gradient is a sum of outer products over that sequence's tokens:

```
∇_W l_j = Σ_t δ_{j,t} u_{j,t}^T          δ_{j,t} = ∂l_j/∂y_{j,t}       (= D_j^T U_j with U_j (T×in), D_j (T×out))
W_{-i} u = W u − η Σ_{j≠i, same group} Σ_t δ_{j,t} (u_{j,t} · u)     ← unnormalized linear attention
```

### Two passes, exact for any depth

1. **Pass 1, at θ, no cross terms.** Run forward on all sequences and record, for every plastic matrix, its inputs U_j and outputs. Take `autograd.grad(Σ_j l_j, outputs)` to get D_j.
   - Sequences don't interact in pass 1, so D_j is sequence j's own error signal.
   - The pass-1 loss is the plain term, so it's free.
2. **Per-sequence gradients.**
   - `g_j = einsum('bto,bti->boi', D, U)`, shape (B, out, in).
   - Group totals `S_g = Σ_{j∈g} g_j`.
   - Leave-one-out `loo_i = S_{g(i)} − g_i`.
   - Per-sequence weights `W_{-i} = W − η·loo_i`.
3. **Pass 2.** Run every sequence through the model with its own plastic weights W_{-i}. Then run the same with `W − η·S_{π(g)}` for the unrelated-query term.

**Claim:** pass 2's output for sequence i equals `f(θ_{-i}; x_i)` **exactly**, for any depth.

- θ_{-i} changes each plastic matrix by exactly `−η·loo_i`, with every quantity computed at θ in pass 1.
- Pass 2 applies the changed matrices in order, so later layers see inputs that already went through the changed earlier layers.

This holds for plain SGD, or SGD with fixed Kronecker-factored preconditioning. It does **not** hold for Adam-style per-element scaling.

### What the outer gradient flows through (flag `--grad_mode`)

| mode | U (keys) | D (values) | the model learns to... | cost |
|---|---|---|---|---|
| `first_order` | detached | detached | read updates | cheapest |
| `keys` (**default**) | with graph | detached | read + where to write | no second derivatives |
| `exact` | with graph | `create_graph=True` | read + where + what to write | double backward |

### Test time (deployment)

Given new text, split into windows of T+1 tokens:

1. Run forward and backward at the current weights, with the same loss normalization as training.
2. Update `W ← W − η·Σ_windows ∇_W l` for the plastic matrices only.
3. Score later text with the new weights. The consolidated text doesn't need to be in context.

That's plain SGD. It equals the training rule for a "group" made of the new windows.

### Scaling notes (not needed tonight)

The per-sequence materialized form costs memory of B × (plastic params). That's fine at toy scale: 3 blocks × 786K params × 32 sequences ≈ 75M floats.

At scale, use the group-total form:

```
Y_i = U_i (W − η S_g)^T + η (U_i U_i^T) D_i
```

This is one extra matmul plus a T × T self-term per sequence. Memory becomes one S_g per group.

---

## 4. Holes and their mitigations

Build the mitigations in from the start.

1. **Amount of data.** Training always sums over G−1 group-mates; deployment might be 1 window or 100.
   - Randomize G every step: G ∈ {1, 2, 4, 8}, with K = B/G groups. G = 1 means "no update," which also keeps the base model good.
   - Test amounts never seen in training (16, 32).
   - Compare `--norm sum` vs `mean`.
2. **Only one step is ever trained.** A lifetime is many consolidation steps at drifting weights.
   - Not fixed tonight. **Measure it** (composition eval, §6).
3. **Damage to unrelated text.** The cross term alone rewards helping related text and never punishes hurting other text. That's why the unrelated-query term exists. Run one ablation without it to see the damage.
4. **Leakage.**
   - Windows in a group must not overlap. Require start gaps ≥ T+1. Adjacent windows also leak: a window's last target is the next window's first input.
   - Dedupe identical windows within a group.
   - **Test:** perturbing sequence i's *targets* must not change sequence i's cross-objective logits.
5. **Shared-direction exploit (`exact` mode).** The model could put a sequence-independent component into every δ. The sum over group-mates then turns it into a free shift whose size depends on G.
   - Detect it: log the mean cosine between per-sequence gradients g_j of **different** groups. It should be ≈ 0; flag anything above 0.1.
   - Randomized G and the unrelated term both discourage it.
6. **Capacity.** The cross term is linear attention, not softmax. Expect weaker exact recall than ICL; that's inherent.
7. **Memory/compute.** It's fine at toy scale. Log step time and peak memory.
8. **Only topic adaptation.** The easiest gain from a related update is shifting toward the file's style. Measure **specifics** separately: identifier characters (§6).

---

## 5. Implementation plan (in this repo)

Keep this project's code in its own folder. Don't modify the TTT-E2E files or `train.py`.

```
inbatch/                               this project
  data.py                           pycode with file boundaries, split by file, group sampler, fixed eval sets
  model.py                          LM wrapper: forward with per-sequence plastic weights; pass-1 forward that records U and outputs
  objective.py                      in-batch loss (leave-one-out, unrelated term, grad modes, G sampling), consolidate()
  train.py                          training loop, modeled on ../train.py (resume, wandb, ckpt, cosine schedule)
  evaluate.py                       the deployment protocol (§6)
  tests/check_exact.py              float64 exactness and leakage tests
scripts/make_pycode_files.py        dataset with file boundaries and paths
docs/IN_BATCH_LEARNING.md                 copy of this handoff
docs/IN_BATCH_LEARNING_RESULTS.md         results, decisions, open questions
```

Run as `python -m inbatch.train ...` from the repo root. Use a separate wandb project: `continual-context-learning-inbatch`.

### Reuse from the repo

- `architecture/layers.py`:
  - `LM`, `Block`, `Attention`, `RMSNorm`, `FeedForward`.
  - `Block.forward(x, fast_weights=...)` already runs `ff_layer` with per-sequence weights `(w_1, w_2, w_3)`, each (B, out, in). That's pass 2 for MLP-only plastic matrices.
- `architecture/config.py`: `ModelConfig`.
- Use full attention (`window_size=None`). Build the model with `use_flex=False`, because pass 2 needs ordinary autograd. Try `torch.compile` later, only if needed.
- `scripts/job.sh` and `scripts/submit.sh` (frozen code copy, requeue on preemption). Follow the README for how runs are submitted.
- `data.load_tokens` style caching.

### Data: `scripts/make_pycode_files.py`

`pycode.txt` lost its file boundaries (files were joined with `\n\n`), so build a new dataset with boundaries.

1. Use the same file collection and filters as `scripts/make_pycode.py`.
2. Strip non-ASCII **per file**, before joining.
3. Save:
   - the joined text;
   - per file: (start, end) offsets, package name, and relative directory.
4. Tokenize the same way (sorted characters plus a padding token).

Notes:

- `make_pycode.py` needs the 20 packages it lists. Use the lm_playground venv if it's available. Otherwise use stdlib plus whatever is installed, and record the file list.
- This is a new dataset either way. Only compare models trained on it with each other.
- **Split by file, not by offset:** 98% train files, 2% held-out files (seeded).
- Split the held-out files into a **tuning** half (for choosing deployment η) and a **report** half.

### Group sampler (`--group_by`)

- `file` (**default**): pick a file with probability proportional to its length. Requires length ≥ G·(T+1) + gaps. Sample G non-overlapping windows with start gaps ≥ T+1.
- `package`: G windows from G different files of the same package directory. Use it later, for transfer.
- `random`: G windows from G random files. **Run it as a full arm, not just a control** (see §1, "Same file vs. random groups").
- **The baseline uses the same `file` group stream** with the plain loss only, so both see the same token distribution.

### Objective pseudocode (`inbatch/objective.py`)

```python
# x, y: (B, T); B = K*G; sequence b is in group b // G. Sample G per step from --G_choices (default 1,2,4,8).
logits1, rec = model.forward_record(x)                      # rec per plastic block: u=(B,T,d), z=(B,T,hid), a1, a2, o
l1 = ce(logits1, y, reduction='none').view(B, T).mean(1)     # l_j(θ), (B,)
outs = [a1, a2, o of every plastic block]
D = torch.autograd.grad(l1.sum(), outs, create_graph=(grad_mode == 'exact'), retain_graph=True)
for each plastic matrix m (input U_m: u for lin_1/lin_2, z for lin_3; output-grad D_m):
    U_m = U_m.detach() if grad_mode == 'first_order' else U_m
    g = torch.einsum('bto,bti->boi', D_m, U_m)               # = ∇_W l_b, exact per sequence
    S = g.view(K, G, *g.shape[1:]).sum(1)                    # group totals
    loo = S.repeat_interleave(G, 0) - g                      # sum over the OTHER members of b's group
    other = S[perm].repeat_interleave(G, 0)                  # whole other group (perm: derangement of K groups; skip if K == 1)
    if norm == 'mean': loo, other = loo / max(G - 1, 1), other / G
    W_loo[m]   = W_m - eta_m * loo                           # (B, out, in)
    W_unrel[m] = W_m - eta_m * other
loss_cross = ce(model.forward_fast(x, W_loo), y).mean()
loss_unrel = ce(model.forward_fast(x, W_unrel), y).mean()
loss = (w_plain * l1.mean() + w_cross * loss_cross + w_unrel * loss_unrel) / (w_plain + w_cross + w_unrel)
```

- `eta_m = exp(log_eta_m)`, one learnable scalar per plastic matrix.
  - `--eta_init 0.1`, `--eta_learn` (default on).
  - Log all η values, plus the relative update size `||η·loo|| / ||W||`.
- Default weights: `w_plain = w_cross = w_unrel = 1`.
- **Log each loss term separately.** `plain − cross` is the in-training benefit of the update; `unrel − plain` is the in-training damage.
- `consolidate(model, windows, eta_mult)` for deployment: one plain SGD step on the plastic matrices with the same normalization. Implement it two ways and test that they agree:
  - with ordinary `autograd.grad` on the parameters;
  - through the same einsum path as training.

### Training defaults

Same as the repo's `train.py`:

- seq_len 256, embed 256, 6 layers, 4 heads, hidden ×4;
- batch 32, AdamW lr 1e-3, β2 0.95, grad clip 1.0, cosine schedule with 10% warmup;
- 5,000 steps, float32 (TF32 off, like `train.py`).

Plastic matrices: top 3 blocks' MLPs (`--plastic_blocks 3`).

### Tests (`inbatch/tests/check_exact.py`, float64, tiny config: embed 32, 2 layers, T 16, B 6, G 3)

1. **Exactness.** For each i, build θ_{-i} explicitly:
   - loop over group-mates, take separate backward passes, sum the parameter gradients, and apply them to a copy of the model;
   - run an ordinary forward.

   The pass-2 logits must match to ~1e-10. Do this for every `grad_mode`'s forward value, and for the unrelated-query weights.
2. **Gradient.** In `exact` mode, ∂L/∂θ must match autograd through the explicit-copy construction (e.g. `torch.func.functional_call`).
3. **Leakage.**
   - Changing sequence i's targets y_i must not change sequence i's cross logits.
   - It must change its group-mates' cross logits.
   - It must change nothing in other groups' cross logits, except through the unrelated term of the group that uses it.
4. **Sampler.** Windows in a group don't overlap and have start gaps ≥ T+1. Held-out files never appear in training.
5. **Deployment.** `consolidate` matches the training rule: consolidating on group-mates and then scoring sequence i equals the cross logits.

Also run a short smoke training run (30 steps) of every configuration before submitting real runs.

---

## 6. Evaluation: the deployment protocol

This is the real test. All models get the identical protocol.

### Fixed eval sets (seeded, from held-out files)

- **Same-file:** files long enough for `n_A` write windows + 4 read windows, all non-overlapping (gaps ≥ T+1), with `n_A ∈ {1, 2, 4, 8, 16}`.
- **Package transfer:** read windows from *other* held-out files of the same package. Use what's available, since held-out files are few.
- **Unrelated:** a fixed set of windows from other held-out files.

### Per eval file

- Consolidate on its write windows (one step, per-file weights; batch over files as in training).
- Measure on the read windows:
  - `Δ_same = loss_after − loss_before`;
  - `Δ_pkg` on package read windows;
  - `Δ_unrel` on unrelated windows.
- **Specifics.** Within the read windows, take the characters that belong to identifiers (regex `[A-Za-z_][A-Za-z0-9_]*`) that **also appear in the write windows** and are **rare** in the training corpus (e.g. in < 0.5% of train files). Report Δ on those characters separately. This is the "did it learn specifics or only style" number.
- **Base quality:** loss with no update, compared with the baseline.

### Step size

- In-batch models: the trained η times `{0.25, 0.5, 1, 2, 4}`.
- Baseline (no trained η): an absolute grid `{0.003, 0.01, 0.03, 0.1, 0.3, 1}`, applied to all plastic matrices.
- **Choose each model's best setting on the tuning files** (by `Δ_same` subject to `Δ_unrel ≤` the baseline's at its chosen setting, or report the trade-off curve). **Report on the report files.**

### Composition

- Consolidate files f1…fk one after another, each step at the current weights, with k ∈ {1, 4, 16}.
- Then score the read windows of every file, giving retention as a function of how many steps ago the file was consolidated.
- Score unrelated damage after k steps.

### Amount extrapolation

`n_A` = 16 is beyond the trained group sizes (max 7 group-mates).

### ICL ceiling (optional, only if cheap)

A seq_len 512 model scoring a read window with one write window in context. Skip it tonight unless everything else is done.

Report means ± std over seeds, and keep per-file numbers in the results JSON.

---

## 7. Runs, in priority order

Measure step time first. The in-batch step should cost about 2–3× a plain step (pass 1 + pass 2 + unrelated pass).

**Phase 0 (do first): code and tests.** Data builder, sampler, objective, `consolidate`, evaluation, tests, smoke runs. Don't submit real runs until the exactness and leakage tests pass.

**Phase 1 (main comparison, 3 seeds each, 5k steps):**

| name | objective |
|---|---|
| `M0_plain` | plain loss only (same grouped data stream) |
| `M1_file` | in-batch, `--grad_mode keys`, G ∈ {1, 2, 4, 8}, unrelated term on, sum norm, `--group_by file` |
| `M1_random` | same as `M1_file`, but `--group_by random` |

Also run `M0_plain_long`: the plain loss for the same wall-clock time as M1 (compute-matched), 1 seed.

**Phase 2 (ablations, 1 seed each; add seeds where something looks real):**

| name | change from M1_file | question |
|---|---|---|
| `A_fo` | `--grad_mode first_order` | Does learning *where to write* matter? |
| `A_exact` | `--grad_mode exact` | Does learning *what to write* add more, or trigger the exploit? |
| `A_no_unrel` | `w_unrel 0` | How much damage without the penalty? |
| `A_fixedG8` | G = 8 always | Does randomizing G help amount extrapolation? |
| `A_mean` | `--norm mean` | Normalization vs extrapolation |
| `A_all_blocks` | `--plastic_blocks 6` | More plastic matrices |

**Phase 3 (only if Phase 1 is positive):**

- 20k steps, `M0_plain` vs `M1_file`;
- `--group_by package` training;
- a `--group_by` mix of file and package.

---

## 8. How to read the results

**Success (Phase 1)** needs all four:

1. At each model's best deployment η (tuned on tuning files), M1's `Δ_same` is clearly more negative than M0's: outside the seed spread, ideally ≥ 1.5× the improvement.
2. `M1_file` beats `M1_random` on `Δ_same`, and especially on identifier characters.
3. M1's `Δ_unrel` is no worse than M0's at their chosen settings.
4. M1's base loss (no update) is within ~2% of M0's.

**Strong success:** the advantage is largest on **identifier characters** (specifics), and it holds on package transfer, at n_A = 16, and over k = 4 sequential steps.

**Red flags:**

- the gain only appears at the trained amount of data;
- damage to unrelated text;
- cross-group gradient cosine > 0.1;
- base loss much worse;
- `M1_random` ≈ `M1_file` (the gains don't come from relatedness).

**Expected failure points** (say so plainly if they happen): amount extrapolation (hole 1) and composition over many steps (hole 2).

---

## 9. Deliverables by morning

- Code in `inbatch/`, the data builder script, and passing tests (with the test log).
- `docs/IN_BATCH_LEARNING_RESULTS.md`:
  - a table of all runs with base loss, `Δ_same`, `Δ_pkg`, `Δ_unrel`, identifier-character Δ, best η, step time and peak memory;
  - curves of Δ vs n_A and retention vs k;
  - a short "what this means" section;
  - **a log of every decision you made that this handoff didn't specify.**
- Copy this file to `docs/IN_BATCH_LEARNING.md`.
- Commit to a branch, not main. Don't push unless told to.

## 10. Out of scope tonight

- Anything from the TTT-E2E variants (sliding windows, inner loops within a sequence).
- Changing the deployment rule away from plain SGD (no Adam, no clipping unless it's in training too).
- Synthetic data, distillation targets.
- Attention matrices as plastic matrices (later).
- Larger models or other datasets (later).

## 11. Open questions for the user

Don't block on these: pick a default, note it, move on.

- Plastic matrices: MLPs only vs. all linear maps; top half vs. all blocks.
- Sum vs. mean normalization as the long-term choice.
- Is same-file grouping the right notion of "related," or should package/retrieval grouping be the main one?
- Should the unrelated-query term be weighted to reflect deployment, where most later text is unrelated?

## References

- Irie, Csordás & Schmidhuber 2022, The Dual Form of Neural Networks Revisited: https://arxiv.org/abs/2202.05798
- von Oswald et al. 2023, Transformers learn in-context by gradient descent: https://arxiv.org/abs/2212.07677
- Chan et al. 2022, Data distributional properties drive emergent ICL: https://arxiv.org/abs/2205.05055
- Raventós et al. 2023, Pretraining task diversity and the emergence of ICL: https://arxiv.org/abs/2306.15063
- Allen-Zhu & Li 2024, Physics of LMs 3.1 (storage vs extraction; celebrity helps minority): https://arxiv.org/abs/2309.14316
- Yang et al. 2024, Anticipatory recovery: https://arxiv.org/abs/2403.09613
- Kim et al., Knowledge entropy decay: https://arxiv.org/abs/2410.01380
- Dohare et al. 2024, Loss of plasticity: https://www.nature.com/articles/s41586-024-07711-7
- Tirumala et al. 2022, Memorization without overfitting: https://arxiv.org/abs/2205.10770
- Shi et al. 2024, In-Context Pretraining: https://arxiv.org/abs/2310.10638
- Zhong et al. 2022, TRIME (in-batch memory): https://arxiv.org/abs/2205.12674
- Kossen et al. 2021, Non-Parametric Transformers: https://arxiv.org/abs/2106.02584
- Cohen et al. 2024, RippleEdits: https://arxiv.org/abs/2307.12976
- Padmanabhan et al. 2023, Propagating knowledge updates via distillation: https://arxiv.org/abs/2306.09306
- Eyuboglu et al. 2025, Cartridges: https://arxiv.org/abs/2506.06266
- Finn et al. 2017, MAML: https://arxiv.org/abs/1703.03400
