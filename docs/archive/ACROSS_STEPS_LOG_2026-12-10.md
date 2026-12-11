> **Archived log (2026-12-10).** This is the full working log of the day. After the clean-up that evening, the code
> keeps only the method that worked (the bucket objective with per-unit step sizes) and the stream evaluation; the
> code of every other idea here (pipelines, mixed reads, whitened / K-FAC / Adam steps, lookahead, centering, ReGLU,
> step_mean, the input-side matrix, ...) is in `$SCRATCH/continual-context-learning/archive/before_cleanup_2026-12-10`
> (with `uncommitted.diff` against commit baa1dc6). The clean summary is
> [../ACROSS_STEPS_IN_BATCH_LEARNING.md](../ACROSS_STEPS_IN_BATCH_LEARNING.md).

# In-batch learning across training steps

Started 2026-12-10. Notes, ideas and results for the direction the user wants to push: in-batch learning (IBL) at about
the cost of normal training, by reusing what normal training already computes. Earlier one-pass work is in
[ONE_PASS_IN_BATCH_LEARNING.md](ONE_PASS_IN_BATCH_LEARNING.md), the method in [IN_BATCH_LEARNING.md](IN_BATCH_LEARNING.md).

**Current best (2026-12-10, ~20:45), 384 × 6, all linear weights plastic, mixed group sizes, 24k steps.**
- **Method:** one bucket (idea 13), with per-unit step sizes (idea 15) and a quarter of every group writing. Each
  training step runs the previous batch's reading windows at W − η ((a bᵀ) ⊙ A), A the summed gradient of all writing
  windows of the previous batch, then the current batch's writing windows at W. Two compiled half-batch passes, the
  plastic weights moved in place (`--objective bucket --unit_eta --pipe_write_frac 0.25`).
- **Test time:** one plain SGD step on the file's text, with the learned per-matrix and per-unit step sizes, which
  are fixed (objective.apply_step). No statistics are collected at test time.
- **Numbers (3 seeds):** loss after one step 1.8312 (base 1.949 ± 0.004, Δ_same −0.118 ± 0.012 at Δ_unrel ≤ 0.001);
  stream evaluation 1.828 to 1.829. The plain model with 42 learned step sizes: 1.906 to 1.915 (stream 1.909). The
  earlier pipeline with mixed reads: 1.878.
- **Cost:** 1.17 times the step time of plain training and 0.64 times its peak memory (one bucket with per-unit step
  sizes, pipe_timing6.sh).
- **What the per-unit step sizes learn:** they nearly switch off the step on input features with very large second
  moments, a diagonal input whitening learned by in-batch learning. Training only them on a plain model does not help
  (1.925); the base weights have to be trained with them.
- **Weak point:** over chains of 16 files, the damage to unrelated text builds up (+0.058 at the learned step sizes).
- **No gain:** a learned input-side matrix of the step on top of the per-unit step sizes (idea 16: 1.8343), groups
  of 2, 4, 8 with per-unit step sizes (1.8465), a plastic output layer (evaluation probe), the expected step removed,
  one writer in 8.

**Earlier summary (2026-12-10 afternoon).**
- The simplest across-steps form works: a two-stage pipeline. Each group's first half runs at training step t and
  writes; its second half runs at step t + 1 and reads their step. Every training step is one batch of B windows, one
  forward and one backward pass each (ideas 1 and 4).
- A kept step that is old costs little: the pipeline is as good as halves within a step at 384 × 6 (loss after the
  step 1.889 against 1.891), and lags of 4, 16 and 64 training steps give the same final model (idea 6).
- It is cheap: 1.05 times plain training at 768 × 12 with the top 3 MLPs plastic, 1.80 times with all linear weights
  plastic. At equal compute (all linear weights), the pipeline with mixed reads at 48k steps reaches a loss after of
  1.794, against 1.929 for two-pass `keys` at 14k steps.
- **Mixed reads** (idea 3): the reading windows read their own file's step plus another file's step, both kept
  anyway. With all linear weights plastic (the chosen setup), 3 seeds: loss after 1.878 against 1.875 for two-pass
  `keys` (one seed). At 768 × 12 (top 3 MLPs) it is the best method: 1.7135 against 1.7212 for two-pass `keys`.
- **Side note, not expanded (user's decision): the deployment step matters as much as the training** (idea 8). The plain SGD step is not the best step at a
  fixed damage: the natural gradient step is (to second order). Its K-FAC approximation, Q S P with P and Q the
  damped inverse covariances of each plastic matrix's inputs and output gradients on text in general, raises the gain
  at matched damage by 30 to 100% for every model, without retraining (e.g. the all-linear pipeline with mixed reads:
  −0.075 → −0.100 for one window, −0.110 → −0.173 for four). At 768 the plain step's damage comes mostly from a few
  outlier input directions and whitening more than doubles the gain. It is a plain SGD step in fixed coordinates
  (W' = G^{1/2} W C^{1/2}). Training the pipeline with these steps is running (`--whiten`, `--whiten_out`).
- **Next direction: in-batch learning for an Adam step at test time** (idea 10): one Adam step from a fresh state is
  about a sign step, which the pipeline can train for with per-file step matrices.
- Two-pass without its plain term is the best objective at 384 (1.864, 3 seeds), the pipeline's version of it (writers
  that read clean unrelated steps) helps at 768 but not at 384.

## The method as it stands (pipeline with mixed reads)

Per training step t, with a batch of B windows from the data loader (groups of G consecutive windows of one file):

1. Split every group in two halves. The first halves of batch t are the **writing windows**; the second halves are
   kept and become the **reading windows** of training step t + 1.
2. Run one forward and one backward pass over B windows: the writing windows of batch t, with the plain weights, and
   the reading windows of batch t − 1. A reading window of group k runs every plastic matrix W as
   W u − η Σ_s d_s (u_s · u), with the kept inputs u_s and output gradients d_s of its own group's writing windows
   plus those of one other group of batch t − 1 (another file). This is the attention form of applying the step
   −η(S_own + S_other), with S = Σ_s d_s u_sᵀ.
3. The backward pass gives the training gradient of all B windows' losses (the writing windows' plain loss and the
   reading windows' loss with the step) and, for free, the writing windows' inputs U and output gradients D at every
   plastic matrix, which are kept for training step t + 1.
4. One optimizer step on all parameters, including the step sizes η.

Flags: `--objective onepass --onepass_form attention --pipeline --pipe_fused --pipe_mix 1`. Costs per training step,
relative to plain training: 1.27 (384 × 6) and 1.10 (768 × 12) with the top 3 MLPs plastic, 2.4 and 2.2 with all
linear weights plastic. The kept U and D are about the activations of half a batch at the plastic matrices.

## The main idea

IBL needs, for every plastic linear weight and every window, the window's U (the inputs the matrix received at every
token) and D (the gradient of the window's own loss with respect to the matrix's outputs at every token). The window's
gradient for that matrix is D^T U. Normal training computes both in every forward and backward pass, so they come for
free. Two-pass IBL computes them in a first pass and then runs every window a second time with a step made of its
group-mates' U and D.

The idea: keep the U and D of windows across training steps, like a sliding window, and let windows in later training
steps read them. Every window then runs forward and backward once, at full batch size, like in pipeline parallelism.
Reading a step costs about as much as the attention form costs in halves.

## The issues (as of 2026-12-10 morning)

1. **Staleness.** The kept U and D were computed with the parameters of an earlier training step. Measured across
   training steps with the write/read split: the carried step is 5 to 11% less useful than the same step recomputed at
   the current parameters. U goes stale as well as D. A stored D can't be refreshed from the current training step: a
   window's D comes from that window's own forward and backward pass.
2. **Reading and writing in the same pass.** If a window runs with the step (reads) and its U and D are then kept for
   later windows (writes), its gradient was taken at the stepped weights, and later steps build on earlier ones (the
   sequential rule). With the learned step sizes this ran away in 5 runs (NaN): the step of one row grew from about 5%
   of its matrix to 10⁷ to 10¹⁰ within a few training steps. The quadratic picture: δ_{r+1} = (I − ηH)δ_r − ηg_r, so
   a direction where η times the curvature exceeds 2 grows geometrically; once the step is large, the activations and
   output gradients grow too, so the growth gets faster than geometric. The user's point: the outer training keeps
   going, so it should adapt to the sequential rule. That is right as long as it stays stable; the observed problem is
   a fast blow-up on rare batches. The sequential rule is also the natural deployment rule for continual learning (a
   stream where every new window both benefits from the step so far and is added to it), and at deployment one step
   per window in order is as good as one summed step, or better (question 8).
   The fix used so far is the write/read split: each window either writes (runs with no step) or reads.
3. **First-order only.** The writing windows' computation graphs are gone when later windows read, so the reading loss
   can't train the writing windows (no `keys`). `keys` added about 0.008 to two-pass at 384 × 6, little to halves.
4. **Correlated batches.** When a batch row follows one file for several training steps, consecutive batches share
   files. Plain training on such batches: base loss 0.006 worse (mixed group sizes); with groups of 8 more.
5. **Memory** for the kept U and D (all linear weights plastic at 768 × 12 ran out of memory).
6. **The unrelated term.** It is what two-pass has over halves at 384 × 6, and about half of the gap at 768 × 12. In two
   pass it costs an extra forward pass; adding it inside one pass by replacing reading windows hurt.
7. **Which windows train the model with no step.** Base loss and benefit trade about one for one in every one-pass
   variant so far: the loss after the step is 1.885 to 1.900 for all of them (384 × 6, 24k steps), against 1.873 for
   two-pass.

## Related work (literature search, 2026-12-10)

- **Stale memories across training steps.** Transformer-XL (Dai et al. 2019), the Compressive Transformer (Rae et al.
  2020) and the Block-Recurrent Transformer (Hutchins et al. 2022) keep states from the previous training step with a
  stop-gradient and don't discuss staleness. Memorizing Transformers (Wu et al. 2022) reuse keys and values computed in
  earlier training steps, with a data pipeline like the across-steps one (each batch row reads one document in order
  across training steps). Their fix: "To reduce the effects of staleness, we normalize keys and queries", and "models
  seem to be able to cope with a limited degree of staleness". Large memories trained from scratch sometimes did worse,
  so they pretrain with a small memory and fine-tune with a larger one. In metric learning (XBM, Wang et al. 2020) and
  contrastive learning (MoCo, He et al. 2020), stored embeddings drift slowly except early in training. XBM keeps the
  embeddings of the last batches as a queue and switches it on only after a warm-up, when the drift has become slow.
  MoCo's queue holds keys from hundreds of earlier training steps; computing them with the current encoder
  (momentum 0) failed to train, and computing them with a slowly moving average of the encoder fixed it. So keeping
  values for a few training steps is known to be fine, and keeping them for hundreds of steps needs something that
  keeps them consistent. The lag runs below measure where IBL is between the two.
- **Pipeline and asynchronous training.** PipeDream (Harlap et al. 2019) keeps the old weights for the backward pass
  (weight stashing). PipeMare (Yang et al. 2021) and pipelined backpropagation (Kosson et al. 2021) find that the stable
  step size shrinks with the delay, and predict the weights linearly. DC-ASGD (Zheng et al. 2017) corrects a stale
  gradient with a Taylor term, using λ g⊙g for the Hessian. All of this is about the outer gradient at old weights; none
  gives a cheap correction for stale activations (U, D).
- **Stable sequential writes.** Implicit SGD (Toulis & Airoldi 2017) for a linear model is the explicit step scaled by
  1/(1 + η‖x‖²), which is normalized LMS, and it doesn't diverge. Longhorn (Liu et al. 2024) derives the same for a
  matrix memory. The delta rule needs normalized keys and a bounded write strength (Schlag et al. 2021: "the models
  diverged otherwise"; DeltaNet, Yang et al. 2024). Autostep (Mahmood et al. 2012) divides the step size by
  max(1, effective step size). Dynamic evaluation (Krause et al. 2018) uses RMS normalization from training statistics
  and a decay toward the trained weights. TTT layers (Sun et al. 2024) and Titans (Behrouz et al. 2024) use
  normalization, chunks, and a decay. All of them bound each write.
- **First-order meta-learning.** In Reptile's analysis (Nichol et al. 2018), sequential SGD steps give
  g_i ≈ ḡ_i − αH̄_i Σ_{j<i} ḡ_j, whose second term increases the inner product of gradients of the same task.
  First-order MAML keeps half of MAML's term, and that is what a first-order read does. Meta-gradient RL (Xu et al.
  2018) uses "online cross-validation": an update made on one sample is measured on a later one, the closest published
  match to writing now and reading at a later training step. Hypergradient descent (Baydin et al. 2018) gets the step
  size's gradient from the last two gradients, which were computed anyway.
- **Cheap two-pass.** Fast Weight Layers (Clark et al. 2022) put the plastic layer on top of the transformer, so the
  second pass covers only that layer. TracIn (Pruthi et al. 2020): the first-order loss change of window C from window
  A's step is −η Σ_{t∈C, s∈A} (u_t·u_s)(d_t·d_s), computable from U and D alone (the value, not its training gradient).
- **The objective without the plain term, and mixed reads, in continual meta-learning.** OML (Javed & White 2019)
  meta-trains a representation for continual learning with an inner loop of SGD steps on a short trajectory of one
  task, and an outer loss evaluated after those steps on the trajectory's samples plus random samples from the whole
  dataset, with no loss before the inner steps. That is two-pass without the plain term (cross plus unrelated), which
  is the best objective found here. ANML (Beaulieu et al. 2020) uses the same outer loss. MAML's outer loss also has no
  term before adaptation. Mixed reads are like an inner trajectory over two files, with the outer loss on the first.
- No paper found that keeps per-window U and D across training steps for meta-learning.

## Ideas

### 1. A two-stage pipeline (`--pipeline`, `objective.pipe_loss`)

The simplest form of the idea. Every batch of K groups of G windows (same-file groups, as usual) is split in two
halves. The first half of every group runs at training step t, with no step, and writes: its U and D are kept. The
second half runs at training step t + 1 and reads the step made of them. So every training step runs, as one batch of B
windows, the second halves of the previous batch and the first halves of this one. Every window runs forward and
backward once, and the step is exactly one optimizer update old.

This is halves (within a step) with its two micro-batches moved to two consecutive training steps, like the stages of a
pipeline. It addresses some of the issues directly:
- staleness (issue 1) is the smallest possible across steps (one update);
- consecutive batches share files only in pairs (issue 4), against G training steps when a row follows one file;
- the memory (issue 5) is that of halves: the U and D of one training step's writing windows;
- no window reads and writes (issue 2), so nothing compounds.

The training loss at step t, with W_t the writing windows of this batch and R_t the reading windows (the second halves
of the previous batch), first-order (sg: stop-gradient):

  L_t = (1/B) [ Σ_{i ∈ R_t} ℓ_i(θ_t − η Σ_{j ∈ W_{t−1}, g(j) = g(i)} sg ∇ℓ_j(θ_{t−1})) + Σ_{j ∈ W_t} ℓ_j(θ_t) ].

Halves is the same with θ_{t−1} replaced by θ_t in the step. The difference in the step is −η Σ_j (∇ℓ_j(θ_{t−1}) −
∇ℓ_j(θ_t)) ≈ η Σ_j H_j (θ_t − θ_{t−1}), of the size of one optimizer update times the curvature.

**The unrelated term for free (`--pipe_unrel p`).** The writing windows can read a step too: the step of a group of the
previous batch, whose keys and values are kept anyway for the reading windows. That is an unrelated step (another
file), so their loss is the unrelated term of the two-pass objective, at no extra cost. Then no window is run at the
model's own weights except in batches with G = 1, as in two-pass, where the plain term is a third of the loss.

The cost: these windows' writes are gradients taken at θ_t + δ_u, with δ_u the unrelated step:
∇ℓ_j(θ_t + δ_u) ≈ ∇ℓ_j(θ_t) + H_j δ_u. The extra part H_j δ_u is the change of window j's gradient along a step made
from another file. And δ_u was itself made of writes taken with an unrelated step one training step earlier, so the
extra parts chain across training steps through unrelated files: with s_t a group's step at step t,
s_t ≈ −η Σ_j (g_j + H_j s_{t−1}^u), a geometric series in −η Σ_j H_j along the unrelated steps. It stays small if a
step changes the gradients of unrelated windows little, which is close to what the unrelated term trains (it trains a
step not to change the loss of unrelated windows). `--dirt_every n` measures the extra part: the relative difference
between these writes and the writes the same windows give with no step.

### 2. Reading and writing in the same pass, with a bound on the step (`--step_cap`)

Every stable fast-weight and test-time-training method bounds each write (related work above). The simplest bound that
keeps the plain gradient direction is a trust region on the step that a window reads: every matrix's step is scaled
down, per group or row, so that η‖S‖ ≤ cap · ‖W‖ (`objective.cap_step`, the copies form). This is gradient clipping, as
normal training does for the same reason (rare spikes), applied to the step. The logged largest step was at most 5.5%
of its matrix in the run that diverged, so a cap of 0.2 should only act when a step runs away. Test: the two runs that
diverged, rerun with `--step_cap 0.2`: in order with 42 plastic matrices (diverged at step 6687 in both of its runs,
the same batches) and across training steps with the keys option (diverged at step 3000).

### 3. Mixed reads: the reading windows read their own step plus another group's (`--pipe_mix p`)

Another way to get the unrelated term for free, with every write still taken with no step (so nothing chains). A
reading group reads the sum of its own group's step and the step of another group of the previous batch, both kept
anyway. This is also what the weights look like in continual learning, where they carry the steps of many documents.
To first order (steps held constant), its training gradient is ∇ℓ_i(θ + δ_own + δ_u) ≈ g_i + H_i δ_own + H_i δ_u,
against 2 g_i + H_i δ_own + H_i δ_u for two-pass's cross and unrelated terms of the same window: the same two
corrections, at half the passes. The reading costs twice as many keys.

### 4. One batch per training step (`--pipe_fused`, `model.SegKV`)

The pipeline's reading and writing windows run as one batch of B windows: one forward and one backward pass per
training step, as in plain training, with the step applied to the reading rows only (and to the writing rows when they
read an unrelated step). Checked in float64 against the reference, with and without the unrelated and mixed reads.

### 5. The unrelated read without a chain (`--pipe_unrel p --pipe_unrel_clean`)

The unrelated read for the writing windows, with its source restricted to groups whose writers ran with no step
(`objective.unrel_sources`). Then a write is taken with a step at most one level deep: a step made of clean writes.
With p = 0.5, about half of the writing groups read and half run clean. Checked in float64.

### 6. A longer lag (`--pipe_lag k`) and a direct measure of staleness (`--staleness_every`)

A sliding window over k training steps needs the kept U and D to stay useful for k optimizer updates. With
`--pipe_lag k`, the second halves read k training steps after their first halves wrote (k = 1 is the pipeline above).
Every training step still runs the writers of one batch and the readers of another, so only the age of the step
changes. `objective.pipe_staleness` reruns the writers at the current parameters and compares the step with the kept
one (relative difference and cosine), and the readers' loss with no step, the kept step and the recomputed step. Both
are checked in float64 (at fixed parameters the diagnostic gives zero difference).

### 7. Less weight on the writers' plain term (`--pipe_w_write w`)

Two-pass without its plain term is 0.010 better than two-pass. Neither mixed reads combined with clean unrelated reads
for the writers, nor more other files' steps, closed that gap in the pipeline (table below: 1.871 to 1.876 against 1.874
for mixed reads alone). One difference left: in the pipeline, the writers' loss is the plain term and weighs as much
as the readers' loss. `--pipe_w_write w` scales the writers' loss in the training objective and divides their kept
output gradients by w, so the step is unchanged. Checked in float64.

## Log

Results (384 × 6, 24k steps, top 3 MLPs plastic, one seed unless noted; Δ_same at matched damage on the report files,
Δ_unrel ≤ 0.001; loss after = base loss + Δ_same for one window):

| Run | Base loss | Δ_same, 1 window | 4 windows | Loss after |
|---|---|---|---|---|
| halves within a step, attention form (onepass_halves_attnform_file_mixG_s1) | 1.951 | −0.060 | −0.082 | 1.891 |
| two-pass `keys` (T_M1_file, 3 seeds) | 1.948 | −0.074 | −0.113 | 1.874 |
| pipeline (pipe_halves_file_mixG_s1) | 1.947 | −0.058 | −0.082 | 1.889 |
| pipeline, writers read an unrelated step (pipe_halves_unrel1_file_mixG_s1) | 1.944 | −0.071 | −0.104 | 1.873 |
| pipeline, writers read an unrelated step with p = 0.5 (pipe_halves_unrel0.5_file_mixG_s1) | 1.945 | −0.067 | −0.102 | 1.878 |
| pipeline, mixed reads (pipe_halves_mix1_file_mixG, 3 seeds) | 1.950 | −0.077 ± 0.013 | −0.116 ± 0.025 | 1.874 ± 0.009 |
| pipeline, the writers read clean unrelated steps, p = 0.5 (pipe_halves_unrelclean0.5_file_mixG_s1) | 1.945 | −0.065 | −0.093 | 1.881 |
| the same, p = 0.9 (pipe_halves_unrelclean0.9_file_mixG_s1) | 1.946 | −0.068 | −0.104 | 1.878 |
| mixed reads and the writers read clean unrelated steps, p = 0.5 (pipe_halves_mix1_unrelclean0.5_file_mixG_s1) | 1.946 | −0.070 | −0.104 | 1.876 |
| the same, p = 0.9 (pipe_halves_mix1_unrelclean0.9_file_mixG_s1) | 1.948 | −0.074 | −0.117 | 1.874 |
| mixed reads with three other files' steps (pipe_halves_mix1n3_file_mixG_s1) | 1.944 | −0.073 | −0.113 | 1.871 |
| pipeline, mixed reads with p = 0.5 (pipe_halves_mix0.5_file_mixG_s1) | 1.946 | −0.064 | −0.099 | 1.882 |
| two-pass `keys` without the plain term (keys_file_mixG_noplain, 3 seeds) | 1.955 | −0.091 ± 0.009 | −0.146 ± 0.020 | 1.864 |
| two-pass `keys` without the unrelated term (keys_file_mixG_nounrel_s1) | 1.952 | −0.062 | −0.086 | 1.890 |
| halves within a step, G = 8 (3 seeds) | 2.030 | −0.099 | −0.153 | 1.931 |
| two-pass `exact`, G = 8 (T_C_G8_exact, 3 seeds) | 2.035 | −0.107 | −0.165 | 1.928 |
| pipeline, G = 8 (pipe_halves_file_G8_s1) | 2.015 | −0.078 | −0.112 | 1.937 |
| pipeline, mixed reads, G = 8 (pipe_halves_mix1_file_G8_s1) | 2.008 | −0.090 | −0.132 | 1.918 |
| all 42 matrices plastic: halves within a step (onepass_halves_file_mixG_allblocks_attn_s1) | 1.956 | −0.061 | −0.087 | 1.895 |
| all 42: two-pass `keys` (keys_file_mixG_allblocks_attn_s1) | 1.955 | −0.080 | −0.115 | 1.875 |
| all 42: pipeline (all_pipe_halves_file_mixG_s1) | 1.950 | −0.061 | −0.087 | 1.889 |
| all 42: pipeline, writers read an unrelated step (all_pipe_halves_unrel1_file_mixG_s1) | 1.956 | −0.074 | −0.115 | 1.882 |
| all 42: pipeline, mixed reads (all_pipe_halves_mix1_file_mixG_s1) | 1.944 | −0.076 | −0.116 | 1.867 |
| sequential rule across steps with a step cap of 0.2 (onepass_stream_keys_mixG_cap0.2_s1) | 1.980 | −0.080 | −0.110 | 1.900 |
| all 42: sequential rule within a step (in order) with a step cap of 0.2 (onepass_file_mixG_allblocks_attn_cap0.2_s1) | 1.943 | −0.065 | −0.089 | 1.878 |

768 × 12 (top 3 MLPs plastic, one seed): pipeline 1.738 (base 1.779, Δ_same −0.041), halves within a step 1.743,
halves with an extra pass for the unrelated term 1.738, two-pass `keys` 1.721, two-pass without the unrelated term
1.732, plain model with learned step sizes 1.747. Mixed reads at 768: pending.

- **The pipeline is as good as halves within a step** (−0.058 against −0.060, base loss 1.947 against 1.951), so a step
  one optimizer update old costs nothing measurable.
- **With the unrelated read for the writing windows, the pipeline matches two-pass** in loss after the step (1.873
  against 1.874) at one pass. But this version diverges with groups of 8 and at 768 × 12 (below).
- **Mixed reads match two-pass with every write clean.** Reading own step plus another file's step (`--pipe_mix 1`)
  gives the same loss after the step as the unrelated read for the writers (1.873), without the chain. With groups of
  8 it beats halves and two-pass `exact` (1.918 against 1.931 and 1.928), and with all 42 matrices plastic it beats
  two-pass `keys` (1.867 against 1.875) at about a third of the cost. With p = 0.5 it gets about half of the gain.
  The unrelated step lowers the damage to unrelated text at the trained step size (validation at step 20k: +0.032
  against +0.075 for the plain pipeline), so the evaluation can use a larger step for the same damage.
- **Three seeds of mixed reads**: loss after 1.873, 1.883, 1.865 against 1.873, 1.874, 1.876 for two-pass (same seeds;
  the base loss moves with the seed the same way for both). Equal on average, with more spread between seeds. The
  one-pass methods vary more between seeds in general (halves with groups of 8: ±0.013 in Δ_same).
- **Two-pass without its plain term is better than two-pass** (1.864 against 1.875, 3 seeds; all-linear and 768 runs
  are running). Its base loss is a little worse (1.955 against 1.948): the unrelated term, a window read with another
  file's step, trains the base model as well as the plain term does, and it trains the step not to hurt other files.
  In the pipeline, the writing windows give the plain term and must run with no step to write clean gradients. The
  writers reading clean unrelated steps (idea 5) is the pipeline's way to have less of the plain term.
- **The chain only matters through its depth.** Clean unrelated sources with p = 0.5 tracked the chained p = 0.5 run in
  validation through training (step 20k: same benefit, same damage), so writes taken one step deep are fine.
- **A step cap of 0.2 keeps the sequential rule stable** across training steps (it diverged without the cap), with
  1.6% of the steps capped. But this form has the worse base loss of the rows-follow-a-file data layout (1.980).
- With all 42 matrices plastic, the sequential rule within a step diverged twice (at step 6687) without the cap. With
  the cap of 0.2 it trained to the end, with the cap active for 0.08% of the (group, matrix) pairs, and got 1.878:
  better than halves (1.895), worse than mixed reads (1.867). So the cap is a cheap fix for the rare blow-ups of
  reading and writing in one pass.
- With groups of 8, the pipeline's batches hold 16 files instead of 8, and its base loss is better (2.015 against
  2.030), but its step is less useful (−0.078 against −0.099), so the loss after the step is about the same. Across
  training steps with rows that follow one file (base loss 1.998, Δ_same −0.078) it was the same: more files per batch
  gave a better base loss and a less useful step.

**Continual use at matched damage** (the composition evaluation: chains of 4 or 16 report files consolidated one after
another, 4 windows each, each file's gradient taken at the weights already moved by the files before it; the mean
Δ_same over all files of the chain, at the best step size whose damage to unrelated text after the chain is at most
0.01; `summarize.comp_frontier`, one seed unless noted):

| Run | 4 files | 16 files |
|---|---|---|
| plain model, learned step sizes (3 seeds) | −0.059 | −0.040 |
| halves within a step | −0.091 | −0.065 |
| pipeline | −0.093 | −0.065 |
| pipeline, mixed reads | −0.111 | −0.084 |
| pipeline, writers read an unrelated step | −0.107 | −0.079 |
| two-pass `keys` (3 seeds) | −0.118 | −0.088 |
| two-pass `keys` without the plain term | −0.132 | −0.099 |
| two-pass `keys` without the unrelated term | −0.110 | −0.061 |
| all 42: halves within a step | −0.096 | −0.070 |
| all 42: pipeline | −0.095 | −0.068 |
| all 42: pipeline, mixed reads | −0.120 | −0.090 |
| all 42: two-pass `keys` | −0.127 | −0.097 |

Here mixed reads get 93 to 96% of two-pass, a bit less than in the one-file evaluation, where they matched it.
Training with the unrelated term matters most for long chains (16 files: −0.061 without it against −0.088 with it for
two-pass).

**How out of date the kept step is** (`--pipe_lag k --staleness_every 500`, 384 × 6, mixed group sizes; averages
over 4000-step stretches of training; relative difference = |S_kept − S_fresh| / |S_fresh| over all plastic matrices;
benefit = the reading windows' loss with no step minus with the step, on training data, at the trained step size):

| Lag (training steps) | Steps 0–4k: relative difference, cosine, benefit kept / fresh | 8k–12k | 20k–24k |
|---|---|---|---|
| 1 | 0.16, 0.988, 0.99 | 0.16, 0.989, 0.92 | 0.03, 1.000, 1.00 |
| 4 | 0.63, 0.834, 0.77 | 0.48, 0.905, 0.88 | 0.08, 0.997, 0.98 |
| 16 | 0.98, 0.614, 0.56 | 0.79, 0.756, 0.76 | 0.26, 0.955, 0.91 |
| 64 | 0.71, 0.744, 0.70 | 0.86, 0.679, 0.21 | 0.37, 0.938, 0.93 |

- Even one optimizer update changes the step by 16 to 25% in the middle of training (cosine 0.97 to 0.99), and the
  kept step still gives 92 to 99% of the recomputed step's benefit. By the end of training (small learning rate) the
  difference is 3%.
- The difference grows with the lag, about as lag^0.65 from 1 to 4 (between a random walk, lag^0.5, and a steady
  drift, lag^1), and at 16 and more the kept step is half decorrelated (cosine 0.6 to 0.8) early in training.
- It shrinks with the learning rate: what matters is roughly the learning rate times the lag. So a sliding window
  over training steps can be longer late in training, as XBM found (switch the memory on after a warm-up).

**The age of the kept step doesn't change the final model** (24k steps, the same runs):

| Lag (training steps) | Base loss | Δ_same, 1 window | 4 windows | Loss after |
|---|---|---|---|---|
| 1 (pipe_halves_file_mixG_s1) | 1.947 | −0.058 | −0.082 | 1.889 |
| 1, rerun with the diagnostic (pipe_halves_lag1_stale_file_mixG_s1) | 1.950 | −0.059 | −0.081 | 1.891 |
| 4 | 1.952 | −0.061 | −0.085 | 1.891 |
| 16 | 1.945 | −0.061 | −0.083 | 1.885 |
| 64 | 1.944 | −0.060 | −0.083 | 1.884 |

So steps up to 64 training steps old train the step as well as fresh ones, although during training they give much
less of the recomputed step's benefit. Probably because the final model is shaped by the end of training, when the
learning rate is small and the kept steps are nearly up to date. For the sliding window this means the kept U and D
don't need refreshing; a window of many training steps is possible. (The two longest lags have a slightly better base
loss; within seed noise, but consecutive training steps then share no files, which makes their gradients less
correlated.)

Why the lag doesn't matter, roughly. A reading window's training gradient with the kept step is
∇ℓ_r(θ_t − ηS(θ_{t−k})), against ∇ℓ_r(θ_t − ηS(θ_t)) with a recomputed one (both first order: the step is a constant).
The difference is about −ηH_r (S(θ_{t−k}) − S(θ_t)) ≈ ηH_r J_S (θ_t − θ_{t−k}), where J_S is how the step changes with
the parameters. It is proportional to how far the parameters moved in k steps, so to the learning rate. Training with
a learning rate that decays to about zero ends with nearly no bias, the same argument as for asynchronous SGD with
bounded delays. In between, the kept step acts like a noisy version of the current one. So the user's question (can
the kept D be updated as training goes on?) has a simple answer here: they don't need to be.

**Setup from here on (the user's choice, 2026-12-10):** mixed group sizes with all linear weights plastic, at 384 × 6
and 768 × 12. The results with the top 3 MLPs plastic and with groups of 8 above came out the same way as with all
linear weights, and groups of 8 have a worse base loss and a worse loss after the step.

Step time relative to plain training (`inbatch/tests/pipe_timing.sh`, 384 × 6, 64 × 256, mixed group sizes; plain
0.026 s):

| Variant | Top 3 MLPs plastic | All linear weights plastic |
|---|---|---|
| halves within a step, attention form | 1.26 | 2.14 |
| pipeline, two micro-batches | 1.32 | |
| pipeline, one batch (`--pipe_fused`) | 1.16 | 1.97 |
| pipeline, one batch, mixed reads | 1.27 | 2.41 |
| pipeline, one batch, unrelated read | 1.31 | |

- **The unrelated read for the writing windows (`--pipe_unrel 1`) chains and diverges.** With groups of 8 (384 × 6) it
  diverged at step 2244, with its writes 16 to 38% away from the clean ones. At 768 × 12 (mixed group sizes) the
  difference grew from 22% (step 3500) to 50% (step 4250), and the step ran away at step 4352. With mixed group sizes
  at 384 × 6, the difference was about 11% and the run was stable to step 16k. So the chain predicted above is real:
  writes taken with an unrelated step are made of steps whose writes were taken with unrelated steps, and so on. Idea 3
  replaces it.

## Breadth-first: other families of approaches (2026-12-10 afternoon)

The user asked to look wider than the pipeline (while keeping it, since it works). Families of ways to get the
in-batch learning signal at about the cost of normal training, with the closest work and what each would use from
normal training:

1. **Keep U and D across training steps** (the pipeline, above). Done; mixed reads match two-pass.
2. **Change the write rule, using statistics that training can keep.** The step S = Σ D^T U is the plain gradient.
   Model editing makes edits that barely change the outputs for other inputs: ROME and MEMIT (Meng et al. 2022, 2023)
   scale the edit by the inverse covariance of the layer's inputs, AlphaEdit (Fang et al. 2025) projects it away from
   the directions other inputs use. K-FAC preconditions the input side of a layer's gradient in the same way. MEND
   (Mitchell et al. 2022) learns a small network that transforms the gradient's factors (u, d) into the edit. R2D2
   (Bertinetto et al. 2019) uses a closed-form ridge solution in the inner loop (a step that accounts for the
   redundancy among a window's tokens, like the delta rule). In the pipeline, an input-side preconditioner P only
   changes the kept keys (U P), and its statistics (the covariance of U) can be kept across training steps from the U
   that training computes anyway. It changes the deployment step from plain SGD to preconditioned SGD.
   First test: change only the evaluation step of trained models (`inbatch/write_rules.py`, no training).
3. **Change what the read is trained to match.** Zhang, Choshen and Andreas 2025 ("Can gradient descent simulate
   prompting?") train one SGD step on a context to match the model's own predictions with that context in the prompt
   (a KL to the in-context teacher), with the second-order gradient. Context distillation, Generative Adapter (Chen
   et al. 2025) and CLAM (2026) use the same teacher. In our training, if the windows of a file were also run together
   as one longer sequence, the plain forward pass would give this teacher.
4. **Get the read from the optimizer itself (no extra pass).** Plain training on batches ordered so that consecutive
   training steps see the same files already reads, at step t + 1, the step taken at t (the optimizer's step instead
   of the plastic step). Reptile's analysis (Nichol et al. 2018) says SGD on data from one task in sequence increases
   the inner product of that task's gradients; Fish (Shi et al. 2021) uses this for gradients across domains, MER
   (Riemer et al. 2019) for continual learning. Cost: nothing. But the step is the optimizer's (all files of the batch,
   a small learning rate), not one file's. Already tested (plain_stream_mixG_s1, then step sizes learned on top:
   plain_stream_learnedeta_s1): Δ_same −0.029 against −0.035 for plain training on the usual batches, and a worse
   base loss (1.956 against 1.950). So the optimizer's own step does not act as a per-file write.
5. **Learn the step sizes online from successive gradients** (hypergradient descent, IDBD by Sutton 1992): the step
   size grows when successive gradients of the same file agree. Uses only gradients that exist.
6. **Compress the kept U and D** (random projections, sketches, low rank as in GaLore) to keep many training steps or
   many files cheaply. Matters for a long sliding window and for continual deployment.
7. **Replace the gradient step by a learned write** (hypernetworks, Generative Adapter, CLAM). Leaves the premise of
   in-batch learning (a plain gradient step at deployment), so only for comparison.

### Idea 8: whitened steps (from family 2)

**Status (user, 2026-12-10 evening): a side note, not a direction to expand.** A good in-batch learning method should
improve on plain SGD at test time; a different test-time step is justified only when training uses the same step. The
runs already started that train with the whitened or K-FAC step (so training and test match) are left to finish.

**The rule.** For a plastic matrix with inputs u, the step S = Σ_t d_t u_t^T changes the output for any other input
u' by −η Σ_t d_t (u_t^T u'). If C = E[u u^T] is the covariance of the matrix's inputs on text in general, the step
S P with P = C^-1 is the one that makes a given change on the written inputs with the smallest expected change on
other inputs (the derivation of ROME's rank-one edit, Meng et al. 2022; MEMIT for many edits). It uses the directions
that are rare in text in general (where the file's own identifiers and patterns are) more, and the common directions
less. In practice P = c̄ (C + λ c̄ I)^-1 with c̄ = trace(C) / dim (λ, the damping, keeps P bounded; with the c̄ factor a
typical input keeps its size). It is the input factor of K-FAC.

**It is still a plain SGD step, in other coordinates.** With W' = W C^{1/2} and inputs u' = C^{-1/2} u (the same
outputs), a plain SGD step on W' changes the outputs by −η D^T U C^-1 u, the whitened step. So a model with a fixed
whitening transform in front of every plastic matrix (as in Natural Neural Networks, Desjardins et al. 2015) gets
whitened steps from plain SGD. With P kept as a separate fixed matrix (computed once from text in general), the
deployment step is SGD with a fixed preconditioner per matrix.

**At evaluation only** (`inbatch/write_rules.py`: the trained models unchanged, C from 256 windows of the tune files,
Δ_same at Δ_unrel ≤ 0.001 on the report files, 1 / 4 written windows):

| model | plain step | whitened, λ = 0.1 | whitened, λ = 0.01 |
|---|---|---|---|
| plain training, learned step sizes (plain_learnedeta_s1) | −0.035 / −0.050 | −0.043 / −0.086 | −0.046 / −0.089 |
| two-pass, mixG (T_M1_file_s1) | −0.068 / −0.108 | −0.087 / −0.145 | −0.091 / −0.142 |
| two-pass without the plain term (keys_file_mixG_noplain_s1) | −0.085 / −0.133 | −0.093 / −0.158 | −0.097 / −0.160 |
| pipeline (pipe_halves_file_mixG_s1) | −0.055 / −0.081 | −0.076 / −0.126 | −0.077 / −0.129 |
| pipeline, mixed reads (pipe_halves_mix1_file_mixG_s1) | −0.073 / −0.098 | −0.095 / −0.153 | −0.091 / −0.148 |

(top 3 MLPs plastic, 384 wide.) Every model gains, most at 4 windows (+50% or more for most). The models trained
with in-batch learning gain less than the plain model in relative terms, and the best one (noplain) least: in-batch
training already shapes the inputs so that the plain step interferes less, and whitening does part of the same thing
with no training. The gain is mostly at low damage: on the step size grid of the mixed-reads model, the trained step
size gives Δ_same −0.110 at Δ_unrel +0.0049 with the plain step, and −0.094 at +0.0009 whitened; at Δ_unrel ≤ 0.005
the two are equal for 1 window (−0.110), and whitened is still better for 4 (−0.207 against −0.159).
Projecting out the top k eigenvectors of C (like AlphaEdit's null-space projection) helps less than whitening
(k = 32: −0.084 / −0.130 for the mixed-reads model).

**Related work.** In adaptive filtering, this is the difference between LMS (the plain gradient step of a linear filter)
and RLS (recursive least squares), which multiplies the step by the inverse covariance of the inputs: the speed and the
interference of LMS depend on how unequal the input covariance's eigenvalues are, RLS's do not. In sequence models, the
mesa layer and MesaNet (von Oswald et al. 2023, 2025) solve the in-context least-squares problem exactly, which also
preconditions with the inverse key covariance, but within the sequence (the `gram` rule here is the version within the
written windows). Natural Neural Networks (Desjardins et al. 2015) whiten every layer's input with statistics estimated
from the model (not learned) so that plain gradient descent approximates the natural gradient.

**When is C^-1 the best fixed preconditioner?** Take the step S_w P from a written window w of a file, and G_r the
gradient of the same file's read windows. To first order the gain on the read windows is η⟨G_r, S_w P⟩ = η⟨P, M⟩ with
M = E[S_w^T G_r] (an in × in matrix, averaged over files). As a proxy for the damage, take the expected squared change
of the outputs on other inputs u' (covariance C): E‖S_w P u'‖² = tr(P C P^T K) with K = E[S_w^T S_w]. Maximizing the
gain at a fixed damage (a Lagrange multiplier) gives M = 2μ K P C, so

  P* ∝ K^-1 M C^-1.

If the read windows' gradients are like the written window's own (M ∝ K), this is C^-1, the whitened step. Otherwise
P* also uses which input directions carry over from a written window to the other windows of the same file (M).
Both are estimated from the tune files (write_rules.py, rules `opt` and `optc`, the latter with K replaced by C). The
damage proxy ignores the output side (how much a change of the outputs changes the loss), which K-FAC's output factor
(rule `kfac`) would add.

**Other write rules at evaluation only** (same setting; λ is the damping):

| model | plain | whitened, λ 0.1 | output side only, λ 0.1 | K-FAC (both sides), λ 0.1 | RMS-normalized, ε 0.1 | sparse, top 10% | ridge within the windows, λ 1 |
|---|---|---|---|---|---|---|---|
| plain training, learned step sizes | −0.035 / −0.050 | −0.043 / −0.086 | −0.051 / −0.076 | −0.072 / −0.133 | −0.043 / −0.068 | −0.032 / −0.048 | −0.044 / −0.077 |
| two-pass, mixG (T_M1_file_s1) | −0.068 / −0.108 | −0.087 / −0.145 | −0.083 / −0.129 | −0.094 / −0.157 | −0.074 / −0.115 | −0.065 / −0.099 | −0.070 / −0.100 |
| pipeline, mixed reads (top 3) | −0.073 / −0.098 | −0.095 / −0.153 | −0.083 / −0.120 | −0.100 / −0.167 | −0.077 / −0.119 | −0.067 / −0.101 | −0.075 / −0.105 |
| pipeline, mixed reads (all linear) | −0.075 / −0.110 | −0.095 / −0.158 | −0.086 / −0.136 | −0.100 / −0.173 | | | −0.072 / −0.113 |

K-FAC is the best rule for every model, and it doubles the gain of the plain model (to the level that in-batch training
reaches with plain steps). The diagonal version (RMS-normalized, the step of dynamic evaluation, Krause et al. 2018)
helps much less, and sparse steps hurt. The ridge write within the windows (the delta rule, which does not count
similar tokens twice) helps the plain model a little and not the models trained with in-batch learning.

More rules (same setting, plain step for comparison: pipeline with mixed reads, top 3, −0.073 / −0.098; plain
training −0.035 / −0.050):
- The polar factor of S (all singular values equal, the Muon update): −0.070 / −0.108 and −0.052 / −0.079. Helps the
  plain model only.
- Low-rank steps (top r singular directions, r = 1 to 64): worse at every r (r = 64: −0.072 / −0.093). The step needs
  its full rank.
- The closed-form P* = K^-1 M C^-1 (rule `opt`, from the derivation above, M and K from the tune files): −0.065 /
  −0.094 at λ = 0.1, worse than whitening alone (−0.095 / −0.153) for every model trained with in-batch learning. The
  estimated cross moment M seems to add noise or generic directions; whitening alone is better.
- Every file's step rescaled to the same norm, per matrix or for all matrices together: no change.

**Why K-FAC: the natural gradient is the best step at a fixed damage.** For a small step δ, the damage on text in
general is Δ_unrel(δ) ≈ ⟨ḡ, δ⟩ + ½ δ^T F δ, with ḡ the mean gradient on text in general (near zero for a trained model)
and F the Fisher (the Gauss-Newton matrix of the loss). The gain on the file is −⟨g, δ⟩ to first order. The largest
gain at a fixed ½ δ^T F δ is δ = −η F^-1 g, the natural gradient step. K-FAC approximates F for a linear layer by
G ⊗ C (output gradient covariance times input covariance), so F^-1 g = G^-1 S C^-1, the rule above. So the
matched-damage metric measures what the natural gradient is the optimum of (to second order, which fits the small
damage level of 0.001). This is also the first step of finetuning with the quadratic penalty of EWC (Kirkpatrick et al.
2017), whose Kronecker-factored version is Ritter et al. 2018. Like the whitened step, it is a plain SGD step after a
fixed change of coordinates on both sides of the matrix (W' = G^{1/2} W C^{1/2}).

**At 768 wide, the plain step's damage comes from a few input directions.** For the 768-wide pipeline
(w768_pipe_halves_file_mixG_s1) the whitened step goes from −0.039 / −0.057 to −0.087 / −0.156, and projecting out
only the top 8 eigenvectors of C gives almost the same (−0.087 / −0.152; at 384 wide, the top 8 give little). These are
probably the outlier dimensions of the residual stream known from larger models (massive activations, Sun et al. 2024;
the outlier features of LLM.int8, Dettmers et al. 2022): a plain step along them changes the outputs for all text.

**The full evaluation with whitened steps** (`evaluate.py --whiten_eval 0.1`, eval_whiten0.1.json; all-linear pipeline
with mixed reads, 3 seeds): Δ_same at Δ_unrel ≤ 0.001 −0.0929 ± 0.0045 / −0.1585 ± 0.0082 (plain step −0.0733 ± 0.0027 /
−0.1082 ± 0.0065), loss after 1.8585 (plain step 1.8781). Composition improves as much: the best mean Δ_same over a chain
of 4 files with the damage after the chain ≤ 0.01 goes from −0.115 to −0.163, over a chain of 16 files from −0.086 to
−0.115 (≤ 0.002: −0.041 to −0.066). So the steps of different files also interfere less with each other.

**In training** (`--whiten λ`, pipeline only): the model keeps a running covariance of each plastic matrix's inputs
(from the writing windows, decay 0.99), recomputes P every 50 training steps, and keeps the keys U P, so every read
is u^T P u_s (the step S P). The evaluation uses the model's own P (model.preconds, saved with the model).

**Trained with the whitened step** (all_pipe_halves_whiten0.1_file_mixG_s1, the pipeline without mixed reads, all
linear weights, evaluated with its own P): base 1.9555, Δ_same −0.101 / −0.151, loss after 1.854; the same pipeline
trained with plain steps and whitened only at the evaluation: base 1.9504, −0.091 / −0.155, loss after 1.860; plain
steps throughout: −0.061 / −0.087, loss after 1.889. Training with the matching step adds a little for one window.
With mixed reads (all_pipe_halves_mix1_whiten0.1_file_mixG_s1): base 1.9509, −0.100 / −0.158, loss after 1.851, against
−0.093 / −0.159 (3 seeds, loss after 1.859) for the plain-step model whitened only at the evaluation. Same picture.
Trained with K-FAC steps (`--whiten 0.1 --whiten_out`, evaluated with their own P and Q): without mixed reads base
1.9506, −0.108 / −0.167, loss after 1.843; with mixed reads base 1.9502, −0.111 / −0.171, loss after 1.840. The best
numbers at 384 so far, but with a K-FAC step at test time (a side note, per the user).
(Its validation during training showed the plain step at the trained step size, which looked like a blow-up; fixed:
the two-pass objective now uses the model's preconditioners.)

### Idea 10: in-batch learning for an Adam step at test time

The user's suggestion: at test time, people fine-tune with Adam, not plain SGD. Can train-time in-batch learning match
an Adam step?

**What one Adam step is.** From a fresh optimizer state, Adam's first step has, after bias correction, m̂ = g and
v̂ = g², so the update is −η g / (|g| + ε) elementwise: about −η sign(g) (signSGD), with ε (1e-8 by default) only
mattering for entries near zero. For a file, g is the gradient of its written windows, S = Σ_j D_j^T U_j, so the step is
A(S) = S / (|S| + ε). Later Adam steps on the same text depend on the running averages; one step is the case in-batch
learning trains for.

**Training for it.** A(S) is not linear in S, so it has no attention form (the read is not Σ_s d_s (u_s · u)); the
file's step has to be built as a matrix. In the pipeline this is cheap enough at 384: the writers run with per-group
weights (model.GroupWeights), whose backward pass gives each group's (file's) gradient S_k directly; the kept step is
A(S_k), one (out × in) matrix per group and plastic matrix (about 1 to 2 GB at 384 with all linear weights plastic, for
16 to 32 groups); the readers run with W − η A(S_k) (with mixed reads: plus another group's A). First order: no gradient
through A (the readers' inputs and the step sizes get theirs, like the pipeline with plain steps, where the kept keys
are constants too). `--step_rule adam` (objective.pipe_copies_loss, which the plain-step pipeline can also use with
`--pipe_copies`; the round 16 runs ran the readers and writers as two passes). The evaluation then takes one Adam step
(apply_step with model.step_rule). The per-group matrices are the memory problem of idea 11: they do not scale to
large models.

**Baseline: an Adam step at test time for models trained with SGD steps** (evaluate.py --step_rule adam, eval_adam.json,
the absolute step-size grid): plain training (plain_learnedeta_s1) −0.008 / −0.012 at Δ_unrel ≤ 0.001, against −0.035
/ −0.052 with an SGD step; the all-linear pipeline with mixed reads −0.031 / −0.045, against −0.073 / −0.108. One Adam
step from a fresh state gives about 40% of the SGD step's gain at the same damage, for both models. The ordering of the
models is the same. The Adam-trained pipelines (round 16) are running.

**Trained for the Adam step** (all_pipe_halves_adam_file_mixG_s1, the pipeline without mixed reads, evaluated with one
Adam step): base 1.9436, Δ_same −0.065 / −0.091 at Δ_unrel ≤ 0.001, loss after 1.878. The same pipeline trained and
evaluated with SGD steps: base 1.9504, −0.061 / −0.087, loss after 1.889. An SGD-trained pipeline evaluated with an
Adam step: −0.031 (with mixed reads). So in-batch learning trained for the Adam step makes one Adam step at test time
work as well as the SGD step does for SGD training, with a slightly better base loss. (The learned step sizes are
3e-5 to 2.4e-4 for the attention matrices and MLPs of block 0.) The version with mixed reads is still training.

### Idea 11: lower overhead (time and memory)

The user's goal (2026-12-10 evening): in-batch learning should cost little more than training without it, in time and
in memory, so that people would use it, and it should still give better consolidation with a plain SGD step at test
time. The user also asked to look beyond compressing and trading off.

**Where the overhead comes from** (pipe_timing.sh, batch 64 × 256, mixG, all linear weights plastic, the fused
pipeline): at 384 × 6, 0.051 s per step and 7.6 GB against 0.026 s and 5.2 GB for plain training (2.0 times the time,
1.5 times the memory); with mixed reads 0.063 s and 9.5 GB. At 768 × 12: 0.174 s and 24.4 GB against 0.096 s and
13.2 GB (1.8 times, 1.85 times); mixed reads 0.209 s and 28.9 GB. The number of forward and backward passes is the same
as plain training. The extra cost is the reads in the attention form: a reading token costs Tk (in + out)
multiply-adds per plastic matrix, Tk being the number of written tokens of its group (256 to 1024 here), against
in × out for the matmul itself; the score matrices (reading tokens × Tk) are kept for the backward pass. The ratio
Tk (in + out) / (in × out) = Tk (1/in + 1/out) falls with the width (about 0.8 for a 384 × 1536 MLP matrix with
Tk = 256, 0.4 at 768, 0.08 at 4096), so the attention form is relatively cheaper for wider models, but it grows with
the group size.

**Options** (all first order: no gradient through the kept step):
- **Per-group matrices** (the copies form, `--pipe_copies`, objective.pipe_copies_loss): every reading group runs
  with W − η S_k as a matrix, so reads cost a plain matmul. The kept memory is (number of groups) × (plastic
  parameters): about 1 to 2 GB at 384 but 3 to 11 GB at 768 with 8 to 32 groups, more for larger models. Not
  sustainable.
- **Buckets of summed steps** (`--pipe_copies --pipe_buckets M`): the groups of a batch are split into M buckets and a
  reader reads the sum of its bucket's steps (its own file's step plus those of the other files of its bucket, which
  is what mixed reads do on purpose; mixed reads with three other files gave the same result as with one). The kept
  memory is M × (plastic parameters). With **one bucket**, every reader reads W − η S with S the summed gradient of
  all writers of the previous training step. The writers' part of the weight gradient is computed by the backward
  pass anyway, so this costs one extra copy of the plastic weights and some elementwise work: about the cost of plain
  training. It is first-order MAML (Finn et al. 2017; Nichol et al. 2018) with the inner step taken on the first
  halves of all files of the batch and the outer loss on their second halves.
- **Decay** (`--pipe_decay γ`, one bucket): the kept step is S_t + γ S_{t−1} + γ² S_{t−2} + ..., so readers also read
  the steps of earlier files, as a deployed model that has written many files (fast weights, Hinton and Plaut 1987;
  Ba et al. 2016). Same cost.
- **Low-rank kept steps** (`--pipe_rank r`, objective.compress_kv): every group's step D^T U is replaced by r + 8
  virtual tokens (a randomized range finder, Halko et al. 2011: Q the orthonormal basis of S Ω for a random Ω, kept
  values Q^T and keys Q^T S, so the kept step is Q Q^T S). Reads and kept memory then cost (r + 8)(in + out) per
  group. The deployment step stays the full SGD step, which training then only partly reads; the earlier evaluation
  of low-rank steps for trained models was worse at every rank.
- **Fewer writers per group** (`--pipe_write_frac f`): a quarter of every group writes, the rest reads. More reading
  windows per written token.

**Timings** (pipe_timing2.sh, pipe_timing3.sh; batch 64 × 256, all linear weights plastic, step time and peak memory;
"plain, plastic path" is plain training through the model's plastic-block code, "plain, compiled" without plastic
blocks, from the earlier timing):

| | 384 × 6 | 768 × 12 |
|---|---|---|
| plain, compiled | 0.026 s, 5.2 GB | 0.096 s, 13.2 GB |
| plain, plastic path | 0.035 s, 6.8 GB | 0.130 s, 20.8 GB |
| pipeline, attention form | 0.051 s, 7.6 GB | 0.174 s, 24.4 GB |
| the same, mixed reads | 0.062 s, 9.5 GB | 0.209 s, 28.9 GB |
| one bucket (copies form) | 0.052 s, 6.8 GB | 0.186 s, 32.0 GB |
| four buckets | 0.053 s, 7.0 GB | 0.204 s, 32.0 GB |
| per-group copies | 0.060 s, 8.6 GB | 0.273 s, 60.7 GB |
| the same, mixed reads | 0.063 s, 9.7 GB | 0.306 s, 75.2 GB |
| low rank 32 + 8 (attention form) | 0.193 s, 6.9 GB | 0.515 s, 21.5 GB |

So most of the overhead at 768 is the code path, not the arithmetic of the step: plain training through the
plastic-block code already costs 1.35 times the time and 1.6 times the memory of compiled plain training (eager
matmuls that keep float32 inputs for the backward pass, no fusion). The one-bucket form, through the same custom
autograd functions, is no cheaper than the attention form at 768. Per-group copies do not scale (61 to 75 GB). The
low-rank form saves memory, but its QR decompositions make it 4 to 5 times slower; not worth it.

**The cheapest form: move the weights in place** (`--objective lookahead`, objective.lookahead_loss). With one bucket
and every window reading (the writers too), the pass is plain training's pass at w − η A. So the plastic weights can
be moved in place before the pass and restored after it, as SAM implementations do (Foret et al. 2021), and the pass
runs through the compiled plain blocks (model.fast_plain). A is the previous training step's gradient (of all its
windows: the readers' files are other files, like mixed reads), which the backward pass computes anyway (the weights'
.grad, times the number of windows). The gradient of η is −⟨A, g⟩ per matrix, from the same .grad. Extra cost: A and a
copy of the plastic weights (2 × 4 bytes per plastic parameter), and a few elementwise passes. With decay, A is the
momentum buffer of the raw gradients, so the objective is the loss at a lookahead point along the momentum, as in
Nesterov momentum, but with the large, learned step size of a test-time step.

**Correction to the memory numbers above:** the peak memory in results.json included the validation passes (which
take in-batch steps through the plastic path), so the numbers above overstate the training memory. From 2026-12-10
~17:00, train.py reports the peak of the training steps only (the peak is reset after every validation).

**Timings, training steps only** (pipe_timing5.sh, 384 × 6, batch 64 × 256, all linear weights plastic):

| | step time | peak memory |
|---|---|---|
| plain training (`--objective plain --fast_plain`) | 0.025 s | 4.33 GB |
| lookahead (`--objective lookahead --step_cap 0.05`) | 0.034 s | 4.45 GB |
| lookahead with decay 0.5 | 0.034 s | 4.45 GB |
| one bucket with decay 0.5 (copies form) | 0.052 s | 5.19 GB |
| pipeline, attention form, mixed reads | 0.062 s | 9.52 GB |

So the lookahead costs 1.35 times the time of plain training and 3% more memory (A and the saved weights). Most of
the extra time was small kernels and GPU syncs (cap_step synced once per matrix). With the elementwise work as foreach
ops over all matrices and one sync per step (pipe_timing5b): lookahead 0.026 s and 4.45 GB against 0.025 s and
4.33 GB for plain training, **1.04 times the time and 1.03 times the memory**; with decay 0.5 0.026 s; with centered
plastic matrices 0.029 s (their mean update every 10 steps is a pass through the plastic path). One bucket
costs 2.1 times the time and 1.2 times the memory, and the attention form with mixed reads 2.5 times and 2.2 times.
(The lookahead without a step cap diverged within 5 steps in the timing run with `--center`: the next step is taken at
the moved weights, a feedback loop, so it needs the cap.) check_lookahead (float64): the loss, every parameter's gradient (η's included) and the
restored weights against a reference through explicit copies, with decay, with the cap and with a weight on the
unrelated windows, through the compiled blocks or the plastic path.

Checks (float64, all passed): the copies-form pipeline against the reference pipeline (fused or not, mixed reads,
lags, a quarter writing), buckets against the reference pipeline on the batch reordered so that a bucket is one group
(check_onepass), the decay (check_decay), compress_kv and the pipeline with a rank-r truncation (check_compress).

### Idea 12: the mean of the inputs (centered plastic matrices)

**Observation** (`inbatch/input_stats.py`, 256 held-out windows): for most plastic matrices, the top eigenvector of
the input second moment C is the mean input μ (cosine 0.99 to 1.00), and the mean is a large share of tr C. At 384
(all-linear pipeline with mixed reads), μ is 21 to 42% of the second moment for the attention inputs of blocks 1 to 4
and 2 to 18% for the MLP inputs. At 768 (pipeline, top 3 MLPs), 45 to 59% for the MLP inputs. At 768 with all linear
weights plastic, 30 to 72% for the attention inputs and up to 59% for the MLP inputs. The output gradients D have
mean ≈ 0. So the top directions that the drop-k rule removed at 768 are mostly one direction, the mean.

**Why it matters for a plain step.** With u_t = μ + ũ_t, the plain step is S = D^T U = (Σ_t d_t) μ^T + Σ_t d_t ũ_t^T.
For any later input u' = μ + ũ', the first part moves the output by −η |μ|² Σ_t d_t (plus smaller terms): the same
shift for every token of all text, which is damage. Only the second part depends on how similar u' is to the written
tokens. This is the argument of LeCun et al. 1998 (Efficient BackProp) and Schraudolph 1998 (centering the gradient
factors) for centered inputs in SGD. The learned step sizes agree: the matrices with large input means (the attention
inputs) learned small step sizes (0.001 to 0.1) and the MLP matrices large ones (0.3 to 8.7).

**A fix that keeps plain SGD at test time.** Give every plastic matrix centered inputs, y = W (u − μ) + c, with μ a
running mean of its inputs (a buffer, updated during training without gradient, fixed at test time; no information
across sequences at test time) and c a bias that is not plastic (mean-only batch normalization, Salimans and Kingma
2016). The function class is the same. The plain SGD step on W is then D^T (U − μ). First check, at evaluation only:
the existing models reparametrized this way (c = W μ, the same function), rule `center` in write_rules.py.

**First check, at evaluation only** (write_rules9.json, report split, Δ_same at Δ_unrel ≤ 0.001 for 1 / 4 windows; drop1
projects the top eigenvector out of the inputs, which is about the mean direction):

| model | plain step | centered | drop1 |
|---|---|---|---|
| plain training, learned step sizes (plain_learnedeta_s1) | −0.035 / −0.050 | −0.038 / −0.060 | −0.040 / −0.063 |
| all-linear pipeline, mixed reads (all_pipe_halves_mix1_file_mixG_s1) | −0.075 / −0.110 | −0.079 / −0.117 | −0.080 / −0.131 |

At 384 the models trained without centering gain 5 to 20% from it. (The 768 runs were cancelled: 384 only for now.)

**Trained with centering** (`--center`, model.InBatchLM center): every plastic matrix computes W (u − μ) + b. μ is a
buffer per matrix input (the normalized block input for q, k, v; the input of o; the normalized MLP input for lin_1
and lin_2; the MLP hidden activations for lin_3), set by model.update_means from a pass on 16 windows every 10 steps
(running average with weight 0.1, the first time the mean itself), so it is fixed between updates and at test time.
b is a bias per plastic matrix, trained, not plastic, without weight decay. The plain step of such a model is
D^T (U − μ), and the test-time step is still plain SGD on W. The plain blocks of the compiled path have a centered
version (model.block_centered), so it also works with the lookahead. Checks (check_center, float64, all passed): the
same function as the plain model with b = W μ; the compiled block equal to the plastic path; the plain step of the
centered model equal to D^T (U − μ) of the plain model; update_means; the pipeline (fused or not, mixed reads) and the
lookahead against their references.

### Probe: the output layer as one more plastic matrix (evaluation only)

`inbatch/head_probe.py`: the deployment step also moves the output layer (lm_head) by −η_head times its gradient,
for a grid of η_head (tune split). A gradient step on the output layer raises the logits of the tokens the file used,
in similar contexts (a learned cache model, Grave et al. 2017). Result: a small gain at best. The output layer alone
gives −0.015 / −0.024 (plain model) and −0.018 / −0.028 (pipeline) at Δ_unrel ≤ 0.001. Added to the plastic matrices,
the best η_head (1e-4 to 3e-4) changes −0.032 / −0.058 to −0.035 / −0.063 for the plain model and nothing for the
pipeline (−0.079 / −0.135). Larger η_head damages quickly (its gradient is large: every token moves its target logit).
Not pursued.

### Idea 13: train at the evaluation's operating point (more weight on the damage to unrelated text)

**Observation.** The evaluation scales all learned step sizes by one factor x and reads Δ_same where Δ_unrel = 0.001.
For the trained models that is at x ≈ 0.4 to 0.7, well below the learned step sizes (x = 1):

| model | x = 0.25 | x = 0.5 | x = 1 | x = 2 |
|---|---|---|---|---|
| all-linear pipeline, mixed reads | −0.046 / 0.0002 | −0.081 / 0.0011 | −0.118 / 0.0051 | −0.107 / 0.0233 |
| two-pass `keys` without the plain term (top 3 MLPs) | −0.038 / 0.0000 | −0.068 / 0.0003 | −0.106 / 0.0018 | −0.127 / 0.0091 |
| two-pass `keys` (top 3 MLPs) | −0.034 / 0.0002 | −0.061 / 0.0006 | −0.098 / 0.0026 | −0.118 / 0.0108 |

(Δ_same / Δ_unrel, one window, report split.) The damage grows about 4 to 5 times per doubling of the step size, so
it is mostly the second-order term (curvature of the loss on unrelated text along the step), while the gain is first
order at small steps. Near x = 0.5 for the pipeline, one unit of damage buys about 15 units of gain. Training counts
the two equally (one window of each, weight 1).

**Why that matters.** With gain a η − c η² (c the curvature of the same file's loss along the step) and damage b η²,
training with weight λ on the damage minimizes −a η + (c + λ b) η², so the best η is a / (2 (c + λ b)) and the
representation is pushed to raise a² / (c + λ b). The evaluation at a small damage ε gives a η − c η² with
η = √(ε / b), which for small ε is about a √(ε / b): it rewards a² / b only. With λ = 1 and c comparable to b (the
gain falls from x = 1 to x = 2 for the pipeline, so c is not small), training also works against the same file's
curvature, which the evaluation does not care about. With a large λ the two agree (Lagrangian of the constrained
problem: maximize the gain subject to damage ≤ ε, with λ its multiplier, about 15 here).

**Results: one bucket is the best plain-step result at 384** (one seed each, Δ_same / Δ_unrel at x = 0.25, 0.5, 1, 2):

| run | base | Δ_same, 1 / 4 windows | loss after | x = 0.25 | x = 0.5 | x = 1 | x = 2 |
|---|---|---|---|---|---|---|---|
| pipeline, mixed reads (3 seeds) | 1.951 | −0.073 / −0.108 | 1.878 | −0.046 / 0.0002 | −0.081 / 0.0011 | −0.118 / 0.0051 | −0.107 / 0.0233 |
| one bucket (all_pipe_halves_buckets1_file_mixG_s1) | 1.945 | −0.093 / −0.151 | 1.851 | −0.031 / 0.0000 | −0.056 / 0.0002 | −0.091 / 0.0009 | −0.119 / 0.0039 |
| four buckets | 1.943 | −0.082 / −0.129 | 1.861 | −0.043 / 0.0002 | −0.076 / 0.0008 | −0.116 / 0.0033 | −0.124 / 0.0145 |
| one bucket, decay 0.5 | 1.944 | −0.088 / −0.141 | 1.856 | −0.026 / 0.0000 | −0.047 / 0.0002 | −0.079 / 0.0006 | −0.107 / 0.0027 |

The more files a read sums (one mixed read: 2 files; four buckets: about 8; one bucket: all files of the batch, 8 to
32), the further the learned step sizes sit toward the evaluation's operating point (x ≈ 1.1 for one bucket) and the
larger Δ_same at Δ_unrel ≤ 0.001. Streaming evaluation (stream_eval, 8 streams of 16 files × 4 windows, a step after
every window): one bucket with decay 0.5 −0.089 at x = 1 to 2 (first windows +0.017 at x = 1, later −0.124), the
pipeline with mixed reads −0.091 at x = 1 (first windows +0.085, later −0.150): about the same overall, with much less
damage to the first windows for the decay model.

**The lookahead and writers that read** (one seed each):

| run | base | Δ_same, 1 / 4 windows | loss after | x = 1 | x = 2 |
|---|---|---|---|---|---|
| lookahead, cap 0.05 (lookahead_cap0.05_file_mixG_s1) | 1.943 | −0.068 / −0.121 | 1.875 | −0.041 / 0.0002 | −0.063 / 0.0007 |
| lookahead, cap 0.05, decay 0.5 | 1.942 | −0.070 / −0.117 | 1.872 | −0.042 / 0.0002 | −0.065 / 0.0007 |
| one bucket, writers read the kept step, cap 0.05 | 1.944 | −0.067 / −0.114 | 1.877 | −0.086 / 0.0035 | −0.056 / 0.0160 |
| one bucket, writers read the kept step, cap 0.2 | 1.948 | −0.076 / −0.133 | 1.873 | | |

The lookahead gives what the pipeline with mixed reads gives (1.878) at almost no extra cost, but less than one bucket
(1.851). Its learned step sizes sit at about 1/2.5 of the evaluation's operating point. When the writers also read the
kept step (only other files' steps for them), the damage weighs even more than with one bucket, the learned step sizes
shrink, and the in-batch terms count less in the total loss, so the representation is trained less for them. The
writers' gradient is then also taken at moved weights (a feedback loop that needs the cap). Both make it worse than
one bucket, where the writers run at their own weights.

**Only the step sizes retrained** (the mix1 pipeline model, s1, two-pass objective, first order, 1000 steps; its own
learned step sizes give −0.075 / −0.110): `--w_unrel 1` −0.078 / −0.120 (loss after 1.866), 4: −0.080 / −0.127
(1.863), 16: −0.082 / −0.131 (1.862). More weight on the damage helps the step-size ratios a little, but most of one
bucket's gain (−0.093 / −0.151) is in the representation.

**One bucket as two plain passes** (`--objective bucket`, objective.bucket_loss): the readers' pass runs with the
plastic weights moved in place to w − η A, the writers' pass at w, both through the compiled blocks; the writers'
gradient (set apart from the readers' by moving the .grad tensors aside between the passes) is the next A. The same
loss and gradients as one bucket in the copies form (check_bucket, float64, all passed: with decay, centered or not,
through the compiled blocks or the plastic path, against pipe_copies_loss with buckets=1, fused or not). Timing
(pipe_timing5c, 384 × 6, batch 64 × 256, training steps only, on a GPU where plain training took 0.027 s and 4.33 GB):
0.030 s (1.11 times plain training) and 2.72 GB (each pass is half the batch, so the peak is lower than plain training
with the whole batch in one pass); with decay 0.030 s; centered 0.033 s. The copies form: 0.056 s and 5.19 GB.

**More results** (loss after = base + Δ_same, one window):

| run | seeds | base | Δ_same, 1 / 4 windows | loss after |
|---|---|---|---|---|
| one bucket (copies form) | 3 | 1.954 ± 0.010 | −0.102 ± 0.019 / −0.177 ± 0.043 | 1.852 |
| one bucket, centered plastic matrices (center2_all_pipe_halves_buckets1_file_mixG_s1) | 1 | 1.939 | −0.077 / −0.135 | 1.862 |
| one bucket, decay 0.75 | 1 | 1.946 | −0.082 / −0.141 | 1.864 |
| one bucket, decay 0.9 | 1 | 1.951 | −0.052 / −0.109 | 1.900 |
| pipeline, mixed reads, writers read an unrelated step, writers' loss × 4 | 1 | 1.983 | −0.062 / −0.092 | 1.921 |
| the same, × 16 | 1 | 2.032 | −0.045 / −0.066 | 1.988 |
| lookahead, cap 0.05, centered plastic matrices (center2_lookahead_cap0.05_file_mixG_s1) | 1 | 1.934 | −0.071 / −0.123 | 1.863 |

(One bucket per seed: 1.851, 1.841, about 1.865.) Decay beyond 0.5 hurts; no decay is best. Centering one bucket gives
a better base loss and a smaller Δ_same, about the same loss after, which fits the caveat below: part of one bucket's
Δ_same comes from the common part of the summed steps, and centering removes the mean part of every step. Weighting the writers' loss up also weights their plain training term, and
the base loss suffers far more than Δ_same gains. Centering helps the lookahead (1.863 against 1.875, one seed), mostly
through the base loss.

**Streaming evaluation** (stream_eval: 8 streams of 16 held-out files × 4 windows, a step after every window, every
window scored before its own step; the mean change over all windows and the loss after at the best multiple x of the
learned step sizes): one bucket seed 1 −0.100 at x = 1 (loss after 1.848; x = 2 diverges), seed 2 −0.120 at x = 1
(1.847); pipeline with mixed reads −0.091 (1.854); one bucket with decay 0.5 −0.089 (1.855); lookahead, centered
−0.076 at x = 2 (1.861); plain model with learned step sizes −0.031 (1.922). One bucket stays ahead over many files,
by less than in the one-step evaluation.

**Scan of one bucket in the cheap form** (`--objective bucket`, 24k steps, about 12 minutes of training each):

| run | seeds | base | Δ_same, 1 / 4 windows | loss after |
|---|---|---|---|---|
| one bucket (bucket_file_mixG) | 3 | 1.955 ± 0.010 | −0.103 ± 0.019 / −0.180 ± 0.041 | 1.852 |
| no groups of 1 (`--G_choices 2,4,8`, bucket_G248_file) | 2 | 1.963 ± 0.001 | −0.118 ± 0.007 / −0.202 ± 0.020 | 1.845 |
| a quarter of every group writes (`--pipe_write_frac 0.25`) | 1 | 1.943 | −0.098 / −0.153 | 1.845 |
| centered plastic matrices (`--center`) | 3 | 1.946 ± 0.012 | −0.081 ± 0.013 / −0.150 ± 0.037 | 1.865 |
| only the MLPs plastic | 1 | 1.946 | −0.079 / −0.132 | 1.867 |
| (the copies form, for comparison) | 3 | 1.954 ± 0.010 | −0.102 ± 0.019 / −0.177 ± 0.043 | 1.852 |
| two-pass `keys`, all 42 matrices, `--w_unrel` 1 / 4 / 16 | 1 | 1.955 / 1.950 / 1.948 | −0.080 / −0.074 / −0.052 | 1.875 / 1.877 / 1.896 |
| plain model, step sizes learned for all 42 matrices (etaonly_all_plain_s1) | 1 | 1.950 | −0.044 / −0.072 | 1.906 |

The cheap form gives what the copies form gives. Without groups of 1 (a quarter of the training steps, where nothing
is written and the next readers read nothing), Δ_same grows and the base loss gets worse. Fewer writers per group also
helps (one seed). Centering one bucket helps the base loss but costs more Δ_same than it gains. Plastic attention
matrices help (1.852 against 1.867 for the MLPs alone). A larger weight on the unrelated term of the two-pass objective
does not help: that term holds the plain language-model loss too (the loss on unrelated windows after the step), so
the weight also moves the balance between plain training and the in-batch terms, and it is not a clean test of the
damage weight. The fair plain baseline for all linear weights plastic is 1.906 (the earlier one, 1.915, had only the
top 3 MLPs plastic). Base-loss spread across seeds: plain training's final validation loss is 1.940, 1.940, 1.945 for
seeds 1 to 3; one bucket's 1.936, 1.957, 1.946; the pipeline with mixed reads 1.939, 1.944, 1.958. In-batch learning
makes the base loss less stable across seeds, and seed 2 is the worst for one bucket, centered or not.

More seeds (round 28): a quarter of every group writes, 3 seeds: base 1.959 ± 0.020, Δ_same −0.116 ± 0.019 / −0.194 ±
0.040, loss after 1.844 (against 1.852 for halves); no groups of 1 and a quarter writing, seed 1: base 1.968,
Δ_same −0.127 / −0.222, loss after 1.841. The base loss spreads more across seeds as the in-batch terms get stronger.
Only the step sizes of one bucket's seed-1 model retrained with the two-pass objective (1000 steps): 1.864 with
`--w_unrel 1`, 1.860 with 4, against 1.852 with its own: the step sizes that one bucket learns are already right for
single-file steps.

Streaming evaluation of the scan (loss after at the best multiple of the learned step sizes): one bucket, cheap form,
seed 1: 1.848; no groups of 1: 1.851 (seed 1), 1.848 (seed 2); a quarter writing (seed 1): 1.841; the plain model
with step sizes learned for all 42 matrices: 1.909. Over many files the worse base loss of the runs without groups of 1
cancels their larger Δ_same; a quarter writing is the best so far.

**A caveat about one bucket.** Seed 2 of one bucket has a worse base loss (1.965 against 1.945 for seed 1) and its steps
improve unrelated text (Δ_unrel −0.0009, −0.0017, −0.0028, −0.0030 at x = 0.25, 0.5, 1, 2), so the evaluation reads
Δ_same at a large step size. A likely cause: in training, a read sums the steps of all files of the previous batch
(8 to 32), whose common part is about a gradient step on that whole batch, which helps any text. The writers train w
at w and the readers at w − η A, so w can settle a little away from the best plain model, in the direction that the
common part of the steps corrects. The loss after a step is still better (1.841 for seed 2), but the base loss varies
more across seeds than for the other methods, and single-seed differences of 0.01 are within the noise.

**Removing the step's expected part** (`--step_mean β`, bucket_loss): the readers read A − m, with m a running mean of
the kept steps over training steps (weight β for the newest step; m is updated after the read, so a read never holds
its own step in m). The files' own parts of the steps average out in m over many training steps, while their common
part (about a gradient step on the training loss) stays, so m estimates the expected step over files. The readers then
get no free training step from the other files' steps and learn from the file-specific part only, the same idea as
centering the inputs, applied to the step. The test-time step stays the plain step; if the base loss is no longer
pulled away from the best plain model, m itself gets small, so the step trained on and the step at test time stay
close. Cost: one more copy of the plastic weights. check_step_mean (float64, all passed) against a reference through
explicit copies. Runs (round 30): β = 0.02, with and without groups of 1, seeds 1 and 2.

**A first sign: decay.** One bucket with decay 0.5 (all_pipe_halves_buckets1_decay0.5_file_mixG_s1: readers read the
summed steps of all writers of the previous training steps, decayed by 0.5 per step) gives base 1.944, Δ_same −0.088 /
−0.141, loss after 1.856: the best plain-step result at 384 so far (the pipeline with mixed reads: 1.878 ± 0.009 over 3
seeds). Its operating point is at x ≈ 1.3 (x = 0.25 / 0.5 / 1 / 2: −0.026 / 0.0000, −0.047 / 0.0002, −0.079 / 0.0006,
−0.107 / 0.0027): in training, a reader reads the steps of its own file plus those of about 60 other files (32 per
training step, decayed), so the damage weighs much more in training than with one mixed read, and the learned step
sizes land at the evaluation's operating point. Decay 0.75 and 0.9 are running (round 21).

**Runs** (round 19, round 20): two-pass `keys` with `--w_unrel 4` and `16`; the pipeline with mixed reads where the
writers also read an unrelated step (`--pipe_unrel 1`) with the writers' loss weighted 4 and 16 (`--pipe_w_write`; the
kept output gradients are divided by the weight, so the step itself is unweighted); only the step sizes retrained on the
finished pipeline model with `--w_unrel` 1, 4 and 16 (1000 steps); the lookahead with `--la_w_unrel` (the writers of
the lookahead read only other files' steps). Results below as they come.

### Idea 14: sparser hidden activations (ReGLU MLPs, `--relu`)

A plain SGD step on a plastic matrix moves the output for a later input u' by −η Σ_t d_t (u_t · u'), a linear attention
over the written tokens (keys u_t, values the output gradients d_t). The damage to unrelated text comes from
u_t · u' ≠ 0 between tokens of unrelated files. Sparse representations interfere less (French 1991, semi-distributed
representations against catastrophic forgetting; Lin et al. 2025, sparse memory finetuning: much less forgetting when
only a few memory slots are updated). A standard MLP with exact zeros is ReGLU, relu(a1) · a2 (Shazeer 2020, about as
good as SwiGLU for language modelling): the hidden activations z (the inputs of lin_3) are zero where a1 < 0, and so
are the output gradients of lin_1 there, so a step on one file moves fewer hidden units for other files. Option
`--relu` (all blocks plastic; model.block_plastic is the compiled block for centered or ReGLU plastic blocks).
check_bucket covers it (float64, all passed). Runs (round 27): one bucket with ReGLU (2 seeds); a plain ReGLU model
with step sizes learned afterwards, as its baseline; and the plain SwiGLU model with step sizes learned for all 42
matrices (the earlier plain baseline had only the top 3 MLPs plastic).

**Result: no.** One bucket with ReGLU: base 1.971 ± 0.025, Δ_same −0.105 ± 0.026 / −0.178 ± 0.062, loss after 1.866
(2 seeds), against 1.852 with SwiGLU (3 seeds). The plain ReGLU model with learned step sizes: base 1.964, Δ_same
−0.041, loss after 1.922, against 1.906 for SwiGLU. ReGLU costs base loss and does not raise Δ_same. Also worse than
the default one bucket: initial step size 1 instead of 0.1 (1.868, one seed) and only the MLPs plastic (1.869, two
seeds).

### Idea 15: step sizes per unit (`--unit_eta`)

The learned step size is one scalar per plastic matrix. Meta-SGD (Li et al. 2017) learns a step size per parameter;
the test-time step is then still SGD, with those learned rates. Factorized per output unit and per input unit, the
step of matrix m is η_m (a_m b_mᵀ) ⊙ S, with a_m and b_m positive (learned in log space, from 1) and fixed at test time.
That is a learned diagonal preconditioner on both sides of the step: the diagonal counterpart of the K-FAC step that
helped a lot at evaluation only (idea 8), but learned by in-batch learning and used the same way in training and at
test time. Gradients (first order, R the step as read): d loss / d log a_i = −η Σ_j R_ij g_ij, d loss / d log b_j =
−η Σ_i R_ij g_ij, from the same elementwise product as η's gradient. Extra parameters: in + out per plastic matrix.
objective.apply_step (the deployment step of every evaluation) applies the scales. check_unit_eta (float64, all
passed): bucket_loss with the scales (with and without step_mean) against a reference through explicit copies, and
apply_step against the explicit step. Runs: round 32, 3 seeds.

Result (one bucket, halves, 3 seeds): base 1.945 ± 0.007, Δ_same −0.105 ± 0.003 (1 window) / −0.168 ± 0.009 (4
windows), loss after 1.8405, against 1.852 for one bucket with one step size per matrix (base 1.955 ± 0.010, Δ_same
−0.103 ± 0.019). This is the best 3-seed loss after so far, and the seeds agree much more closely: the base loss
spread and the Δ_same spread both shrink. The base loss gains most (−0.010); Δ_same is about the same. Step time in
these runs 0.036 s against 0.031 s for one bucket: the per-matrix scaling and sums were ~450 small kernels per step.
With the helpers compiled (model.unit_read, model.unit_grads, compiled in compile_parts; check_unit_eta compares them
with the plain versions on the GPU), timing at 384 × 6, batch 64 × 256 (pipe_timing6.sh): plain 0.0252 s, 4.33 GB;
one bucket 0.0285 s (1.13×), 2.72 GB; one bucket with per-unit step sizes 0.0294 s (1.17×), 2.78 GB. The validation "cross" term in the training log does not apply the per-unit
scales, so it is not meaningful for these runs; the evaluation (apply_step) does apply them. Streaming evaluation
(8 streams × 16 files × 4 windows, loss after at the best multiple, x1 for both): 1.833 (seed 1) and 1.827 (seed 2),
against 1.848 for one bucket (seed 1), 1.841 with a quarter writing (seed 1) and 1.909 for the plain model with 42
learned step sizes.

What the per-unit step sizes learn (inbatch/unit_scale_stats.py, seed 1, second moments over 256 held-out windows):
the input-side scales b fall steeply with the input feature's second moment E[u_j²]. The least-squares slope of log b
against log E[u²] is −2.5 to −2.9 for the MLP input matrices (lin_1, lin_2) of blocks 1, 2 and 4, about −1 for most
value, lin_3 and the later blocks' matrices, and near 0 for query and key in the first blocks. log b spans up to ~8
(the smallest b ≈ e⁻⁶). So training learns to almost switch off the step on the few input features with very large
second moments (likely the outlier dimensions of the residual stream), a diagonal input whitening stronger than a
diagonal K-FAC step (slope −1). The output-side scales a spread less (std of log a 0.1 to 1.1) and follow the output
gradients' second moments more weakly (slopes 0 to −1, one −3.8).

Controls (round 34, seed 1): only the step sizes trained (1000 steps, lr 0.02) on the plain-trained model with the
bucket objective. One step size per matrix: loss after 1.910 (base 1.950, Δ_same −0.040), like the two-pass objective
(1.906). Per-unit step sizes: 1.925 (Δ_same −0.025), worse. So the per-unit rates do not help by themselves on a fixed
plain model; the gain (1.8405) comes from training the base weights together with them. (Caveat: lr 0.02 for 1000
steps may be too noisy for the 84 per-unit vectors.)

With a quarter of every group writing (round 33, 3 seeds): base 1.949 ± 0.004, Δ_same −0.118 ± 0.012 (1 window) /
−0.200 ± 0.041 (4 windows), loss after 1.8312, the best so far (per-unit step sizes with halves: 1.8405; a quarter
writing without them: 1.8438). Streaming evaluation (loss after at x1): 1.828, 1.828, 1.829 for the 3 seeds; per-unit
step sizes with halves: 1.833, 1.827, 1.853. Per-unit step sizes with groups of 2, 4, 8 instead of mixed group sizes
(round 35, 3 seeds): base 1.956 ± 0.003, Δ_same −0.110 ± 0.004, loss after 1.8465, worse than with mixed group sizes
(1.8405): the batches with groups of 1 (plain training, no step) help the base loss.

Test-time decay of the fast weights in the stream evaluation (`stream_eval.py --decays`): before every step,
W ← W₀ + λ(W − W₀), which makes each step one SGD step on the loss plus an L2 penalty toward the trained weights,
(1 − λ)/(2η)‖W − W₀‖² (the L2-SP regularizer of fine-tuning, Li, Grandvalet & Davoine 2018). It bounds the damage that
builds up over many steps. Stream loss after at the best multiple (x1 or x2):

| model | no decay | λ 0.95 | λ 0.9 | λ 0.8 | λ 0.6 |
|---|---|---|---|---|---|
| per-unit step sizes, a quarter writing (3 seeds) | 1.828 | 1.811 | 1.807 | 1.801 | 1.801 |
| one bucket (seed 1) | 1.848 | 1.817 | 1.810 | 1.807 | 1.810 |
| plain, 42 learned step sizes (seed 1) | 1.909 | 1.894 | 1.890 | 1.888 | 1.891 |

The decay helps every model, and the gap between in-batch learning and the plain model stays about 0.09.

Chains of 16 files (evaluate.py composition: 4 write windows per file, one step per file, one after another), mean
over 3 seeds, Δ on the read windows of the files 0 to 3 and 12 to 15 steps ago, and on unrelated text after all 16:

| model | multiplier | 0–3 steps ago | 12–15 steps ago | unrelated |
|---|---|---|---|---|
| one bucket, per-unit step sizes | x0.5 | −0.182 | −0.128 | +0.015 |
| one bucket, per-unit step sizes | x1 | −0.223 | −0.141 | +0.058 |
| one bucket | x0.5 | −0.163 | −0.118 | +0.005 |
| one bucket | x1 | −0.203 | −0.134 | +0.040 |
| plain, 42 learned step sizes (1 seed) | x1 | −0.097 | −0.064 | +0.030 |

Both in-batch models keep most of the gain on the earliest files, about twice the plain model's. The damage to
unrelated text builds up over the chain, more with the per-unit step sizes. This is a weak point to watch: the
single-step evaluation's damage limit (0.001) is for one file.

Would a plastic output layer help? (dynamic evaluation (Krause et al. 2018) updates the softmax layer too, which acts
like a cache model for a file's own tokens.) Probe before implementing it (inbatch/head_step_probe.py): at evaluation,
the usual step at multiples m of the learned step sizes plus a plain SGD step on lm_head from the same write window,
step size η_h, on 256 report files. For one bucket with per-unit step sizes, one bucket, and the plain model with 42
learned step sizes, the best Δ_same within Δ_unrel ≤ 0.001 is at η_h = 0 for every m (−0.104, −0.091, −0.042 at
m = 1): any output-layer step costs more on unrelated text than it gains on the same file. Not implemented.

Other results of this round: one writer in 8 windows (`--pipe_write_frac 0.125`), 3 seeds: loss after 1.870 (worse
than a quarter, 1.844, and halves, 1.852). Removing the expected step (`--step_mean 0.02`): 1.858 with mixed group
sizes (2 seeds, against 1.852) and 1.841 with groups of 2, 4, 8 (2 seeds, against 1.847): no clear effect.

Seed 2 base-loss bumps. All one-bucket seed-2 runs (copies form, two-pass form, centered, one writer in 8) have the
same short bumps of the base loss at steps ~22000, ~23250 and at the end (+0.01 to +0.025), and the last validation
lands on one (1.957 against 1.931 at step 23750). Plain training and the mixed-reads pipeline with the same seed do
not. A rerun with a per-step diagnostic (`--diag_from`, `--diag_to`) reproduces the numbers exactly and shows a drift
over 20 to 100 steps, not a single bad update: the update size and gradient norm stay normal while the plain
validation loss rises by ~0.001 per step. So certain stretches of seed 2's data order push the base weights in a
direction that hurts the plain loss, under the one-bucket objective. Not followed further.

### Idea 16: a learned input-side matrix of the step (`--input_metric`)

The per-unit step sizes are the diagonal of a learned preconditioner, and their input side learned something like a
whitening. The full version is a learned matrix on each side, as in meta-curvature (Park & Oliva 2019), which learns
Kronecker factors of the preconditioner by meta-learning. Both sides in full would add more parameters than the model
has, so only the input side, shared by the plastic matrices that read the same input: query, key and value read the
same normalized input, lin_1 and lin_2 read the same input, o reads the attention output. lin_3 (its input is the
1536 hidden units) keeps only its per-unit step sizes. So 3 matrices of 384 × 384 per block, 2.7M parameters in all
(the model has ~35M). The step of matrix m is ((a_m b_mᵀ) ⊙ S_m) M_g, M_g from the identity, learned by in-batch
learning and the same at test time. First-order gradients, with Ã the step after the per-unit scales and G the
readers' gradient at the moved weights: dL/dM_g = −Σ_m η_m Ã_mᵀ G_m over the matrices that share M_g; the per-unit
and η gradients are the ones without M with G replaced by G M_gᵀ (⟨Ã M, G⟩ = ⟨Ã, G Mᵀ⟩). check_unit_eta (float64,
858 checks): bucket_loss and apply_step with per-unit step sizes alone, the matrices alone, and both, against explicit
references; the compiled helpers against the plain ones. Runs: round 36 (with per-unit step sizes and a quarter
writing, 3 seeds). The matrix products run in float32 (under bf16 autocast they came out in bf16; the first
submission failed on the gradient's dtype).

Result (3 seeds): base 1.950 ± 0.007, Δ_same −0.115 ± 0.009, loss after 1.8343, against 1.8312 without the matrices:
no gain. Step time 0.0317 s (1.27 times plain, against 1.18 times without), peak memory 2.91 GB. The per-unit
diagonal already captures what a learned input-side preconditioner gives. Not used further.

## Results after the reboot (2026-12-10, ~14:40)

- 48k steps, top 3 MLPs: mixed reads 1.795 (base 1.870, Δ_same −0.076), two-pass `keys` 1.791 (1.873, −0.082),
  halves 1.819, plain with learned step sizes 1.844.
- All linear weights, 3 seeds of mixed reads: 1.878 (base 1.951 ± 0.009, Δ_same −0.073 ± 0.003); two-pass `keys`
  1.875 (one seed). With clean unrelated reads for the writers on top: 1.874 (one seed).

**Writers' loss weight 0.5** (all_pipe_halves_mix1_wwrite0.5_file_mixG_s1, all linear weights): base loss 1.971 (against
1.951 ± 0.009 for w = 1), Δ_same −0.078 / −0.120, loss after 1.893 against 1.878. Weighting the writers less costs
more base loss than it gains in Δ_same, so the w = 0.25 run was cancelled.

**Equal compute** (all linear weights): two-pass `keys` for 14k steps (all_keys_file_mixG_14k_s1, about the compute of
the pipeline at 48k steps) reaches a loss after of 1.929 (base 2.005, Δ_same −0.076), against 1.794 for the pipeline
with mixed reads at 48k steps (all_pipe_halves_mix1_file_mixG_48k_s1: base 1.873, Δ_same −0.079 / −0.121).
**Mixed reads, clean unrelated reads for the writers (p 0.9) and the writers' loss weight 0.5** (all linear): base
1.967, Δ_same −0.083 / −0.126, loss after 1.885 (against 1.878 without the last two).

**768 × 12, top 3 MLPs** (one seed each; loss after = base + Δ_same, one window): pipeline with mixed reads
(w768_pipe_halves_mix1_file_mixG_s1) 1.7135 (base 1.781, Δ_same −0.068 / −0.107); pipeline with clean unrelated reads
for the writers (p 0.5) 1.7195; two-pass `keys` 1.7212; pipeline 1.738. At 768 the pipeline with mixed reads is the
best of all, the reverse of 384 where two-pass is slightly ahead.

**Two-pass without the plain term, all linear weights** (all_keys_file_mixG_noplain_s1): base 1.955, Δ_same −0.089 /
−0.133, loss after 1.866, against 1.875 for two-pass `keys` and 1.878 for the pipeline with mixed reads (plain steps).
At 14k steps (all_keys_file_mixG_noplain_14k_s1): base 2.018, Δ_same −0.120 / −0.200, loss after 1.898.

## Pending at the login-node reboot (2026-12-10 ~14:40)

Slurm jobs still running or waiting for evaluation (results in `$SCRATCH/continual-context-learning/inbatch_runs`;
summarize with `$SCRATCH/continual-context-learning/tools/summ.sh <configs>`): all_pipe_halves_mix1_file_mixG_s3
(12175382), all_keys_file_mixG_noplain_s1 (12175383), all_pipe_halves_mix1_unrelclean0.5_file_mixG_s1 (12175384),
all_pipe_halves_mix1n3_file_mixG_s1 (12175385, ended), all_pipe_halves_mix1_file_mixG_48k_s1 (12175386),
pipe_halves_mix1_file_mixG_48k_s1 (12174827), w768_all_pipe_halves{,_mix1}_file_mixG_s1 (12175387, 12175388),
w768_all_keys_file_mixG_s1 (12175389), w768_pipe_halves_mix1_file_mixG_s1 (12173958, requeued for its evaluation),
w768_pipe_halves_unrelclean0.5_file_mixG_s1 (12174182), w768_keys_file_mixG_noplain_s1 (12174551),
all_keys_file_mixG{,_noplain}_14k_s1 (12176231, 12176232), all_pipe_halves_mix1_wwrite{0.5,0.25}_file_mixG_s1 and
all_pipe_halves_mix1_unrelclean0.9_wwrite0.5_file_mixG_s1 (12176434 to 12176436).

Next (the user, 2026-12-10): work breadth-first. Look for different approaches to IBL across training steps and in the
literature, instead of more ablations of the pipeline.
