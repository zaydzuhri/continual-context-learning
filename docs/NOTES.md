# Notes: what we know so far (from the lm_playground notebooks, 2026-12-04 to 2026-12-07)

This repo continues the work of `~/CODE/lm_playground` (the notebooks `transformer_playground.ipynb`,
`transformer_swa_playground.ipynb` and `ttt_e2e_playground.ipynb`), moved to `.py` files. Background is in
`HANDOFF.md` (TTT-E2E in the notebook) and `HANDOFF_ONE_STEP.md` (the cheaper outer loops tested here).

## The setup (the same for every run, "like for like")

| | |
|---|---|
| model | 6 blocks, embed 256, 4 heads, SwiGLU MLP with hidden_mult 4, RoPE, RMSNorm, 6,344,704 parameters |
| data | character level, seq_len 256, batch 32 (the most TTT-E2E fits on an RTX 8000), the last 1% of the text is validation |
| optimizer | AdamW lr 1e-3, betas (0.9, 0.95), weight decay 0.01, outer gradient clipped to norm 1 |
| schedule | 5000 steps, linear warmup over 10%, then cosine down to 1% of the lr |
| TTT | sliding window 32, mini-batch (chunk) b = 16 (16 inner steps per sequence), the MLPs of the last 3 blocks are the fast weights, inner SGD with lr 1, the inner gradient of each sequence clipped to norm 1 |

The TTT model has **one MLP per block** (TTT updates the block's own MLP), so it has exactly the parameters of the
baseline transformer and checkpoints load into each other. The paper adds a second, frozen MLP to the TTT blocks. The
earlier two-MLP results are in `results-2026-12-04.md` (from `ttt_e2e_playground_old.ipynb`).

Every run uses seed 69 for the initialization and the order of the training batches, and fixed validation batches.

## Stability (2026-12-04)

TTT-E2E at first blew up now and then during training. The cause: the meta-gradient through the 16 inner steps sometimes spikes
1000x or more, almost all of it in lm_head and the last MLP matrix of the TTT blocks. With no outer clipping and Adam's
beta2 = 0.999, one spike wrecks W_0. The fix is outer clip 1.0 and beta2 0.95, plus warmup and cosine, all three from the
official code. All three notebooks then got the same recipe.

The inner lr is near the edge: ttt_lr 2 diverges even with the fix, while 0.5 and 1 give the same loss. **Treat the
inner step size as the main stability knob.** The window stays at 32: the user doesn't want it made larger to fix things.

## Data

- **animesubs.txt** (40M chars): mostly short-range. The window barely matters (full 1.248 vs SWA-32 1.247 vs SWA-4 1.277).
  TTT's gain there comes from test-time adaptation, not from long context.
- **torchcode.txt** (dropped): about 21% of its validation split was the repetitive hipify mapping table, which inflated TTT's win.
- **pycode.txt** (88M chars, `scripts/make_pycode.py`):
  - the Python stdlib plus 20 packages of the lm_playground venv
  - generated, table-like and >100K files filtered out
  - files shuffled with seed 0, so validation is a random mix of 69 files
  - vocab 97 characters plus padding = 98
  - **the dataset for all the experiments here**
  - long-range: names defined far back get used again
- Read with `encoding='latin'`: every byte is one character, and the notebooks' "remove characters >= 0x3000" filter does nothing.

## Results so far

Notebooks, pycode, 5000 steps, the last validation estimate of training (10 random batches, so roughly ±0.01):

| run | checkpoint (`~/CODE/lm_playground/models/`) | train loss | val loss |
|---|---|---|---|
| REF: full attention | `TransformerLM.pt` | 0.815 | 0.883 |
| SWA-32 transformer | `SWATransformerLM.pt` | 0.889 | 0.997 |
| V1: TTT-E2E (one MLP) | `TTTE2ETransformerLM_1mlp.pt` | 0.832 | 0.899 |

TTT-E2E closes most of the SWA-32 to full-attention gap. V0 (TTT-naive, the paper's baseline for meta-learning) is the
SWA-32 checkpoint with test-time TTT. It and the others still have to be evaluated with `eval_checkpoint.py` on the 40 fixed
batches (see README), including the ttt_lr sweep and the loss per position.

Before the one-MLP change (two-MLP model, 1500 steps, pycode, 40 fixed batches): TTT 1.032 (1.239 with TTT off at test time),
full 1.065, SWA-32 1.201. TTT's loss per 16-token block falls from 1.57 to 0.90 along the sequence.

## The variants of the outer loop (HANDOFF_ONE_STEP.md)

| handoff | arch | training | step time / peak memory (batch 32, RTX 8000, tests/check_models.py) |
|---|---|---|---|
| REF / SWA | `transformer` (`--window_size 32`) | plain | 0.11 s / 1.6 GB (uncompiled; compiled in training) |
| V0 | `ttt_naive` | plain SWA, TTT only at test time | 0.06 s / 1.7 GB |
| V1 | `ttt_e2e` | backprop through all 16 inner steps | 0.69-0.85 s / 12.8 GB |
| V2 | `ttt_truncated` (`--meta_steps 1`) | first-order: inner steps are constants for the outer gradient | 0.51-0.65 s / 7.5 GB |
| V5 | `ttt_truncated --meta_steps 4` | exact within blocks of 4 steps | 0.65-0.79 s / 12.0 GB |
| C2 | `ttt_truncated_other_seq` | V2, scored with another sequence's TTT weights | 0.66-0.83 s / 12.3 GB |
| V4 | `ttt_one_step` | chunk t scored with W_0 - step(chunk t-3), all chunks at once, first-order | **0.11 s / 2.8 GB** |
| V3 | `ttt_one_step --exact` | V4 with the gradient through the step | **0.21 s / 4.9 GB** |
| C4 | `ttt_one_step_other_seq` | V4 with the step from another sequence | 0.11 s / 2.8 GB |

(the ranges are two different nodes of the same GPU type: the sequential variants are launch-bound, so they depend on the CPU)

These implementation decisions differ from the handoff text or go beyond it:
- **V2** keeps the outer-gradient graph through the attention kv cache across chunks. Only the dependence of the
  updates on W_0 is cut (straight-through, `w0 + (w - w0).detach()`). The handoff's per-chunk backward code would also cut
  the attention gradients to earlier chunks.
- The handoff's V2 sanity identity (φ_grad = (φ − W_T)/(αT)) doesn't hold here. The inner gradient is clipped, and the
  scored loss reaches W through the K/V of earlier chunks too.
- **V3/V4**:
  - The inner gradients of all chunks come from one pass. In that pass every chunk has its own copy of W_0 and sees the
    other chunks' keys and values from a separate pass at W_0. So, like the kv cache in the sequential loop, a chunk's
    gradient doesn't flow into the other chunks' copies.
  - The repo version reuses that pass's activations below the TTT blocks: they don't depend on W, so the values and
    gradients are the same. `tests/check_variants.py` checks this.
- **V4's source chunk** is s = t − ⌈window/b⌉ − 1 = t − 3, the most recent chunk the attention of t can't see directly.
  Through 6 stacked SWA-32 layers the receptive field is about 186 tokens, so chunk t can still see s indirectly.
- **One-step keeps its steps low-rank (exact, not an approximation).** The TTT gradient of a chunk's loss for an MLP
  matrix is a sum over its b = 16 tokens of outer products, G = D^T X. So the scored chunk computes
  x W_0^T - lr (x X^T) D through (b, b) matrices, like the dual form of TTT-Linear, instead of building
  W_0 - lr G for each of the 512 chunks.
  - The first version did build the per-chunk copies: 0.71 s / 16 GB for V4 and 1.14 s / 24 GB for V3, no cheaper than V1.
  - The low-rank version equals it to 1e-14 in loss and gradients (float64, V3, V4 and C4).
  - The copy version is kept as the reference in `tests/reference/one_step_copies.py`.
- **Short horizon:** one-step training never sees the effect of 16 accumulated updates. Watch the ttt_lr sweep at test time.
- **Recall probe** (all evaluations): sequences [A, F, A] of 64 + 128 + 64 validation tokens. The second A is 192 tokens
  after the first, past the reach of 6 stacked SWA-32 layers (186 tokens), so only TTT or full attention can lower its loss.
  The probe reports the loss on A the first time, the second time, and the difference (`recall_gain`).

Float64 checks of the repo (`tests/check_variants.py`, `tests/check_models.py`, all passing on 2026-12-07):
- `ttt_e2e` vs the notebook's code: loss and gradients equal, generation identical. On the trained checkpoints the
  repo and the notebooks give the same loss and greedy generation (TTT-E2E, full, SWA-32).
- Truncated with k ≥ n equals TTT-E2E, k = 1 equals a constant-update forward, and C2 equals scoring with the next
  sequence's weights.
- One-step: per-chunk gradients equal the sequential ones, the low-rank version equals the copies, and V3's gradient
  equals finite differences.
- The float64 checks need RoPE angles in float64. Rounded to float32 (as in the notebooks and in training), the angle of
  p − q isn't exactly angle(p) − angle(q). So a kv cache that starts at another position changes the results at about
  1e-7, which is harmless in training but shows up in float64.

The old float64 checks of the variants (before the repo) all passed:
- truncated with k = n equals V1
- k = 1 equals a constant-update forward
- per-chunk gradients equal the sequential ones
- V3's gradient equals finite differences, with convergence 3.8e-3 → 7.9e-9 as eps shrinks

`tests/check_variants.py` ports these checks to the repo classes and adds independent ones for C2 and C4.

V6 (`ttt_parallel`), V7 (`ttt_picard`) and V8 (`ttt_parallel_mixed`) came later, on 2026-12-07 night; their checks are in
the same file:
- V6 equals the loss from the sequential inner gradients at W_0, and its exact gradient equals finite differences.
- V7 with K = 0, 1 and n − 1 equals V0, V6, and V2 (first-order) or V1 (exact), in loss and gradients.
- V8 with 0 and n − 1 exact steps equals V6 first-order and exact.

**The variants were trained to the end on 2026-12-07/08; see [RESULTS.md](RESULTS.md).** In short:
- V6 recovers ~94% of TTT-E2E's gain at 1/6 (seq_len 256) to 1/8 (512) of the step time, and beats its control.
- V8 (V6 with the gradient exact through the 2 most recent steps) keeps that and recovers 80% of V1's recall gain.
- 2026-12-08: V10 (`ttt_parallel_keys`, V6 exact through the keys of the steps only, no gradients of gradients) gets V8's
  recall (R 0.81) at 0.17 s/step. Its check: the gradient equals finite differences of the loss with the values D frozen.
- 2026-12-08: models trained at 256 beat models trained at 1024 when tested at 1024 (test lr ×0.5). V6 `--exact` is the
  best model at 256 when tested with the parallel rule it was trained on (`eval_checkpoint.py --test_rule parallel`).
- 2026-12-08: V9 (`ttt_picard_mixed`) and V7 `--exact` go NaN within 50 steps.
- 2026-12-08: on animesubs (subtitles) the same picture: V6 and V10 match V1 on loss, V10 recalls better than V6, the
  control gets nothing. With the copy 896 tokens later (`--recall_gap 896 --seq_len 1024`), V10 recalls at least as well
  as V1.
- Exact gradients through the whole parallel proxy hurt: the model games it.

## Cluster lessons (2026-12-07)

- **Script names:** never name a script after a stdlib module. A `queue.py` next to the training script shadowed `queue`,
  which torch imports. It fork-bombed the interactive job twice.
- **No compute on the login node**, not even short CPU tests. Everything goes through sbatch (`scripts/job.sh`), one
  GPU per run.
- **Storage:** keep files on `$SCRATCH`, not node-local `/tmp`.
- **Killing processes:** kill by explicit PID. `pgrep -f` matches its own shell.
- **Code snapshots:** submit through `scripts/submit.sh`, which runs every job from a frozen copy of the code. A test job
  that ran from the live repo broke when `run_tests.sh` was edited mid-run (bash reads scripts as it goes).
- **GPU types:** `--gres=gpu:1` is fine (true fp32 everywhere), but not V100: the cu130 torch build has no Volta kernels.
  `scripts/job.sh` has `--constraint=turing|ampere|lovelace|hopper`.
- **Partitions:** `unkillable` (1 GPU) > `main` (2 GPUs) > `long` in priority. Put the most urgent 1–3 jobs there.
