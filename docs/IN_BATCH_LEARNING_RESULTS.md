# In-batch learning: results (2026-12-08/09)

How in-batch learning works is explained in [IN_BATCH_LEARNING.md](IN_BATCH_LEARNING.md). The original run plan and success criteria are in the handoff, [HANDOFF_IN_BATCH_LEARNING.md](HANDOFF_IN_BATCH_LEARNING.md). This file has the
results, and a log of every decision the handoff left open. Everything is 5000 steps unless it says otherwise. The numbers
are nats per character, on the held-out report files.

## Summary

**Training through the deployment update works, given enough training: at 20k steps, the handoff's own configuration
meets all four Phase 1 criteria. At the 5k steps of Phase 1, it doesn't.**

- **The baseline: one SGD step is already a decent learner, without any in-batch training.**
  - One step on the top 3 MLPs of a plain model, on 4 windows of a held-out file, lowers the loss on other windows of
    that file by 0.035 (4% of 0.87).
  - On the characters of rare identifiers from the write windows it lowers it by 0.35 (28% of 1.22).
  - It costs +0.002 on unrelated files.
  - This is M0, at a hand-tuned η ≈ 0.3–0.57. Every comparison is against it at a tuned η, at matched damage to
    unrelated text.
- **At 5k steps (Phase 1), the handoff's configuration mostly learns η.**
  - M1_file (G drawn from {1, 2, 4, 8}, keys gradients) learns η ≈ 0.4, close to M0's tuned η.
  - Under the handoff's selection rule it gets 1.08× M0's Δ_same, within the seed spread, at half M0's damage.
  - At matched damage it is 0–12% better for n_A ≤ 4.
  - Criterion 1 is not met.
- **At 20k steps (3 seeds), M1_file meets all four criteria.**
  - Under the handoff's rule it gets 1.47× M0's Δ_same (−0.041 ± 0.001 vs −0.028 ± 0.006) at half the damage.
  - At matched damage it is 1.19–1.30× M0 for n_A ≤ 4 and 1.62× at n_A = 16.
  - Its base loss is the same (0.763 vs 0.765), and the loss after an update is the best of all models (0.723 vs 0.734).
  - Plain training makes the model *less* plastic as it trains (M0's one-step gain shrinks from 5k to 20k). In-batch
    training keeps it plastic.
  - At 40k (1 seed) the lead holds at about 1.2× (1.27× under the handoff's rule) rather than growing: M0 stops losing
    plasticity after 20k.
- **A fixed group size of 8 plus exact meta-gradients (C_G8_exact) is better still, and works already at 5k.**
  - At matched damage it gets 1.26–1.53× M0 at 5k and 1.42–1.74× at 20k (3 seeds each, outside the seed spread), and
    1.2–1.3× on rare identifiers.
  - Under the handoff's rule: 1.43× at 5k, 1.69× at 20k.
  - Base loss is 1% worse, mostly from its 4-file batches.
  - The handoff's mixture of group sizes dilutes the signal: G = 1 steps carry none, and one η must serve steps of 1 to
    7 windows. Ablations: fixed G = 8 ≈ 16 > 4 > the mixture. Exact > keys ≈ first-order. Sum > mean normalization.
  - At 20k the mixture catches up most of the way: 1.30× (M1_file), 1.39× (fixed G = 8, keys), 1.48× (C). After an
    update M1_file is still the best model (0.723 vs 0.726 and 0.728), because the fixed-G batches cost base loss.
- **The gain comes from relatedness.** The same objectives on groups of windows from different files are no better than
  M0 (3 seeds each, at 5k and at 20k), and they learn a small η. The red flag "M1_random ≈ M1_file" is gone.
- **Mechanism, as far as the diagnostics show.**
  - Gradients of different files are orthogonal for every model (cosine ≈ 0.0001; the red flag is at 0.1).
  - At 5k, C_G8_exact aligns the gradients of windows of the same file 10% more than M0.
  - At 20k, M1_file has M0's alignment and M0's damage per step at a given η. Its gain on the file keeps growing with η
    where M0's overshoots.
- **Costs and limits.**
  - About 3.4–4.3× compute per step. At equal compute (C_G8_exact 5k ≈ M0 20k), plain training gives a far better
    model, even after the update (0.73 vs 0.84). In-batch training buys more learning per step, not a better model per
    FLOP.
  - A short in-batch phase (2k steps) on top of a plain 20k model barely helps (3–12%).
  - Damage to unrelated text accumulates linearly over sequential steps for every model (hole 2). The gains on earlier
    files do persist through 15 later steps, and the in-batch models keep their advantage (1.2–1.3× at a shared η).
  - The advantage is not largest on identifiers (relative 1.1–1.2× at 20k, vs 1.2–1.7× on all characters), although
    identifiers carry the largest absolute gains for every model.
  - Package transfer is tiny for every model.

## Code

```
scripts/make_pycode_files.py   the dataset with file boundaries (run with the lm_playground venv, which has the 20 packages)
inbatch/data.py                FileData (tokens, files, splits), GroupSampler (file / random / package groups)
inbatch/model.py               InBatchLM: the repo's LM, full attention, plastic MLPs written out (record U and outputs,
                               run with per-sequence or per-group weights), eta = exp(log_eta) per plastic matrix
inbatch/objective.py           inbatch_loss (pass 1, per-sequence gradients by einsum, leave-one-out and unrelated weights,
                               pass 2), consolidate (deployment), consolidate_autograd (the same with plain autograd)
inbatch/train.py               training loop (resume, wandb project continual-context-learning-inbatch, cosine, AdamW)
inbatch/evaluate.py            the deployment protocol (single step at every n_A and step size, composition)
inbatch/summarize.py           selection of the step size on the tune files, tables on the report files, matched-damage
                               frontier (python -m inbatch.summarize --eval eval2.json [--configs ...])
inbatch/plots.py               the figures below (matplotlib: run with ~/CODE/lm_playground/.venv/bin/python)
inbatch/grad_stats.py          gradient geometry of trained models (within-file / cross-file cosine, norms)
inbatch/runs.sh                the runs (names <config>_s<seed>)
inbatch/tests/check_exact.py   float64 exactness / gradient / leakage / sampler / deployment checks
inbatch/tests/run_tests.sh     the checks + a 30-step run of every configuration + resume, as one job
```

## Tests (Phase 0)

`python -m inbatch.tests.check_exact` (float64, vocabulary 11, T = 16, B = 6 in 2 groups of 3, embed 32, 2 layers, with 1
and with 2 plastic blocks): 128 checks, all pass. Log: [inbatch/tests/check_exact.log](../inbatch/tests/check_exact.log).

| check | what | worst error |
|---|---|---|
| exact forward (24) | cross and unrelated logits = a model built with `functional_call` at θ − η Σ_{j} ∇l_j (explicit per-sequence autograd), every grad_mode × norm | 3e-16 |
| gradient (4) | exact mode = autograd through the explicit construction (create_graph) | 2e-16 |
| gradient (8) | keys = the explicit construction with D frozen; first_order = with U and D frozen | 8e-17 |
| finite differences (8) | keys, first_order vs central differences of the frozen-value loss | 7e-8 (tol 1e-6) |
| leakage (48) | a target y_i changes its group-mates' cross logits, not its own, not other groups' cross logits, and only the unrelated logits of the one group it is paired with | 4e-16 |
| deployment (16) | `consolidate` on the group-mates = the cross logits; einsum path = plain autograd; two chained steps = autograd on a model copy | 4e-16 |
| sampler (20) | no overlapping windows, no held-out file, no window across a file boundary, group members from the right files (fake data and the real data, every G, file / random / package) | exact |

The size of the effects being checked (so the exactness is not vacuous): the step changes the cross logits by 0.07–0.18,
keys differs from exact by 0.015–0.047 and first_order from keys by 0.003–0.013.

A 30-step run of every configuration and a resume test (killed at step 450, resumed) also ran without error. The first
versions of two tests failed for test-only reasons (autograd called under `no_grad`); `plastic_grads` now turns gradients on
itself, so it can be called from evaluation code.

## How models are compared

Every model is evaluated the same way: one SGD step on its plastic matrices, at every step size of two grids:
- absolute η: 0.003, 0.01, 0.03, 0.1, 0.14, 0.2, 0.3, 0.4, 0.57, 0.8, 1;
- multiples of the trained η: 0.25 ... 4, in steps of √2.

The handoff's grids (factors of 2–3) were too coarse. They put M1 at ×0.5, far under its damage budget. All tables below
use the fine grids (`eval2.json`).

Two views:

1. **The handoff's rule (selection on the tune files).**
   - M0 picks the best absolute η by mean Δ_same over n_A = 1–8. Its Δ_unrel there is the damage budget.
   - The in-batch model picks the best multiplier within that budget.
   - The catch: one η must serve every n_A, but with sum normalization the step grows with n_A. M0's choice (0.57) is
     good for n_A ≤ 4 and overshoots at n_A = 8 and 16, where Δ_same turns positive.
2. **Matched damage (the frontier).** At every n_A: the best Δ_same (or Δ_ident) any step size of either grid reaches with
   Δ_unrel ≤ a level, interpolating linearly between grid points.
   - This compares how much a model learns from the file at equal harm to unrelated text, whatever its η.
   - It is descriptive: it is computed on the report files, in the same way for every model.

## Phase 1: the handoff's configuration (3 seeds each)

At the step size chosen by the handoff's rule (n_A = 4):

| config | seeds | base loss | setting | Δ_same | Δ_ident | Δ_pkg | Δ_unrel | s/step | GB |
|---|---|---|---|---|---|---|---|---|---|
| M0_plain | 3 | 0.8718 ± 0.0092 | abs0.57 | -0.0342 ± 0.0031 | -0.4616 ± 0.0054 | +0.0038 ± 0.0005 | +0.0077 ± 0.0003 | 0.063 | 10.4 |
| M0_plain_long (18k steps) | 1 | 0.7682 | abs0.8 | -0.0289 | -0.4087 | +0.0094 | +0.0040 | 0.061 | 10.4 |
| M1_file | 3 | 0.8676 ± 0.0051 | ×1 (η ≈ 0.29–0.44) | -0.0370 ± 0.0024 | -0.4185 ± 0.0197 | -0.0019 ± 0.0010 | +0.0037 ± 0.0002 | 0.214 | 11.1 |
| M1_random | 3 | 0.8581 ± 0.0045 | ×2.8 (trained η ≈ 0.10–0.20) | -0.0342 ± 0.0026 | -0.3975 ± 0.0110 | -0.0003 ± 0.0016 | +0.0041 ± 0.0001 | 0.214 | 11.1 |

The base loss on the rare identifier characters is 1.22 (M0) at n_A = 4, so Δ_ident = −0.46 is a 38% drop.

At matched damage (Δ_same, report files):

| config | n_A=1, Δ_unrel ≤ 0.001 | n_A=1, ≤ 0.002 | n_A=4, ≤ 0.001 | n_A=4, ≤ 0.002 | n_A=16, ≤ 0.002 | n_A=16, ≤ 0.005 |
|---|---|---|---|---|---|---|
| M0_plain | -0.0176 ± 0.0005 | -0.0199 ± 0.0008 | -0.0306 ± 0.0003 | -0.0348 ± 0.0008 | -0.0434 ± 0.0081 | -0.0476 ± 0.0113 |
| M0_plain_long | -0.0158 | -0.0162 | -0.0279 | -0.0296 | -0.0476 | -0.0490 |
| M1_file | -0.0196 ± 0.0011 | -0.0222 ± 0.0010 | -0.0314 ± 0.0011 | -0.0348 ± 0.0015 | -0.0533 ± 0.0083 | -0.0606 ± 0.0103 |
| M1_random | -0.0178 ± 0.0008 | -0.0202 ± 0.0008 | -0.0297 ± 0.0010 | -0.0334 ± 0.0016 | -0.0499 ± 0.0017 | -0.0554 ± 0.0022 |

and on rare identifiers (Δ_ident):

| config | n_A=1, ≤ 0.001 | n_A=1, ≤ 0.002 | n_A=4, ≤ 0.001 | n_A=4, ≤ 0.002 | n_A=16, ≤ 0.002 | n_A=16, ≤ 0.005 |
|---|---|---|---|---|---|---|
| M0_plain | -0.393 ± 0.017 | -0.471 ± 0.016 | -0.294 ± 0.009 | -0.346 ± 0.006 | -0.267 ± 0.002 | -0.324 ± 0.002 |
| M0_plain_long | -0.364 | -0.411 | -0.308 | -0.356 | -0.266 | -0.307 |
| M1_file | -0.435 ± 0.024 | -0.517 ± 0.020 | -0.312 ± 0.015 | -0.363 ± 0.016 | -0.281 ± 0.008 | -0.336 ± 0.011 |
| M1_random | -0.404 ± 0.023 | -0.482 ± 0.023 | -0.284 ± 0.015 | -0.337 ± 0.014 | -0.257 ± 0.004 | -0.311 ± 0.001 |

**Criteria (handoff section 8):**
1. **Not met.** M1_file's Δ_same is −0.037 ± 0.002 vs −0.034 ± 0.003 at the chosen settings: 1.08×, within the seed
   spread. At matched damage it is 1.00–1.12× for n_A ≤ 4 and 1.23× at n_A = 16.
2. **Met, but only weakly.**
   - M1_file beats M1_random by 0.001–0.003 on Δ_same and by 0.02–0.04 on identifiers at matched damage. The gap is
     about one seed spread.
   - M1_random ≈ M0 (red flag "M1_random ≈ M1_file": nearly).
3. **Met.** M1_file's Δ_unrel is +0.0037 vs +0.0077 at the chosen settings.
4. **Met.** Base loss 0.868 vs 0.872. M1_random is better (0.858): its batches mix 32 files at every G, where M0 and
   M1_file have 32/G files.

## Phase 2: ablations of M1_file (1 seed each)

| config | base loss | n_A=1, ≤ 0.002 | n_A=4, ≤ 0.001 | n_A=4, ≤ 0.002 | n_A=16, ≤ 0.002 | ident n_A=4, ≤ 0.002 | chosen: Δ_same / Δ_unrel | s/step |
|---|---|---|---|---|---|---|---|---|
| M0_plain (3 seeds) | 0.8718 | -0.0199 | -0.0306 | -0.0348 | -0.0434 | -0.346 | -0.0342 / +0.0077 | 0.063 |
| M1_file (3 seeds) | 0.8676 | -0.0222 | -0.0314 | -0.0348 | -0.0533 | -0.363 | -0.0370 / +0.0037 | 0.214 |
| A_fo (first-order) | 0.8657 | -0.0211 | -0.0302 | -0.0338 | -0.0463 | -0.345 | -0.0359 / +0.0040 | 0.201 |
| A_exact | 0.8716 | -0.0223 | -0.0329 | -0.0385 | -0.0611 | -0.366 | -0.0433 / +0.0043 | 0.256 |
| A_no_unrel | 0.8668 | -0.0241 | -0.0310 | -0.0362 | -0.0414 | -0.333 | -0.0408 / +0.0035 | 0.150 |
| A_fixedG8 | 0.8805 | -0.0261 | -0.0364 | -0.0412 | -0.0612 | -0.404 | -0.0467 / +0.0073 | 0.231 |
| A_mean | 0.8685 | -0.0199 | -0.0288 | -0.0327 | -0.0493 | -0.317 | -0.0359 / +0.0033 | 0.218 |
| A_all_blocks | 0.8717 | -0.0235 | -0.0324 | -0.0357 | -0.0536 | -0.363 | -0.0378 / +0.0037 | 0.263 |

The single-seed spread of M1_file is about ±0.001 on these cells.
- **First-order** (no gradient through U and D) is about M1_file: the keys gradient adds little.
- **Exact** adds 10% at n_A = 4 and 15% at n_A = 16.
- **Without the unrelated term**, the model learns larger, less selective updates.
  - At a fixed η it gains more on the file and does more damage: at η = 0.3 and n_A = 4, Δ_same is −0.044 vs −0.036
    and Δ_unrel is +0.008 vs +0.002.
  - At matched damage it is about M1_file. The unrelated term isn't what limits learning, but it does keep the trained η
    safe.
- **Mean normalization** is the worst.
- **All 6 blocks plastic** (18 matrices) is slightly better than 3 blocks at 23% more time and 1.8 GB more memory.
- **Fixed G = 8 is the clear winner.** It is the one change that moves the frontier everywhere (+19–41%).

## Follow-ups: group size, meta-weight, exact gradients

Not in the handoff. The aim: find out why fixed G = 8 helps, and confirm it.

| config | seeds | base loss | n_A=1, ≤ 0.002 | n_A=4, ≤ 0.001 | n_A=4, ≤ 0.002 | n_A=16, ≤ 0.002 | ident n_A=1, ≤ 0.002 | ident n_A=4, ≤ 0.002 | chosen: Δ_same / Δ_unrel |
|---|---|---|---|---|---|---|---|---|---|
| M0_plain | 3 | 0.8718 ± 0.0092 | -0.0199 ± 0.0008 | -0.0306 ± 0.0003 | -0.0348 ± 0.0008 | -0.0434 ± 0.0081 | -0.471 ± 0.016 | -0.346 ± 0.006 | -0.0342 / +0.0077 |
| M0_G8 (plain loss, G = 8 batches) | 1 | 0.8872 | -0.0204 | -0.0292 | -0.0321 | -0.0437 | -0.510 | -0.347 | -0.0210 / +0.0076 |
| A_fixedG4 | 1 | 0.8645 | -0.0236 | -0.0331 | -0.0383 | -0.0568 | -0.547 | -0.371 | -0.0438 / +0.0065 |
| A_fixedG8 | 3 | 0.8761 ± 0.0046 | -0.0252 ± 0.0009 | -0.0369 ± 0.0013 | -0.0415 ± 0.0013 | -0.0631 ± 0.0033 | -0.584 ± 0.039 | -0.406 ± 0.007 | -0.0467 / +0.0059 |
| A_fixedG16 | 1 | 0.8894 | -0.0242 | -0.0376 | -0.0417 | -0.0609 | -0.549 | -0.399 | -0.0463 / +0.0067 |
| B_wplain0.25 | 1 | 0.8704 | -0.0227 | -0.0341 | -0.0382 | -0.0532 | -0.505 | -0.358 | -0.0421 / +0.0040 |
| B_wplain0 | 1 | 0.8670 | -0.0238 | -0.0323 | -0.0359 | -0.0560 | -0.556 | -0.356 | -0.0388 / +0.0039 |
| **C_G8_exact** | 3 | 0.8806 ± 0.0035 | **-0.0271 ± 0.0006** | **-0.0382 ± 0.0014** | **-0.0439 ± 0.0015** | **-0.0666 ± 0.0036** | **-0.601 ± 0.037** | **-0.422 ± 0.004** | **-0.0488 ± 0.0019 / +0.0039** |
| C_G8_exact_random | 3 | 0.8564 ± 0.0031 | -0.0200 ± 0.0006 | -0.0294 ± 0.0035 | -0.0325 ± 0.0046 | -0.0416 ± 0.0023 | -0.453 ± 0.028 | -0.334 ± 0.014 | -0.0310 / +0.0070 |

- **Group size.**
  - A fixed group size beats the mixture {1, 2, 4, 8}.
  - Among fixed sizes, 8 ≈ 16 > 4 > the mixture. G = 16 is best at n_A = 16, which is the size it is trained at.
  - Under the mixture, a quarter of the batches (G = 1) carry no in-batch signal, and another quarter (G = 2) have a
    single mate. η is shared by updates that differ 7× in size.
- **Upweighting the in-batch terms** (w_plain 0.25 or 0) helps a little. So the problem with the mixture is not just
  the weight of the meta-signal.
- **The plain-loss control on the same batches (M0_G8)** sits on M0's frontier, with a worse base loss (0.887): 4 files
  per batch is less diverse data. The in-batch objective is what moves the frontier, not the batches.
- **C_G8_exact** (fixed G = 8 + exact meta-gradients) is the best: 1.26–1.53× M0's Δ_same at matched damage, and
  1.2–1.3× on rare identifiers, outside the seed spread everywhere.
  - Under the handoff's rule: 1.43× M0, with half M0's damage.
  - Base loss 0.881 (+1.0% vs M0, better than its batch-matched control M0_G8).
  - Package transfer is small for every model (0.004–0.005 at n_A = 4, 0.009–0.011 at n_A = 16); C_G8_exact is 30% ahead
    of M0.
- **The random-grouping control (C_G8_exact_random, 3 seeds) is no better than M0.**
  - It is the same objective, group size and meta-gradient, with the 8 windows of a group from 8 different files.
  - At n_A = 4 and Δ_unrel ≤ 0.002 it reaches −0.033 ± 0.005, vs M0's −0.035 ± 0.001 and C_G8_exact's −0.044 ± 0.002.
    On identifiers: −0.334 vs −0.346 and −0.422.
  - It learns a small η (0.08–0.19): steps on unrelated sequences don't help, so training shrinks them.
  - So the whole gain of C_G8_exact comes from training on related windows. Criterion 2 is clearly met for this config,
    and the red flag "M1_random ≈ M1_file" is gone.
  - Its base loss (0.856) is the best of all 5k runs: its batches mix 32 files instead of 4.

## A short in-batch phase on a plain model

Can plasticity be added cheaply at the end, instead of paying 4.3× per step all along? Starting from P3_M0_plain_20k
(base 0.762), 2000 more steps (lr 3e-4, warmup + cosine) on the G = 8 batches:

| run | base loss | n_A=1, ≤ 0.002 | n_A=4, ≤ 0.001 | n_A=4, ≤ 0.002 | n_A=16, ≤ 0.002 | ident n_A=1, ≤ 0.002 | ident n_A=4, ≤ 0.002 |
|---|---|---|---|---|---|---|---|
| P3_M0_plain_20k (start) | 0.7619 | -0.0166 | -0.0281 | -0.0301 | -0.0315 | -0.466 | -0.372 |
| + 2k steps plain loss (F_plain2k) | 0.7646 | -0.0174 | -0.0290 | -0.0313 | -0.0287 | -0.475 | -0.376 |
| + 2k steps C_G8_exact objective (F_C2k) | 0.7653 | -0.0182 | -0.0305 | -0.0323 | -0.0321 | -0.483 | -0.383 |

Over the plain control it gains only 3–12% (1 seed), far from the 1.26–1.53× of training with the objective from the
start. η barely moved (0.10 → 0.13 at lr 3e-4), but η doesn't matter at matched damage. In this form, plasticity has to
be learned during training, not added at the end. Longer or stronger phases were not tried.

## What changes inside the model

`inbatch/grad_stats.py` uses 16 batches of 8 groups of 4 windows from held-out files. Over all plastic matrices it
measures the cosine between per-sequence gradients of windows of the same file and of different files, the gradient
norm, and the first-order gain ⟨g_i, g_j⟩ (report files):

| model | cos, same file | cos, other file | ‖g‖ | ⟨g_i, g_j⟩ same file |
|---|---|---|---|---|
| M0_plain s1/s2/s3 | 0.058 / 0.060 / 0.057 | 0.0000 | 0.95 | 0.064 |
| M0_plain_long | 0.053 | 0.0000 | 0.83 | 0.048 |
| M1_file s1/s2/s3 | 0.057 / 0.061 / 0.060 | −0.0000 | 1.03 | 0.076 |
| M1_random s1/s2/s3 | 0.057 / 0.059 / 0.058 | 0.0000 | 0.98 | 0.066 |
| A_fixedG8 s1 | 0.061 | −0.0001 | 1.06 | 0.086 |
| A_exact s1 | 0.058 | −0.0000 | 1.03 | 0.074 |
| A_no_unrel s1 | 0.063 | 0.0000 | 1.14 | 0.098 |
| B_wplain0 s1 | 0.060 | −0.0001 | 1.06 | 0.089 |

- **Gradients of different files are orthogonal for every model.** There is no shared "always helpful" direction to
  exploit (the handoff's hole 5), and nowhere near the 0.1 red flag.
- **In-batch training barely changes the alignment of same-file gradients** (0.058 → 0.059–0.063). It scales the
  plastic gradients up (+7–20%). A uniform rescaling is the same as a different η, so it doesn't move the frontier. The
  frontier gains must come from how damage grows with the step, and from which directions are large, not from a global
  cosine.
- The better-trained M0_plain_long has smaller gradients and lower within-file alignment. Its base loss is much lower,
  so there is less left to learn from the file.

## Composition: chains of k files (report files)

Each file of a chain is consolidated with 4 write windows, one step after another at the current weights. The tables
give the change on each file's read windows by how many steps ago it was consolidated, and on unrelated windows. The
same 16 chains are used for every model; each "steps ago" position holds different files, so compare models within a
column, not positions within a row.

At a shared step size, η = 0.2 (k = 16):

| model | 0 steps ago | 1 | 2–3 | 4–7 | 8–15 | mean, k = 16 | mean, k = 4 | k = 1 | Δ_unrel after k = 1 / 4 / 16 |
|---|---|---|---|---|---|---|---|---|---|
| M0_plain (3) | -0.0196 | -0.0212 | -0.0163 | -0.0155 | -0.0230 | -0.0200 | -0.0236 | -0.0284 | +0.0009 / +0.0034 / +0.0091 |
| M0_plain_long (1) | -0.0169 | -0.0193 | -0.0149 | -0.0155 | -0.0189 | -0.0175 | -0.0177 | -0.0207 | +0.0000 / +0.0004 / +0.0016 |
| M1_file (3) | -0.0205 | -0.0222 | -0.0138 | -0.0146 | -0.0224 | -0.0193 | -0.0260 | -0.0224 | +0.0012 / +0.0045 / +0.0123 |
| A_fixedG8 (3) | -0.0236 | -0.0253 | -0.0204 | -0.0189 | -0.0270 | -0.0238 | -0.0293 | -0.0333 | +0.0012 / +0.0045 / +0.0123 |
| C_G8_exact (3) | -0.0244 | -0.0271 | -0.0213 | -0.0196 | -0.0289 | -0.0252 | -0.0315 | -0.0367 | +0.0011 / +0.0046 / +0.0128 |

- **Nothing collapses.** A file consolidated 8–15 steps ago keeps about as much of its gain as the last one. Each step
  is a small rank-limited change (update_rel_size ≈ 0.5–1% of ‖W‖), and the updates of different files are nearly
  orthogonal.
- **The damage to unrelated text grows about linearly in k** (+0.001 per step at η = 0.2). After 16 files it is +0.009
  (M0) to +0.013 (C_G8_exact), roughly the same as one step on 16 windows. This is the handoff's expected failure point
  (hole 2): nothing in training rehearses more than one step. To keep the damage of k steps within a budget, η has to
  shrink like 1/√k.
- **The compute-matched M0_plain_long takes 4–8× less damage per step** at the same η. Better training makes the model
  much more robust to weight edits.

## 20k steps

The handoff's Phase 3 pair, M0_plain vs M1_file, and the best config C_G8_exact, at 20k steps (~1.9 epochs, 3 seeds
each). Below, from 5k to 20k steps, matched damage (Δ_unrel ≤ 0.002), mean over 3 seeds:

| config | base loss 5k → 20k | Δ_same n_A=4, 5k → 20k | ratio to M0, 5k → 20k | Δ_same n_A=16, 5k → 20k | ratio to M0, 5k → 20k | trained η, 20k |
|---|---|---|---|---|---|---|
| M0_plain | 0.872 → 0.765 | -0.0348 → -0.0309 | 1 | -0.0434 → -0.0410 | 1 | (0.1, unused) |
| M1_file | 0.868 → 0.763 | -0.0348 → **-0.0401** | 1.00× → **1.30×** | -0.0533 → -0.0663 | 1.23× → 1.62× | 0.23–1.65 |
| C_G8_exact | 0.881 → 0.773 | -0.0439 → **-0.0458** | 1.26× → **1.48×** | -0.0666 → -0.0715 | 1.53× → 1.74× | 0.14–1.60 |

- **The lead grows with training.**
  - From 5k to 20k steps, M0's one-step gain *shrinks*: plain training makes the model less plastic.
  - The in-batch models' gains grow, and their trained η grows from ≈ 0.4 to ≈ 1.
  - The handoff's configuration M1_file, which was no better than M0 at 5k, is 1.3× M0 at 20k (outside the seed spread)
    with the same base loss.
  - The pattern matches V1's growing lead over the cheap variants: the advantage of training through the update shows
    up only with training time.
- **The training logs show the same thing.** Validation gain of the in-group step (seed 1):
  - M0 at its fixed η = 0.1: 0.036 at step 1750, then 0.006–0.009 from step 4000 to 20k.
  - M1_file at its learned η: 0.053 → 0.031.
- **After one update** (base + Δ_same at n_A = 4, Δ_unrel ≤ 0.002): M0 0.734, C_G8_exact 0.728, M1_file 0.723. At equal
  steps, M1_file is the best model once it has seen 4 windows of a file, at no cost to its base loss.
- **What changed inside M1_file at 20k** (seed 1, `grad_stats`): same within-file gradient cosine as M0 (0.052 vs
  0.054), same norm, and the same damage per step at a given η (+0.0038 vs +0.0042 at η = 0.8, n_A = 4). But its gain
  on the file keeps growing with η where M0's turns over (η = 0.8: −0.037 vs −0.029). It has learned not to overshoot
  on related text, so it can take a larger step.

### 20k steps, all seeds

Matched damage, report files (3 seeds each). The
last column is the loss after the update, base + Δ_same at n_A = 4, Δ_unrel ≤ 0.002:

| config, 20k | seeds | base loss | n_A=1, ≤ 0.002 | n_A=4, ≤ 0.001 | n_A=4, ≤ 0.002 | n_A=16, ≤ 0.002 | ident n_A=1, ≤ 0.002 | ident n_A=4, ≤ 0.002 | Δ_pkg n_A=4 | after the update |
|---|---|---|---|---|---|---|---|---|---|---|
| M0_plain | 3 | 0.7648 ± 0.0026 | -0.0178 ± 0.0010 | -0.0293 ± 0.0014 | -0.0309 ± 0.0023 | -0.0410 ± 0.0102 | -0.465 ± 0.014 | -0.376 ± 0.015 | -0.0018 | 0.7339 ± 0.0034 |
| **M1_file** | 3 | **0.7633 ± 0.0016** | -0.0212 ± 0.0017 | -0.0376 ± 0.0010 | **-0.0401 ± 0.0012** | -0.0663 ± 0.0034 | -0.503 ± 0.023 | -0.437 ± 0.020 | -0.0024 | **0.7232 ± 0.0012** |
| M1_random | 3 | 0.7634 ± 0.0034 | -0.0183 ± 0.0009 | -0.0304 ± 0.0023 | -0.0315 ± 0.0031 | -0.0466 ± 0.0020 | -0.470 ± 0.022 | -0.383 ± 0.017 | -0.0019 | 0.7319 ± 0.0003 |
| A_fixedG8 (keys) | 3 | 0.7693 ± 0.0020 | -0.0223 ± 0.0011 | -0.0395 ± 0.0019 | -0.0430 ± 0.0021 | -0.0710 ± 0.0025 | -0.523 ± 0.020 | -0.463 ± 0.019 | -0.0032 | 0.7262 ± 0.0011 |
| **C_G8_exact** | 3 | 0.7734 ± 0.0019 | **-0.0252 ± 0.0011** | **-0.0418 ± 0.0022** | **-0.0458 ± 0.0021** | **-0.0715 ± 0.0020** | **-0.563 ± 0.004** | **-0.464 ± 0.019** | -0.0039 | 0.7276 ± 0.0007 |
| C_G8_exact_random | 3 | 0.7634 ± 0.0043 | -0.0180 ± 0.0010 | -0.0310 ± 0.0013 | -0.0321 ± 0.0019 | -0.0461 ± 0.0047 | -0.479 ± 0.013 | -0.386 ± 0.005 | -0.0021 | 0.7313 ± 0.0061 |

At the step size chosen by the handoff's rule. The damage budget is P3_M0_plain_20k's Δ_unrel (+0.0043 to +0.0051 on
the tune files): `python -m inbatch.summarize --eval eval2.json --baseline P3_M0_plain_20k`.

| config, 20k | seeds | base loss | setting | Δ_same | Δ_ident | Δ_pkg | Δ_unrel | s/step | GB |
|---|---|---|---|---|---|---|---|---|---|
| M0_plain | 3 | 0.7648 ± 0.0026 | abs0.8 | -0.0278 ± 0.0057 | -0.4332 ± 0.0215 | +0.0062 ± 0.0038 | +0.0044 ± 0.0002 | 0.065 | 10.4 |
| **M1_file** | 3 | 0.7633 ± 0.0016 | ×1 (η 0.23–1.65) | **-0.0410 ± 0.0012** | -0.4518 ± 0.0214 | +0.0003 ± 0.0003 | +0.0023 ± 0.0001 | 0.215 | 11.1 |
| M1_random | 3 | 0.7634 ± 0.0034 | ×4 (trained η 0.07–0.27) | -0.0315 ± 0.0031 | -0.3803 ± 0.0150 | +0.0005 ± 0.0012 | +0.0018 ± 0.0003 | 0.224 | 11.1 |
| A_fixedG8 (keys) | 3 | 0.7693 ± 0.0020 | ×1 | -0.0430 ± 0.0020 | -0.4614 ± 0.0181 | -0.0018 ± 0.0013 | +0.0019 ± 0.0001 | 0.238 | 11.1 |
| **C_G8_exact** | 3 | 0.7734 ± 0.0019 | ×1 (η 0.14–1.60) | **-0.0471 ± 0.0013** | -0.4788 ± 0.0096 | -0.0028 ± 0.0008 | +0.0023 ± 0.0002 | 0.288 | 11.1 |
| C_G8_exact_random | 3 | 0.7634 ± 0.0043 | ×4 | -0.0312 ± 0.0010 | -0.3523 ± 0.0108 | -0.0011 ± 0.0002 | +0.0010 ± 0.0002 | 0.292 | 11.1 |

Composition at a shared step size (η = 0.4; 20k):

| config, 20k | 0 steps ago | 1 | 2–3 | 4–7 | 8–15 | mean, k = 16 | mean, k = 4 | k = 1 | Δ_unrel after k = 1 / 4 / 16 |
|---|---|---|---|---|---|---|---|---|---|
| M0_plain (3) | -0.0219 | -0.0181 | -0.0161 | -0.0170 | -0.0225 | -0.0200 | -0.0233 | -0.0268 | +0.0009 / +0.0029 / +0.0084 |
| M1_file (3) | -0.0247 | -0.0250 | -0.0208 | -0.0206 | -0.0262 | -0.0239 | -0.0278 | -0.0333 | +0.0007 / +0.0030 / +0.0083 |
| C_G8_exact (3) | -0.0270 | -0.0273 | -0.0235 | -0.0226 | -0.0285 | -0.0262 | -0.0311 | -0.0365 | +0.0008 / +0.0035 / +0.0088 |
| M1_random (3) | -0.0218 | -0.0171 | -0.0180 | -0.0162 | -0.0228 | -0.0202 | -0.0246 | -0.0295 | +0.0010 / +0.0034 / +0.0101 |
| A_fixedG8 (keys) (3) | -0.0261 | -0.0274 | -0.0227 | -0.0222 | -0.0285 | -0.0260 | -0.0296 | -0.0358 | +0.0006 / +0.0031 / +0.0084 |
| C_G8_exact_random (3) | -0.0227 | -0.0193 | -0.0177 | -0.0180 | -0.0233 | -0.0210 | -0.0249 | -0.0286 | +0.0008 / +0.0035 / +0.0097 |

![20k trade-off](figures/inbatch_20k_tradeoff.png)

![20k by n_A](figures/inbatch_20k_by_n.png)

For the 20k and 40k models the absolute grid goes up to η = 4 (the trade-off panels show Δ_unrel ≤ 0.03). The plain
models and the random controls had not reached the 0.002 damage level at n_A = 1 by η = 1; this changed only the
identifier column at n_A = 1 (M0: −0.438 → −0.465). The retention panel is at a shared η = 0.4.

**Which part of C matters at 20k.** In order:
- M1_file (G mixture, keys mode): 1.30× M0 at n_A = 4, no base-loss cost.
- A_fixedG8 (fixed G = 8, keys mode): 1.39×, base +0.6%.
- C_G8_exact (fixed G = 8, exact gradients): 1.48×, base +1.1%.

At 5k the fixed group size was the big step (1.00× → 1.19×). At 20k the mixture has caught up most of the way, and the
two changes add about equal parts. The 4-file batches' base-loss cost eats into the fixed-G variants. After one update,
M1_file is still the best model (0.723 vs 0.726 and 0.728).

**The handoff's criteria, at 20k steps, for M1_file (the handoff's own configuration):**
1. **Met.** Δ_same is −0.041 ± 0.001 vs −0.028 ± 0.006 at the chosen settings: 1.47×, outside the seed spread.
   - At matched damage: 1.19× at n_A = 1, 1.28–1.30× at n_A = 4, 1.62× at n_A = 16.
   - C_G8_exact: 1.69× at the chosen settings; 1.42×, 1.43–1.48× and 1.74× at matched damage.
2. **Met** (3 seeds each).
   - M1_file beats M1_random on Δ_same (−0.040 ± 0.001 vs −0.032 ± 0.003) and on identifiers (−0.437 vs −0.383).
   - C_G8_exact beats its random control by more (−0.046 vs −0.032; −0.464 vs −0.386).
   - Both random controls match M0 (−0.031) at the same base loss: steps on unrelated windows teach nothing.
3. **Met.** Δ_unrel is +0.0023 vs M0's +0.0044 at the chosen settings.
4. **Met.**
   - M1_file's base loss is 0.7633 ± 0.0016 vs 0.7648 ± 0.0026: no cost.
   - C_G8_exact is +1.1% (0.7734), mostly its 4-file batches.

**"Strong success" conditions:**
- **Partly.** The advantage is *not* largest on identifier characters. Relative to M0 it is smaller there: 1.08–1.16×
  for M1_file and 1.21–1.23× for C, vs 1.2–1.6× on all characters. Identifiers are where the absolute gains are largest
  (−0.44 to −0.56 nats), for every model, M0 included.
- **It holds at n_A = 16 and over k = 4 and 16 sequential steps:** 1.2× and 1.3× M0 at η = 0.4, with equal damage.
- **Package transfer** is better in relative terms (1.3–2.2×) but tiny in absolute terms (0.002–0.004 nats).

Red flags: none. Gains are not limited to the trained amount of data (they are largest at n_A = 16, more than the 7
mates seen in training). Damage is lower at the chosen settings. Cross-group cosine ≈ 0.0001. Base loss is the same.
M1_random < M1_file.

### 40k steps (1 seed)

Does the lead keep growing? The M0 / M1_file pair at 40k steps (~3.8 epochs, cosine schedule over 40k), against the
same seed at 5k and 20k. Matched damage, report files:

| run (seed 1) | base loss | n_A=1, ≤ 0.002 | n_A=4, ≤ 0.001 | n_A=4, ≤ 0.002 | n_A=16, ≤ 0.002 | ident n_A=1, ≤ 0.002 | ident n_A=4, ≤ 0.002 | after the update | trained η |
|---|---|---|---|---|---|---|---|---|---|
| M0_plain, 5k | 0.8703 | -0.0203 | -0.0309 | -0.0351 | -0.0370 | -0.473 | -0.344 | 0.8352 | (0.1, unused) |
| M1_file, 5k | 0.8665 | -0.0212 | -0.0315 | -0.0359 | -0.0593 | -0.494 | -0.346 | 0.8306 | 0.29–0.41 |
| M0_plain, 20k | 0.7619 | -0.0166 | -0.0281 | -0.0301 | -0.0315 | -0.466 | -0.372 | 0.7317 | (0.1, unused) |
| M1_file, 20k | 0.7624 | -0.0202 | -0.0365 | -0.0388 | -0.0687 | -0.483 | -0.414 | 0.7236 | 0.23–1.42 |
| M0_plain, 40k | 0.7326 | -0.0167 | -0.0312 | -0.0319 | -0.0510 | -0.454 | -0.423 | 0.7007 | (0.1, unused) |
| **M1_file, 40k** | **0.7322** | **-0.0202** | **-0.0364** | **-0.0387** | **-0.0618** | **-0.509** | -0.427 | **0.6935** | 0.14–2.07 |

M1_file / M0 (seed 1):

| | n_A = 1 | n_A = 4 | n_A = 16 | handoff's rule |
|---|---|---|---|---|
| 5k | 1.04× | 1.02× | 1.60× | 1.05× |
| 20k | 1.22× | 1.29× | 2.18× | 1.43× |
| 40k | 1.21× | 1.17–1.21× | 1.21× | 1.27× (−0.0385 vs −0.0303) |

- **The lead holds but doesn't keep growing.**
  - M1_file's one-step gain is the same at 40k as at 20k (−0.039 at n_A = 4).
  - M0 stops losing plasticity after 20k and recovers some at n_A = 16 (−0.032 → −0.051).
  - The ratio settles at about 1.2× for n_A ≤ 4, still with the same base loss, and M1_file is still the better model
    after an update (0.694 vs 0.701).
  - With one seed, 1.2× vs 1.3× is within the 20k seed spread.
- **At a shared η = 0.4, the better-trained plain model takes much less damage.**
  - After a chain of 16 files, Δ_unrel is +0.0011 for M0 40k, vs +0.0033 for M1_file 40k and +0.008 for both at 20k.
  - M1_file 40k gains 10% more along the chain (−0.0258 vs −0.0234, mean over k = 16).
  - So at 40k the in-batch model's extra one-step gain partly comes with extra damage per unit η; the matched-damage
    numbers above account for that.

![training length](figures/inbatch_length_by_n.png)

M0 and M1_file at 5k (3 seeds), 20k (3 seeds) and 40k (1 seed). The retention panel is at η = 0.4, which overshoots for
the 5k models.

## Figures

![trade-off](figures/inbatch_tradeoff.png)

Gain on the file (top: all characters; bottom: rare identifier characters) vs damage to unrelated text, along the
absolute step size grid (mean over seeds), n_A = 1, 4, 16. Lower and to the left is better.

![by n_A](figures/inbatch_by_n.png)

Left and middle: Δ_same and Δ_ident at matched damage (Δ_unrel ≤ 0.002) vs n_A. Right: chains of 16 files at a shared
η = 0.2, by how many steps ago each file was consolidated.

## What this means

**The handoff's bet works: training through the deployment update makes one SGD step a better learner. It takes longer
training than Phase 1's 5k steps, or a stronger signal (fixed large groups, exact meta-gradients) than the handoff's
default.**

1. **One plain SGD step on the top MLPs is already a real learner.**
   - M0, at a tuned η, takes about 4% off the loss on the rest of a file after seeing 4 windows of it, and 28–38% off
     the characters of rare identifiers it saw. Unrelated text pays 0.002–0.008.
   - This is dynamic evaluation in its simplest form ([Krause et al. 2018](https://arxiv.org/abs/1709.07432)). Any
     in-batch gain has to be measured against it at a tuned η, which is why the matched-damage frontier matters.
2. **At 5k steps, the handoff's mixture of group sizes learns little more than η.**
   - Its trained η lands where M0's tuned η is. The frontier moves by 0–12% (n_A ≤ 4).
   - The training signal is diluted: a quarter of the steps (G = 1) carry none, and one η serves updates 1 to 7 windows
     big.
   - With every step on 8-window groups, plus exact meta-gradients (the gradient through the values D as well), the
     frontier moves 1.26–1.53× at 5k steps.
3. **The gain needs related groups.** The same objective on groups of unrelated windows is no better than plain
   training, and it shrinks its η. What the model learns is specific to "a step on part of a file helps the rest of it",
   not a generic robustness to steps.
4. **The gain grows with training.**
   - Plain training makes the model less plastic over time. One step at a fixed η gains 5× less at 20k steps than at
     2k, and the tuned frontier shrinks from 5k to 20k.
   - In-batch training holds plasticity up while reaching the same base loss.
   - At 20k steps (3 seeds) the handoff's own M1_file is 1.19–1.30× M0 at n_A ≤ 4 and 1.62× at n_A = 16, and 1.47× under
     the handoff's rule.
   - The pattern matches V1's growing lead in the TTT-E2E work: training through the update is a slow signal, so
     5k-step comparisons understate it.
   - It doesn't keep growing past 20k: at 40k (1 seed) it is about 1.2× at n_A ≤ 4, with the same base loss, as M0
     stops losing plasticity. In this setup, in-batch training buys a lasting 1.2–1.3× more learning per step.
5. **How it works, as far as the diagnostics show.**
   - Gradients of different files are orthogonal for every model, so there is no shared "always good" direction being
     exploited.
   - At 5k, the best config also aligns the gradients of windows of the same file 10% more and scales them up.
   - At 20k, M1_file has the same alignment and damage per step as M0. Its gain on the file keeps growing with η where
     M0's turns over: it learned not to overshoot on related text.
6. **The costs.**
   - About 4× compute per step. At equal compute, plain training gives a much better model (0.762 vs 0.881), still
     better after the update. At equal steps, M1_file is the better model after an update (0.723 vs 0.734) at no cost to
     its base loss.
   - The (U, D) recording and the per-sequence weights cost +0.7 GB of peak memory (11.1 vs 10.4 GB).
   - A short in-batch phase at the end of plain training doesn't buy the plasticity (+3–12%).
   - Damage to unrelated text accumulates linearly over sequential steps for every model (5k, k = 16: +0.009 to +0.013
     at η = 0.2), because training never rehearses more than one step (hole 2). The gains on earlier files do persist,
     and the in-batch models keep their advantage along the chain.
   - Package transfer is tiny (about 10% of the same-file gain) for every model.

**What I'd do next:**
- More seeds at 40k, and C_G8_exact at 40k.
- Fixed group size with more files per batch (e.g. G = 8 over a batch of 64), to remove the base-loss cost of the
  4-file batches.
- Train with the deployment's sequence of steps, e.g. 2–4 chained group steps, so composition is rehearsed.
- A model large enough that the step is not competing with in-context attention over the same 256 characters.
- Check whether the benefit survives the RMS-normalized deployment rule that makes dynamic evaluation strong
  (Krause et al.), rather than plain SGD.

Related work: Fast Weight Layers ([Clark et al. 2022](https://arxiv.org/abs/2212.02475)) train an LM through
gradient-like updates expressed as linear attention. That is the same idea of shaping the model for its own update, with
the update inside the forward pass. CaMeLS ([Hu et al. 2023](https://arxiv.org/abs/2305.15076)) meta-learns per-token
weights for online fine-tuning on new documents, motivated by the low uptake of plain fine-tuning. It changes the loss
of the update, where this work changes the model.

## Decision log (what the handoff didn't specify)

**Data**
- The dataset has exactly the characters of pycode.txt (88,480,606): stripping non-ASCII per file instead of after joining
  changes nothing, and no two files became identical. 6078 files.
- Split by file with seed 0: 5956 train files, 61 tune, 61 report.
- "Package" = the file's directory (e.g. `torch/nn/modules`), as in the sampler spec ("files of the same package
  directory"). Only 12 tune and 17 report files share a directory with another file of their split.

**Sampler**
- `file`: the K files of a batch are drawn without replacement (so two groups never come from the same file and the
  unrelated term never pairs a group with its own file). The G windows are placed uniformly over all non-overlapping
  placements ("stars and bars": sorted uniform offsets in [0, L − G(T+1)] plus k(T+1)), so consecutive windows share no
  token.
- `random`: one window from each of K·G different files. The files are drawn from the same eligible set as `file` (room
  for G windows), proportional to length, so both arms see the same token distribution.
- Identical windows in a group (e.g. the same license header): the whole batch is redrawn.
- G is drawn from {1, 2, 4, 8} by the same seeded generator. M0 and M1_file with the same seed see exactly the same
  batches, and start from the same initialization.

**Objective**
- The derangement of the unrelated term is the cyclic shift π(k) = k − 1. The groups of a batch are in random order, so
  this is a random pairing.
- G = 1: the cross term is the plain loss (no group-mates, no update), and pass 2 is skipped. The unrelated term still
  applies (a step on one other sequence).
- The unrelated weights are shared by all G members of a group, so they are stored per group (K, out, in), not per
  sequence (`model.matmul` runs consecutive sequences with one weight set).
- η = exp(log_eta) has no weight decay (decay would pull it toward η = 1). The other parameters keep AdamW's default
  0.01, like `train.py`.
- M0 (plain loss) has the same log_eta parameter, frozen at η_init = 0.1. It is not used in training.

**Evaluation**
- The windows of a file are placed once: up to 16 write windows plus 4 read windows, non-overlapping. A file counts at
  every n_A it has room for, and its read windows are the same at every n_A.
- Package windows: 4 windows, drawn with replacement from the other held-out files (tune or report) of the same
  directory. Too few files share a directory within one split.
- Unrelated windows: 8 windows from files of the same split in other directories.
- Identifier characters: identifiers are found in the whole file (so a window edge doesn't cut one). An identifier is
  "in the write windows" if one of its occurrences lies entirely inside one, and rare if it occurs in fewer than 0.5% of
  the train files (< 30 of 5956). Δ_ident pools all such characters of all read windows, first characters included.
- Step size selection: one setting per model for all n_A, by the mean Δ_same over n_A ∈ {1, 2, 4, 8} on the tune
  files. M0 picks from the absolute grid. Its Δ_unrel there is the damage budget for the in-batch model of the same seed,
  which picks from the multipliers. The best setting without the budget is reported too.
- Composition: 16 chains of k files from the report split (4 write windows each), consolidated one after another at the
  current weights. The unrelated windows for it come from the tune split, so they are never consolidated.
- Validation during training: 8 fixed batches of 8 groups of 4 windows from the tune files. All three terms are logged,
  at the current η (M0: η_init).
- "Base loss" in the tables is the mean loss on the read windows of the report files with no update (the training logs'
  `val plain` is on fixed tune batches instead).

**Changes and additions to the protocol, made during the night**
- **Finer step-size grids.** The handoff's grids (multipliers 0.25, 0.5, 1, 2, 4; absolute 0.003 ... 1) were too
  coarse: the budget rule put M1 at ×0.5, far below its damage budget.
  - The grids are now steps of √2 around the optima: multipliers 0.25, 0.35, 0.5, 0.7, 1, 1.4, 2, 2.8, 4; absolute 0.003,
    0.01, 0.03, 0.1, 0.14, 0.2, 0.3, 0.4, 0.57, 0.8, 1. They contain the handoff's grids.
  - The first runs were re-evaluated with them into `eval2.json`: same checkpoints, same windows (seed 1234). Every
    number here is from `eval2.json`.
- **Composition chains** are now the same for every step size. The first version drew new chains for each setting,
  which added noise between settings.
- **The damage budget** comes from M0_plain of the same seed, not from M0_plain_long or M0_G8.
- **The matched-damage frontier** is an addition. It is descriptive, computed on the report files, and every model is
  treated the same way. It was added because the handoff's rule compares models at different damage levels: M0's
  choice, η = 0.57, has twice the damage of the in-batch models' choices.
- **Phase 3 deviation.** Phase 1 was not positive by the handoff's criterion 1. I ran the 20k-step pair (M0_plain,
  M1_file) anyway, because the effect might be slow to learn (V1's lead over the cheap variants grew with training). I
  also ran 20k steps of the best config. Package grouping was not run: file grouping only works at a fixed G.
- **Runs not in the handoff:**
  - fixed G = 4 and 16 (1 seed);
  - fixed G = 8 with seeds 2 and 3;
  - the plain loss on the G = 8 batches (M0_G8);
  - w_plain 0.25 and 0 (1 seed);
  - fixed G = 8 with exact meta-gradients (C_G8_exact, 3 seeds) and its random-grouping control (3 seeds);
  - at 20k: C_G8_exact and the random-grouping controls, then fixed G = 8 in keys mode; at 40k: the M0 / M1_file pair;
  - a 2k-step in-batch phase on top of the plain 20k model (`--init`), and its plain-loss control.
- **The 20k damage budget** comes from P3_M0_plain_20k (`summarize --baseline P3_M0_plain_20k`), not from the 5k M0.
- **Composition is compared at a shared absolute η** (0.2 at 5k, 0.4 at 20k), not at each model's chosen η. The chosen η
  differ (M0 0.57–0.8) and dominate the multi-step damage.
- **The absolute grid goes up to η = 4 for the 20k and 40k models** (re-evaluated at 05:40). The plain 20k models and the
  random controls had not reached the 0.002 damage level at n_A = 1 by η = 1. Shared settings reproduced the earlier
  evaluation to 3e-7. The old evaluations are kept as eval2_grid1.json.

## Runs

All at $SCRATCH/continual-context-learning/inbatch_runs/<name>-<job id>/ (config.json, model.pt, results.json, eval.json,
eval2.json, grad_stats.json), with logs in wandb project continual-context-learning-inbatch. The commands are in
[inbatch/runs.sh](../inbatch/runs.sh).
