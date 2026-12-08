# Results: cheaper outer loops for TTT-E2E (2026-12-07, updated 2026-12-08)

The question (docs/HANDOFF_ONE_STEP.md): how much of TTT-E2E's gain survives if its outer loop is made cheaper? Every
model below is the same model at test time, with the same test-time TTT; only the training objective differs. The math
of every variant is in [THEORY.md](THEORY.md).

**Setup.**
- pycode, character level, seq_len 256, batch 32, 5000 steps, the notebooks' optimizer.
- Same init, seed and data order for every run.
- Sliding window 32, 16 chunks of 16 tokens, the MLPs of the last 3 blocks are the fast weights, inner lr 1.
- Evaluation: 40 fixed validation batches with test-time TTT. The recall probe uses 10 batches of [A, F, A] sequences.
- One seed per run (seed 69). V0, V1, V6, V10 and the references also have a second seed (section "Second seed").

**The two numbers used everywhere** (THEORY.md section 6):
- **F**, the fraction of TTT-E2E's loss gain recovered:
  $F = (L_{V0} - L) / (L_{V0} - L_{V1})$, with $L$ the mean loss over the last quarter of the positions. $F = 1$ is as good
  as TTT-E2E (V1). $F = 0$ is no better than V0, the same model trained without the inner loop and given the same
  test-time TTT. **F** is at the trained test-time lr; **F best** puts every model, V0 and V1 included, at its best test
  lr.
- **R**, the same for recall: $R = (r_{V0} - r) / (r_{V0} - r_{V1})$, with $r$ the loss on the second copy of a passage
  that is repeated beyond the attention's reach (so only the TTT memory can help). **R best**: every model at the test
  lr where it recalls best.

## Headline

**Trained 4× longer, V1 pulls away from the cheap variants** (20k steps, ~1.9 epochs; section "20k steps"). Everything
else in this headline is from 5000-step runs (0.47 epochs).
- V6: F 0.94 → 0.87, F best 0.84 → 0.65, R 0.60 → 0.47.
- V10: F 0.93 → 0.86, F best 0.81 → 0.65, R 0.81 → 0.73.
- V1 gets 0.708 on the last quarter, within 0.015 of full attention (0.693). V6 and V10 get 0.725, and 25k steps of V6
  still only reach 0.715.
- They stay far cheaper: V1's 20k steps took 5 h on an RTX 8000, V6's take ~40 min.

**At 5000 steps the handoff's goal is met by V6 (`ttt_parallel`).** V6 is parallel over all the chunks and first-order: chunk $t$ is
scored with $\phi$ minus the sum of the steps of all earlier chunks, every step taken at $\phi$.
- **F = 0.94** of TTT-E2E's gain on the last quarter of the positions. With every model at its best test-time lr, 0.84.
- Its control C6 gets F best = 0.04.
- **0.12 s and 2.8 GB per step**, against **0.71 s and 12.8 GB** for TTT-E2E (RTX 8000): 6× faster, 4.6× less memory.
- Its validation curve (real test-time TTT) tracks TTT-E2E's at every step.
- **It holds at seq_len 512** (32 chunks): F = 0.94 again, and the speedup grows to 8×. At 1024, V1 is 11× slower.
- **At equal wall-clock it wins outright.** In V1's ~1 h, V6 trains 25k steps and reaches 0.715 last-quarter loss,
  against V1's 0.805 and V0's 0.738 (V0 with 50k steps, at its best test lr).

**V10 (`ttt_parallel_keys`) adds recall for almost nothing.** It is V6 with the outer gradient exact through the *keys*
of the steps (the inputs of the fast matrices), not their values (the gradients). It needs no gradient of a gradient.
- **F = 0.93, and 81% of V1's recall improvement** (R), against 60% for V6. That is V8's recall at 0.17 s per step.
  On a second seed: F 0.93, R 0.94 (V6: 0.95 and 0.61). It is 0.002–0.004 behind V6 on the loss on both seeds.
- Its control C10: F best 0.03, and it recalls worse than V0.
- **With the copy 896 tokens later** (56 TTT steps, seq_len 1024), V10 recalls at least as well as V1 (0.596 vs 0.620
  on the second copy; V6 0.631, V0 0.683).
- **Why it works** (THEORY.md section 7):
  - First-order training keeps the "read" half of MAML's cross term and drops the "write" half.
  - To leading order in the step size the two halves agree (Nichol et al.'s exchangeability argument), which is why
    first-order is fine for the loss.
  - We measured them on the recall probe too, and they agree there as well. So the recall gap lives beyond that
    expansion: the clipped steps are not small.
  - In the dual form a step is linear attention with keys = activations and values = gradients. V10 keeps the write
    term's key part exactly, at the real step size. That part decides *where* a memory is stored, and it is enough.

**V8 (`ttt_parallel_mixed --meta_steps 2`) gives the same with exact gradients.** It is V6 with the outer gradient exact
(keys and values) through the 2 most recent steps before each chunk.
- **F 0.94 (0.85 best), R 0.80.** 0.23 s and 4.9 GB per step. Its control C8: F best −0.02.
- The number of exact steps has a sweet spot:

  | exact steps m | 0 (V6) | 1 | 2 | 4 | 15 (V6 exact) |
  |---|---|---|---|---|---|
  | F | 0.94 | 0.91 | 0.94 | 0.78 | 0.19 |
  | R (recall) | 0.60 | 0.72 | 0.80 | 0.82 | 0.41 |

  More exact steps help recall, until the model starts to game the proxy and the loss falls apart. V10 suggests the
  gaming comes through the values: exact through the keys of *all* the steps doesn't game.

**Closest to TTT-E2E: a cheap variant, then V1 for the last 1000 steps.** TNT (Li et al. 2025) uses the same recipe for
Titans.
- V8 then V1 (H8_1000): F 0.99 (0.96 best), R 0.84, 0.32 s per step on average.
- V10 then V1 (H10_1000): F 0.96 (0.90 best), **R 0.97**: V1's recall (0.494 vs 0.490), at 0.28 s per step on
  average.

**Train short, test long.** The models trained at seq_len 256 work at longer lengths with a smaller test-time lr: ×0.7
at 512, ×0.5 at 1024 and 2048 (≈ $\sqrt{16/n}$ for $n$ chunks, up to 1024). They are *better* there than the same models
trained at 512 or 1024 with the same tokens (V6 at 1024: 0.727 vs 0.748), and V1 trained at 256 matches V1 trained at
1024 for 3.6 h (0.7187 vs 0.7180). The cheap ones keep their share at 2048 (F
best: V6 0.86, V10 0.91). V6 trained 25k steps at 256 gets 0.646 at 1024, against 0.719 for V1.

**Outside the handoff's scope: the parallel rule at test time too.** V6 `--exact` collapses with the sequential test
rule (F 0.19). Tested with the rule it was trained on (every step at $\phi$, the fast weight layers of Clark et al. 2022),
it is the best model at 256:
- **0.777 last quarter vs 0.805 for V1** (and 0.783 for full attention), and recall 0.504 vs 0.490. Its control gets
  0.929.
- At equal wall-clock it ties V6 instead (0.713 at 12.5k steps vs V6's 0.715 at 25k).
- It does not extrapolate to 1024 (0.762 there at its best lr, behind every sequential model). Trained at 1024 it gets
  0.736, still behind the sequential models trained at 256 (0.719–0.727).

**On another dataset** (animesubs, subtitles) the picture is the same. V6 and V10 match V1 on the loss (F 1.00 and 1.03),
and V10 gets 84% of V1's best recall gain against 62% for V6. The control gets nothing.

**How much to trust R.** V0, V1, V6 and V10 have a second seed (section "Second seed"). Between seeds the loss moves by
at most 0.003, and R by up to 0.13 (V10: 0.81 and 0.94). Models trained on nearly the same objective (V2, V6, V7 K=2,
V7 K=4) spread by 0.015 in the recall loss, which is ±0.15 in R. So single R differences below ~0.15 are noise (V10 vs
V8, H10 vs H8), except where both seeds agree (V10 vs V6). What holds is the grouping. Every model with some exact write signal (V10, V8, H8, H10, V1) recalls at 0.49–0.51, and
every purely first-order one (V2, V6, V7) at 0.53–0.55.

**What the variants show:**
- **First-order costs little on loss.** V2 (sequential, first-order) gets F = 0.94, like V6. V5 (exact within 4 steps)
  gets 0.98.
- **The parallel proxy costs nothing.** V6 = V2 = V7 (Picard K=2, 4) within noise. Every first-order model learns a
  regime where its inner steps barely interact, so the "all steps at $\phi$" proxy becomes nearly exact (diagnostics).
- **The inner loop is normalized gradient descent.** The step is clipped on 90–98% of the chunks (gradient norm ≈ 2),
  which scales the dropped second-order terms by $1/\|g\|$.
- **Many accumulated steps matter more than exactness.** V6 (F 0.94) ≫ V4 (one step, F 0.53) ≈ V3 (one exact step).
- **Exact gradients through the values of many parallel steps don't transfer to the sequential rule.** V6 `--exact`
  reaches F = 0.19 with it, though it is a good learner for the parallel rule. V7 K=4 `--exact` and V9 went to NaN.
- **Recall needs the write term at the real step size, and its key part is enough.** V10, V8, V3, V5 and the
  V1-finished hybrids recall better than the purely first-order V2, V6 and V7 at the same loss. To leading order in the
  step size the dropped term matches the kept one even on the recall probe, so what matters is beyond that order.
- **The controls only learn robustness to updates.** At their best test lr their gain over V0 is gone (F best ≈ 0).

## Which to use

| goal | train with | cost per step (RTX 8000) | what you get |
|---|---|---|---|
| cheapest | V6: `--arch ttt_parallel` | 0.12 s, 2.8 GB | 94% of TTT-E2E's loss gain, 60% of its recall gain |
| **loss and recall, cheap** | **V10: `--arch ttt_parallel_keys`** | **0.17 s, 3.8 GB** | 93% of the loss gain, 81% of the recall gain |
| loss and recall | V8: `--arch ttt_parallel_mixed --meta_steps 2` | 0.23 s, 4.9 GB | 94% of the loss gain, 80% of the recall gain |
| closest to TTT-E2E, loss | V8 + `--finish_arch ttt_e2e --finish_steps 1000` (H8_1000) | 0.32 s avg (V8 for 80% of the steps, V1 for 20%) | 99% of the loss gain (96% at the best lr), 84% of the recall gain |
| closest to TTT-E2E, recall | V10 + `--finish_arch ttt_e2e --finish_steps 1000` (H10_1000) | 0.28 s avg | 96% of the loss gain (90% at the best lr), 97% of the recall gain |
| long contexts | any of the above at seq_len 256, tested at the long length with test lr ×0.7 (2× longer) or ×0.5 (4–8×) | as at 256 | better than training at the long length |
| reference | V1: `--arch ttt_e2e` | 0.71 s, 12.8 GB | |

The shares in this table are from 5000-step runs. At 20k steps V6 and V10 keep 87% and 86% of the loss gain at the
trained lr (65% at the best lr), and 47% and 73% of the recall gain.

Don't use: V6 `--exact` with the sequential test rule (it learns the parallel rule instead), V8 with more than ~2 exact
steps (it starts to game the proxy), V7 Picard (no better than V6 at this length, and more expensive), V9 (NaN),
one-step V3/V4 (they miss the accumulation of many steps).

## Main table

- **F** is at the training test-time lr (×1). **F best** puts every model at the best test-time lr of its sweep (×0,
  ×0.5, ×1, ×2). V0 is much better at ×0.5 (0.859 vs 0.953), and so are all the controls.
- **Recall** is the loss on the passage the first time → the second time (lower is better). **R** is the recall
  analogue of F: $(r_{V0} - r)/(r_{V0} - r_{V1})$ on the second-time loss.
- **TTT off** is the last-quarter loss with test-time lr 0.
- **s/step** is the mean training step on whatever GPU the job got. THEORY.md section 5 has costs measured on one GPU
  type.

| run | training | last quarter | F | F best | TTT off | best test lr | recall 1st → 2nd | R | s/step | GB | GPU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SWA32 | transformer, window 32 | 0.9592 |  |  |  |  | 1.107 → 1.330 |  |  | 0.2 | RTX 8000 |
| V0_naive | V0: no inner loop in training | 0.9526 | 0.00 | 0.00 | 0.9592 | 0.8588 (×0.5) | 1.147 → 0.592 | 0.00 | 0.062 | 1.7 | RTX 8000 |
| V6_exact | V6 with the exact gradient | 0.9247 | 0.19 | 0.47 | 1.2735 | 0.8335 (×0.5) | 1.137 → 0.550 | 0.41 | 0.088 | 4.9 | L40S |
| C4 | C4: control of V4 | 0.9167 | 0.24 | 0.13 | 0.9608 | 0.8518 (×0.5) | 1.138 → 0.588 | 0.04 | 0.065 | 2.8 | A100-80GB |
| C7_K2 | C7: control of V7 K=2 | 0.8774 | 0.51 | −0.01 | 0.9701 | 0.8595 (×0.5) | 1.125 → 0.617 | −0.24 | 0.069 | 2.3 | L40S |
| C2 | C2: control of V2 | 0.8752 | 0.52 | 0.06 | 0.9676 | 0.8557 (×0.5) | 1.128 → 0.629 | −0.36 | 0.836 | 12.3 | RTX 8000 |
| V3_exact | V3: one step from t−3, exact | 0.8758 | 0.52 | 0.62 | 0.9664 | 0.8255 (×0.5) | 1.113 → 0.530 | 0.61 | 0.120 | 4.9 | A100-80GB |
| V4_onestep | V4: one step from t−3 | 0.8750 | 0.53 | 0.53 | 0.9623 | 0.8302 (×0.5) | 1.117 → 0.559 | 0.32 | 0.114 | 2.8 | RTX 8000 |
| C8_m2 | C8: control of V8 m=2 | 0.8697 | 0.56 | −0.02 | 0.9687 | 0.8598 (×0.5) | 1.117 → 0.621 | −0.29 | 0.235 | 5.0 | RTX 8000 |
| C10_keys | C10: control of V10 | 0.8666 | 0.58 | 0.03 | 0.9676 | 0.8569 (×0.5) | 1.123 → 0.625 | −0.32 | 0.169 | 3.9 | RTX 8000 |
| C6 | C6: control of V6 | 0.8665 | 0.58 | 0.04 | 0.9681 | 0.8568 (×0.5) | 1.131 → 0.629 | −0.36 | 0.119 | 2.8 | RTX 8000 |
| V4_off1 | V4 from t−1 | 0.8648 | 0.59 | 0.50 | 0.9887 | 0.8320 (×0.5) | 1.109 → 0.564 | 0.27 | 0.067 | 2.8 | A100-40GB |
| V8_m4 | V8: V6, exact through 4 steps | 0.8380 | 0.78 | 0.78 | 1.0660 | 0.8165 (×0.5) | 1.108 → 0.508 | 0.82 | 0.232 | 4.9 | RTX 8000 |
| V8_m1 | V8: V6, exact through 1 step | 0.8176 | 0.91 | 0.76 | 1.0300 | 0.8176 (×1) | 1.101 → 0.519 | 0.72 | 0.227 | 4.9 | RTX 8000 |
| V7_K2 | V7: Picard K=2 | 0.8158 | 0.93 | 0.80 | 1.0201 | 0.8158 (×1) | 1.103 → 0.539 | 0.51 | 0.067 | 2.3 | L40S |
| **V10_keys** | **V10: V6, exact through the keys** | **0.8152** | **0.93** | 0.81 | 1.0295 | 0.8152 (×1) | 1.104 → **0.510** | **0.81** | **0.168** | **3.8** | RTX 8000 |
| V2_fo | V2: first-order, sequential | 0.8141 | 0.94 | 0.83 | 1.0211 | 0.8141 (×1) | 1.099 → 0.546 | 0.45 | 0.469 | 7.5 | RTX 8000 |
| **V6_parallel** | **V6: parallel, first-order** | **0.8135** | **0.94** | **0.84** | 1.0241 | 0.8135 (×1) | 1.100 → 0.531 | 0.60 | **0.117** | **2.8** | RTX 8000 |
| **V8_m2** | **V8: V6, exact through 2 steps** | **0.8131** | **0.94** | **0.85** | 1.0353 | 0.8131 (×1) | 1.098 → **0.511** | **0.80** | **0.226** | **4.9** | RTX 8000 |
| V7_K4 | V7: Picard K=4 | 0.8121 | 0.95 | 0.86 | 1.0183 | 0.8121 (×1) | 1.098 → 0.540 | 0.51 | 0.114 | 2.3 | L40S |
| H6_500 | V6, then 500 steps of V1 | 0.8120 | 0.95 | 0.87 | 1.0242 | 0.8120 (×1) | 1.103 → 0.522 | 0.68 | 0.080 | 12.8 | L40S |
| **H10_1000** | **V10, then 1000 steps of V1** | 0.8103 | 0.96 | 0.90 | 1.0273 | 0.8103 (×1) | 1.101 → **0.494** | **0.97** | 0.306 | 12.8 | RTX 8000 |
| H6_1000 | V6, then 1000 steps of V1 | 0.8102 | 0.96 | 0.90 | 1.0233 | 0.8102 (×1) | 1.103 → 0.519 | 0.72 | 0.114 | 12.8 | L40S |
| H8_500 | V8 m=2, then 500 steps of V1 | 0.8090 | 0.97 | 0.92 | 1.0340 | 0.8090 (×1) | 1.100 → 0.505 | 0.85 | 0.303 | 12.8 | RTX 8000 |
| V5_k4 | V5: truncated, exact within 4 | 0.8075 | 0.98 | 0.95 | 1.0287 | 0.8075 (×1) | 1.100 → 0.524 | 0.66 | 0.621 | 12.0 | RTX 8000 |
| **H8_1000** | **V8 m=2, then 1000 steps of V1** | **0.8067** | **0.99** | **0.96** | 1.0335 | 0.8067 (×1) | 1.099 → 0.506 | **0.84** | 0.234 | 12.8 | A100-40GB |
| **V1_e2e** | **V1: TTT-E2E** | **0.8048** | 1.00 | 1.00 | 1.0419 | 0.8048 (×1) | 1.101 → **0.490** | 1.00 | **0.710** | **12.8** | RTX 8000 |
| REF_full | transformer, full attention | 0.7827 |  |  |  |  | 1.101 → 0.756 |  |  | 0.3 | RTX 8000 |

- The notebook checkpoints give the same numbers, evaluated the same way (`NB_*` in `evals/`): TTT-E2E 0.8054, full
  attention 0.7821, SWA-32 0.9625.
- C2 (control of V2) ends at F best 0.06 against V2's 0.83, the same picture as C6 for V6.
- How much to trust small gaps: V2, V6, V7 K=2 and V7 K=4 train on nearly the same objective. They spread by 0.004 in
  last-quarter loss and 0.015 in recall.

Loss per 16-token block along the sequence (test-time TTT at ×1):

| block | 1 | 2 | 4 | 8 | 12 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|
| V0 | 1.446 | 1.070 | 1.021 | 1.017 | 0.958 | 0.931 | 0.938 | 0.961 |
| C6 | 1.454 | 1.058 | 0.982 | 0.951 | 0.890 | 0.849 | 0.848 | 0.864 |
| V6 | 1.433 | 1.046 | 0.949 | 0.897 | 0.835 | 0.802 | 0.795 | 0.804 |
| V1 (notebook) | 1.433 | 1.052 | 0.947 | 0.890 | 0.828 | 0.791 | 0.789 | 0.796 |
| REF (full attention) | 1.449 | 1.055 | 0.932 | 0.877 | 0.805 | 0.776 | 0.766 | 0.774 |

## Second seed

`--seed 1` instead of 69: another init and another data order. The evaluation batches are the same. F, F best and R are
computed against the V0 and V1 of the same seed.

| run | last quarter, seed 69 / 1 | best test lr, seed 69 / 1 | recall 2nd, seed 69 / 1 | F | F best | R |
|---|---|---|---|---|---|---|
| full attention (REF) | 0.7827 / 0.7838 | | 0.756 / 0.780 | | | |
| SWA-32 (no TTT) | 0.9592 / 0.9611 | | 1.330 / 1.326 | | | |
| V0 | 0.9526 / 0.9501 | 0.8588 / 0.8590 (×0.5) | 0.592 / 0.597 | 0 | 0 | 0 |
| V1 | 0.8048 / 0.8068 | 0.8048 / 0.8068 (×1) | 0.490 / 0.488 | 1 | 1 | 1 |
| V6 | 0.8135 / 0.8134 | 0.8135 / 0.8134 (×1) | 0.531 / 0.531 | 0.94 / 0.95 | 0.84 / 0.87 | 0.60 / 0.61 |
| V10 | 0.8152 / 0.8172 | 0.8152 / 0.8172 (×1) | 0.510 / 0.494 | 0.93 / 0.93 | 0.81 / 0.80 | 0.81 / 0.94 |

- **The loss moves by at most 0.003 between seeds**, for every model and both references.
- **The conclusions hold:**
  - V6 and V10 recover 93–95% of V1's gain at the trained lr, and 80–87% with every model at its best lr.
  - V10 recalls better than V6 on both seeds (R 0.81 and 0.94 vs 0.60 and 0.61).
- **V10 pays a little loss for its recall.** It is 0.002–0.004 behind V6 on both seeds (F best 0.80 vs 0.86 on average).
- R moves more than F: V10's is 0.81 and 0.94, i.e. 0.510 vs 0.494 on the second copy.

## 20k steps (~1.9 epochs)

5000 steps is 41M tokens, 0.47 epochs of the 87.6M-token training split: the models above saw ~37% of the distinct
training text. These runs (`LONG_*` in `scripts/submit_variants.sh`) train for 20k steps, i.e. 1.87 epochs. The
schedule is the same, stretched, and the seed is 69.

| run | last quarter (×1) | best test lr | TTT off | recall 1st → 2nd (×1) | s/step | GPU |
|---|---|---|---|---|---|---|
| full attention (REF) | **0.6928** | | | 1.024 → 0.764 | 0.071 | RTX 8000 |
| SWA-32 (no TTT) | 0.8491 | | | 1.031 → 1.339 | 0.068 | RTX 8000 |
| V0 | 0.8421 | 0.7624 (×0.35) | 0.8494 | 1.066 → 0.608 | 0.062 | RTX 8000 |
| V1 | **0.7079** | **0.7052 (×0.7)** | 0.9342 | 1.026 → **0.528** | 0.840 | RTX 8000 |
| V6 | 0.7254 | 0.7253 (×0.7) | 0.8963 | 1.027 → 0.570 | 0.047 | L40S |
| V10 | 0.7269 | 0.7253 (×0.7) | 0.9132 | 1.035 → 0.549 | 0.068 | L40S |

The best test lr is over ×{0, 0.25, 0.35, 0.5, 0.7, 1, 2}. The fine sweep is
`tools/eval_long_sweep.sh 256 32 <runs>`, in `evals/LONG_*@256.json`. V1 took 4 h 58 min; V6 and V10 would take
~40 and ~55 min on an RTX 8000 (0.117 and 0.168 s/step there).

**F and R, 5000 vs 20k steps** (each against the V0 and V1 of the same length):

| | F | F best | R | R best |
|---|---|---|---|---|
| V6, 5000 steps | 0.94 | 0.84 | 0.60 | |
| V6, 20k steps | 0.87 | 0.65 | 0.47 | 0.92 |
| V10, 5000 steps | 0.93 | 0.81 | 0.81 | |
| V10, 20k steps | 0.86 | 0.65 | 0.73 | 0.98 |

R best is at each model's best recall lr. At 20k that is ×2 for V1, V6 and V10 (0.493, 0.502, 0.496) and ×1 for V0
(0.608).

**Tested at seq_len 1024** (trained at 256, `evals/LONG_*@1024.json`), last quarter at the best test lr:

| | V0 | V1 | V6 | V10 | F best V6 / V10 |
|---|---|---|---|---|---|
| 5000 steps | 0.7861 (×0.5) | 0.7187 (×0.5) | 0.7265 (×0.5) | 0.7247 (×0.5) | 0.88 / 0.91 |
| 20k steps | 0.6816 (×0.35) | 0.6301 (×0.5) | 0.6439 (×0.7) | 0.6420 (×0.5) | 0.73 / 0.77 |

- The 5000-step rows only had ×{0, 0.5, 1, 2}.
- Train short / test long still works after 20k steps: every model is 0.075–0.083 better at 1024 than at 256 (each
  at its best lr).
- The best lr at 1024 is ×0.5 for V1 and V10. For V6, ×0.5 and ×0.7 are within 0.001. V0's fell to ×0.35.

Validation during training (real test-time TTT at ×1, all positions, `scripts/val_curves.py`):

| step | REF | SWA-32 | V0 | V1 | V6 | V10 |
|---|---|---|---|---|---|---|
| 1000 | 1.3849 | 1.3784 | 1.4544 | 1.1674 | 1.1711 | 1.1695 |
| 2500 | 1.0436 | 1.1705 | 1.1141 | 1.0151 | 1.0200 | 1.0191 |
| 5000 | 0.9272 | 1.0435 | 1.0027 | 0.9255 | 0.9361 | 0.9349 |
| 10000 | 0.8493 | 0.9496 | 0.9286 | 0.8469 | 0.8616 | 0.8624 |
| 15000 | 0.8027 | 0.8935 | 0.8995 | 0.8049 | 0.8184 | 0.8191 |
| 19999 | 0.7863 | 0.8746 | 0.8926 | 0.7918 | 0.8041 | 0.8038 |

- **V1 pulls away from V6 and V10 with longer training.**
  - Last quarter at ×1: at 5000 steps they were 0.009 behind V1, at 20k 0.018.
  - Validation: the gap opens from 0.005 at step 2500 to 0.015 at step 10000, then stays at 0.012–0.015.
  - So F falls from 0.94 to 0.87. F best falls from 0.84 to 0.65, because V1 and V0 both gain more from a tuned test lr.
  - More steps of V6 don't close it: V6 with 25k steps (WC_V6_25k, 2.3 epochs) gets 0.7154, still behind V1's 0.7079.
- **V1 nearly matches full attention.** On validation it is 0.006 behind (0.7918 vs 0.7863), on the last quarter 0.015.
  The TTT models other than V0 lead full attention early. Full attention passes V6 and V10 between steps 2500 and 5000,
  and V1 between 10000 and 12500.
- **Share of the SWA-32 → full attention gap.** All of these models except REF attend over 32 tokens, so this gap is
  what memory beyond the window can win. Fraction closed, at the trained lr (V0 at ×0.5):

  | | V1 | V6 | V10 | V0 (×0.5) |
  |---|---|---|---|---|
  | 5000 steps | 0.87 | 0.83 | 0.82 | 0.57 |
  | 20k steps | **0.90** | 0.79 | 0.78 | 0.51 |

  V1's share grows with training and the cheap variants' shrinks. At ×0.35, V0's best at 20k, it closes 0.55.
- **Recall.** At the trained lr V1 recalls best (0.528), then V10 (0.549), V6 (0.570) and V0 (0.608). V10 keeps its
  advantage over V6 (R 0.73 vs 0.47). At ×2 the three meta-trained models are within 0.01 (0.493–0.502). So the cheap
  variants can store the passage about as well, but at the lr that is best for the loss they rely on the updates less.
- **V0's TTT at the trained lr is nearly useless.** At ×1 it is 0.8421, against 0.8494 with TTT off. V0 is an SWA-32
  model trained without the inner loop: its TTT-off loss is SWA-32's (0.8494 vs 0.8491). At its best lr (×0.35) it
  gets 0.7624.
- **V6 and V10 tie on loss.** V6 is 0.0015 ahead on the last quarter at ×1, and V10 is 0.0016 ahead on all positions
  (0.8327 vs 0.8343). At ×0.7 they are equal (0.7253).
  - V10 replicates: WC_V10_20k, the same config in another job, gave 0.7282 and 0.544.
- **TTT recalls better than full attention, even though full attention can see the first copy.** The second copy is
  0.53–0.61 for the TTT models, against 0.764 for REF. REF's recall barely moved from 5000 steps (0.756). A 6-layer
  character model does not learn to copy across 192 tokens on this data, but the inner loop trains on the first
  copy directly.
- **A guess at why the gap grows** (not tested): early in training most of the meta-learning gain is the read side,
  making the model use the updates it gets, which first-order training keeps. Once the model is good, what is left to
  gain is more about what each chunk writes, which only V1 trains fully (V10 trains only where it is written).

## Validation during training

All curves are with the real test-time TTT (not the variant's own objective), on the same 10 batches, so they compare
directly (`python scripts/val_curves.py <runs>`):

| step | V0 | V1 | V5 k=4 | V2 | C2 | V6 | V8 m=2 | V7 K=4 | C6 | V6 exact | V4 | C4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 500 | 1.3954 | 1.2247 | 1.2135 | 1.2119 | 1.3032 | 1.2364 | 1.2379 | 1.2241 | 1.3031 | 1.3127 | 1.2939 | 1.3236 |
| 1000 | 1.1783 | 1.0768 | 1.0748 | 1.0735 | 1.1352 | 1.0868 | 1.0821 | 1.0783 | 1.1383 | 1.1518 | 1.1312 | 1.1550 |
| 2000 | 1.0748 | 0.9878 | 0.9821 | 0.9869 | 1.0301 | 0.9901 | 0.9901 | 0.9855 | 1.0381 | 1.0444 | 1.0320 | 1.0557 |
| 3000 | 1.0223 | 0.9298 | 0.9307 | 0.9362 | 0.9813 | 0.9343 | 0.9325 | 0.9328 | 0.9817 | 1.0006 | 0.9786 | 1.0059 |
| 4000 | 0.9951 | 0.8926 | 0.8906 | 0.8963 | 0.9457 | 0.8974 | 0.8957 | 0.8964 | 0.9447 | 0.9772 | 0.9416 | 0.9724 |
| 4999 | 0.9894 | 0.8820 | 0.8819 | 0.8869 |  | 0.8868 | 0.8851 | 0.8857 | 0.9338 | 0.9720 | 0.9329 | 0.9636 |

- V1, V5, V2, V6, V8 and V7 are within ~0.005 of each other at every step.
- Late in training the exact ones (V1, V5) pull ahead by about 0.005.
- Every variant beats its control by ~0.05 at every step.

## Diagnostics (`diagnose.py`, 4 validation batches)

- **Picard K** is the loss of K Picard iterations: K=0 is no TTT, K=1 is the V6 proxy, and K = n−1 is exact.
- **cos** is the cosine between two chunks' inner gradients at $\phi$.
- **kept / dropped** are the norms of the two second-order terms (THEORY.md, section 6).

| run | TTT loss | Picard K=0 | K=1 (V6 proxy) | K=2 | K=4 | cos same seq, dist 1 | cos same seq, mean | cos other seq | kept term | dropped term | cos(kept, dropped) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V0_naive | 1.0101 | 0.9879 | 1.1486 | 1.0291 | 1.0210 | 0.007 | 0.019 | 0.000 | 41.2 | 39.2 | 0.77 |
| C4 | 0.9835 | 0.9898 | 1.0655 | 1.0043 | 0.9885 | 0.006 | 0.018 | 0.000 | 31.1 | 28.0 | 0.80 |
| C6 | 0.9458 | 0.9946 | 0.9731 | 0.9549 | 0.9506 | 0.005 | 0.017 | 0.000 | 8.55 | 7.78 | 0.75 |
| C2 | 0.9506 | 0.9934 | 0.9924 | 0.9693 | 0.9533 | 0.006 | 0.018 | 0.000 | 12.4 | 11 | 0.76 |
| C8_m2 | 0.9447 | 0.9928 | 0.9702 | 0.9565 | 0.9518 | 0.005 | 0.016 | 0.000 | 9.25 | 8.13 | 0.70 |
| C7_K2 | 0.9539 | 0.9972 | 0.9846 | 0.9735 | 0.9589 | 0.006 | 0.018 | 0.000 | 11.5 | 9.38 | 0.74 |
| V4_onestep | 0.9433 | 0.9892 | 0.9733 | 0.9506 | 0.9456 | 0.008 | 0.020 | 0.000 | 25.0 | 21.4 | 0.80 |
| V4_off1 | 0.9331 | 1.0140 | 0.9647 | 0.9479 | 0.9389 | 0.020 | 0.023 | 0.000 | 37.4 | 34.8 | 0.88 |
| V3_exact | 0.9472 | 0.9943 | 0.9725 | 0.9585 | 0.9541 | 0.008 | 0.021 | 0.000 | 31.3 | 28.6 | 0.83 |
| V2_fo | 0.9005 | 1.0403 | 0.9171 | 0.9072 | 0.9025 | 0.024 | 0.029 | 0.000 | 22.0 | 20.5 | 0.89 |
| V6_parallel | 0.9005 | 1.0416 | 0.9082 | 0.9062 | 0.9011 | 0.022 | 0.027 | 0.000 | 19.1 | 18.7 | 0.89 |
| V10_keys | 0.9010 | 1.0461 | 0.9056 | 0.9055 | 0.9011 | 0.021 | 0.027 | 0.000 | 29.1 | 27.5 | 0.91 |
| C10_keys | 0.9451 | 0.9931 | 0.9675 | 0.9577 | 0.9500 | 0.005 | 0.016 | 0.000 | 8.97 | 8.23 | 0.75 |
| V7_K2 | 0.9008 | 1.0399 | 0.9141 | 0.9056 | 0.9014 | 0.023 | 0.029 | 0.000 | 21.5 | 20.2 | 0.89 |
| V7_K4 | 0.9005 | 1.0421 | 0.9153 | 0.9073 | 0.9029 | 0.024 | 0.029 | 0.000 | 18.2 | 18.0 | 0.88 |
| H6_500 | 0.8995 | 1.0412 | 0.9068 | 0.9048 | 0.9000 | 0.022 | 0.028 | 0.000 | 17.8 | 17.5 | 0.90 |
| H6_1000 | 0.8971 | 1.0409 | 0.9048 | 0.9032 | 0.8974 | 0.023 | 0.029 | 0.000 | 15.6 | 15.0 | 0.88 |
| V8_m1 | 0.9028 | 1.0454 | 0.9073 | 0.9085 | 0.9033 | 0.023 | 0.028 | 0.000 | 18.6 | 17.8 | 0.87 |
| V8_m2 | 0.8964 | 1.0479 | 0.8978 | 0.9046 | 0.8961 | 0.024 | 0.031 | 0.001 | 21.1 | 20.4 | 0.89 |
| V5_k4 | 0.8977 | 1.0513 | 0.9143 | 0.9054 | 0.8987 | 0.024 | 0.030 | 0.000 | 20.9 | 19.8 | 0.89 |
| V1_e2e | 0.8943 | 1.0606 | 0.9077 | 0.9036 | 0.8951 | 0.026 | 0.034 | 0.000 | 21.7 | 20.7 | 0.89 |
| V8_m4 | 0.9112 | 1.0764 | 0.8914 | 0.9310 | 0.9118 | 0.035 | 0.045 | 0.002 | 76.2 | 78.6 | 0.91 |
| V6_exact | 0.9808 | 1.2710 | **0.8761** | 1.0670 | 0.9968 | 0.297 | 0.269 | **0.216** | 1.26e4 | 6.23e3 | −0.02 |

What they show:

1. **Meta-training makes the parallel proxy accurate.**
   - On V0's weights, the V6 proxy (all steps at $\phi$, K=1) is far from the real trajectory: 1.149 vs 1.010.
   - On the weights of any meta-trained model it is close: V6 0.908, V2 0.917, V7 0.914–0.915 (all 0.9005 at test time),
     V8 m=2 0.898 (0.896), V1 0.908 (0.894). K=4 is within 0.002 for all of them.
   - The models learn a regime where the inner steps barely interact, and there the parallel objective nearly *is* the
     test-time objective. This is why V6 can stand in for V2/V1. It holds for V2 too, which never saw the proxy: the
     regime comes from meta-training itself, not from V6's objective.
2. **Meta-learning raises the alignment of a sequence's chunk gradients.**
   - At distance 1, the meta-trained models reach 0.022–0.026 against 0.005–0.008 for V0 and the controls. Across
     sequences it stays 0.000.
   - V1 has the highest alignment (mean 0.034), then V8 m=2 and V5 (0.031–0.032), then the first-order ones (0.027–0.029).
     The same order as recall.
   - The controls are no more aligned than V0, which matches their F best ≈ 0.
3. **First-order drops a term that looks like the one it keeps.**
   - The dropped term ("what to store", $\sum H_s g_t$) has about the norm of the kept term ("use what was stored",
     $\sum H_t g_s$), with cosine 0.75–0.90 between them.
   - So first-order keeps roughly the right direction, consistent with V2 ≈ V1 on loss.
   - It is not the same direction, though, and recall is where the difference shows (V8 vs V6 below).
4. **Exact V6 games the proxy.**
   - Its chunk gradients at $\phi$ are aligned even *across* sequences (0.22, against 0.000 for every other model). It
     learned a sequence-independent update that pays off only when all steps are summed at $\phi$.
   - On its own proxy its loss is 0.876, far below its real TTT loss of 0.981, and its second-order terms are ~500×
     larger.
   - A first-order objective can't do this: it gives no gradient for shaping the steps themselves.
5. **V8 games the proxy once the exact window is too long.**
   - With 2 exact steps the proxy stays honest: 0.898 vs 0.896 at test time, slightly *above* like every model that
     doesn't game.
   - With 4 it already dips *below* the real loss: 0.891 vs 0.911. Its second-order terms are 4× those of the others
     (76 vs ~20), and its loss is worse (F 0.78).
   - So the exact window should cover the "store now, use soon" range but not much more.

### The read and write terms on the recall probe (`diagnose.py --recall`, 4 batches of [A, F, A])

| run | recall pairs: kept | dropped | cos | all pairs: kept | dropped | cos |
|---|---|---|---|---|---|---|
| V0 | 33.5 | 33.6 | 0.855 | 42.2 | 40.8 | 0.808 |
| C6 | 7.57 | 7.31 | 0.848 | 9.60 | 8.99 | 0.808 |
| V6 | 10.5 | 11.3 | 0.889 | 13.8 | 13.9 | 0.876 |
| V10 | 11.6 | 11.9 | 0.902 | 16.2 | 16.3 | 0.901 |
| V8 m=2 | 13.0 | 13.3 | 0.932 | 18.2 | 18.5 | 0.917 |
| V1 | 12.3 | 12.8 | 0.938 | 17.3 | 17.3 | 0.921 |

- "Recall pairs" are $s$ in the first copy of A and $t$ in the second. The hypothesis was that there the write term
  (dropped by first-order) differs from the read term (kept), because one copy writes and the other reads.
- **It doesn't.** The two are as aligned on recall pairs as on all pairs, for every model. An exact repeat is symmetric
  at $\phi$ (same text, out of the attention's reach), so to leading order in $\eta$ first-order keeps the right
  direction for recall too. The recall gap comes from beyond that expansion (THEORY.md section 7).

### Clipping and the sequence-specific part of the parallel rule (added 2026-12-08)

- **K=1 other seq.** The parallel rule (K=1) scored with the steps of another sequence of the batch.
- **specific gain** is (K=1 other seq) − (K=1): how much of the parallel rule's gain needs the sequence's own steps.
- **|g| median, clipped:** the norm of the chunks' inner gradients at $\phi$, and how often it is above 1, so that the
  step is clipped.

| run | TTT loss | K=0 (no TTT) | K=1 (parallel rule) | K=1 other seq | specific gain | \|g\| median | clipped |
|---|---|---|---|---|---|---|---|
| V0_naive | 1.0101 | 0.9879 | 1.1486 | 1.0496 | −0.099 | 3.32 | 97.8% |
| C6 | 0.9458 | 0.9946 | 0.9731 | 1.0039 | 0.031 | 1.94 | 89.4% |
| V2_fo | 0.9005 | 1.0403 | 0.9171 | 1.0737 | 0.157 | 2.15 | 90.7% |
| V6_parallel | 0.9005 | 1.0416 | 0.9082 | 1.0659 | 0.158 | 2.18 | 90.7% |
| V10_keys | 0.9010 | 1.0461 | 0.9056 | 1.0710 | 0.165 | 2.29 | 91.7% |
| C10_keys | 0.9451 | 0.9931 | 0.9675 | 1.0007 | 0.033 | 1.98 | 89.6% |
| V8_m2 | 0.8964 | 1.0479 | 0.8978 | 1.0828 | 0.185 | 2.31 | 92.5% |
| H8_1000 | 0.8935 | 1.0501 | 0.8998 | 1.0874 | 0.188 | 2.23 | 91.7% |
| V1_e2e | 0.8943 | 1.0606 | 0.9077 | 1.1229 | 0.215 | 2.29 | 92.5% |
| V8_m4 | 0.9112 | 1.0764 | 0.8914 | 1.1392 | 0.248 | 2.78 | 98.7% |
| V6_exact | 0.9808 | 1.2710 | **0.8761** | 1.1506 | **0.275** | 5.58 | 100% |

1. **The inner loop is normalized gradient descent.** 90–98% of the steps are clipped: the step is $-g/\|g\|$ with
   $\|g\| \approx 2$. The second-order terms are then scaled by $1/\|g\|$ and lose their component along $g$
   (THEORY.md section 7). That is one more reason first-order loses little.
2. **For every meta-trained model, another sequence's steps hurt** (K=1 other seq > K=0). The steps carry
   sequence-specific information, and the model is tuned to it. The specific gain orders the models like recall:
   V1 0.215 > V8 m=2 0.185 > V6 0.158 ≈ V2 0.157 ≫ C6 0.031.
3. **V6 `--exact` is a good learner, for the parallel rule.**
   - It has the largest specific gain (0.275), and its parallel-rule loss, 0.876, is below V1's real TTT loss (0.894).
   - Its sequence-independent part is real but smaller: another sequence's steps take it from 1.271 to 1.151.
   - So it did not just game the proxy. It learned what fast weight layers (Clark et al. 2022) learn: a learner for the
     parallel rule, and that learner doesn't transfer to the sequential rule (0.981).
   - V10 (exact through the keys of all the steps) shows none of this: its proxy stays above its real loss (0.906 vs
     0.901) and its cross-sequence cosine is 0.000.
   - This is a train/test mismatch, not a failure to learn. `eval_checkpoint.py --test_rule parallel` evaluates the
     checkpoints with the parallel rule at test time (below).

## Interpretation

- **The expensive outer loop isn't needed for the loss.** V2 and V6 match V1 along the whole curve, ending 0.005 behind.
  V6 does it at 1/6 of the step time and 1/4.6 of the memory, so at equal wall-clock it is far ahead.
- **Handoff branches:**
  - "V2 ≫ V4": training through many accumulated updates matters more than exactness. V6 gets this without the
    sequential cost.
  - "V3 ≈ V4" on loss: one exact step buys little for loss, but V3 recalls better (R 0.61 vs 0.32).
  - "V2 ≫ C2": within-sequence meta-learning is real, not an optimizer effect.
- **Controls.**
  - At the training lr, every control is far better than V0 (C6 F = 0.58). They learned not to be hurt by updates,
    which V0 is, at lr 1.
  - At their best test lr that advantage is gone (F best ≈ 0, recall no better than V0).
  - The gain of V6 over C6 holds in both readings.
- **Recall.**
  - First-order models (V2, V6, V7) recover only 45–60% of V1's recall improvement at the same loss.
  - The variants with an exact gradient through some steps recall better:
    - V8 m=2 (0.80), V8 m=1 (0.72), V3 (0.61 at a much worse loss);
    - V5 (0.66), and the hybrids that finish with V1 (0.68–0.72).
  - "What to store" needs the second-order term. A short window of it (V8) is enough, and doesn't let the model game
    the proxy.
- **TTT off.** Like V1, all the meta-trained models are worse than V0 with TTT turned off at test time (1.02–1.04 vs
  0.96). The base model gives up some loss in exchange for usable updates.

## Another dataset: animesubs (subtitles)

The same setup on `--data animesubs` (character-level subtitles instead of Python code), 5000 steps at seq_len 256.

| run | last quarter (×1) | F | best test lr | F best | recall 2nd at ×1 | best recall (lr) | R best | s/step |
|---|---|---|---|---|---|---|---|---|
| V0 | 1.2052 | 0.00 | 1.1497 (×0.5) | 0.00 | 0.507 | 0.507 (×1) | 0.00 | 0.060 |
| C10 | 1.1522 | 0.82 | 1.1518 (×0.5) | −0.18 | 0.644 | 0.515 (×2) | −0.15 | 0.069 (L40S) |
| V6 | 1.1406 | 1.00 | 1.1393 (×0.5) | 0.87 | 0.576 | 0.473 (×2) | 0.62 | 0.115 |
| **V10** | **1.1385** | **1.03** | **1.1372 (×0.5)** | **1.05** | 0.544 | **0.461 (×2)** | **0.84** | 0.066 (L40S) |
| V1 | 1.1407 | 1.00 | 1.1378 (×0.5) | 1.00 | 0.531 | 0.452 (×2) | 1.00 | 0.714 |

**R best** is $(r_{V0} - r)/(r_{V0} - r_{V1})$ with every model at the test lr where it recalls best.

- **The conclusions hold.** V6 and V10 match V1 on the loss at ×1, and V10 at its best lr too. The control gets
  nothing at its best lr.
- **Recall has the same order as on code:** V1, then V10, then V6, then V0 and the control. R best: V10 0.84 and V6
  0.62, against 0.81 and 0.60 on pycode (R at ×1).
- Two things differ from code:
  - **TTT helps less here.** The gap between V0 and V1 at their best lr is 0.012, against 0.054 on code. So F best is
    noisier.
  - **Recall wants a larger test lr than the loss.** V0 recalls best at ×1, the meta-trained models at ×2. At ×1, V0
    even recalls better than V1 (0.507 vs 0.531). R is only comparable with every model at its own best lr.

## A different approach: the parallel rule at test time too (fast weight layers)

So far every model is tested with the sequential TTT of TTT-E2E. Fast weight layers (Clark et al. 2022, THEORY.md
section 7) instead train exactly through the parallel rule and **also test with it**: chunk $t$ is scored with
$\phi - \sum_{s<t} \eta_s \nabla \ell_s(\phi)$, every step taken at $\phi$. That is V6 `--exact`, evaluated with
`eval_checkpoint.py --test_rule parallel`. The test-time rule changes, so this is outside the handoff's scope, but the
parameters, data and steps are the same.

Last-quarter loss (40 validation batches, seq_len 256), with the recall second-time loss in parentheses:

| model (training) | sequential rule | parallel rule |
|---|---|---|
| **V6 `--exact`** | 0.9247 (0.550) | **0.7771 (0.504)** |
| C6 `--exact` (its control) | 0.9986 (0.714) | 0.9329 (1.000); ×2: 0.9292 |
| V8 m=4 | 0.8380 (0.508) | 0.8103 (0.479) |
| V8 m=2 | 0.8131 (0.511) | 0.8171 (0.500) |
| V6 | 0.8135 (0.531) | 0.8279 (0.527) |
| V10 | 0.8152 (0.510) | 0.8266 (0.493) |
| V1 (TTT-E2E) | **0.8048 (0.490)** | 0.8468 (0.489) |
| C6 | 0.8665; ×0.5: 0.8568 | 0.9289; ×0.5: 0.8756 |
| V0 | 0.9526; ×0.5: 0.8588 | 1.2040; ×0.5: 0.9401 |
| full attention (REF_full) | 0.7827 | |

- **Trained and tested with the parallel rule, the model beats TTT-E2E** by 0.028 on the last quarter (F = 1.19 on
  the sequential scale), and full attention by 0.006. Its recall (0.504) is close to V1's (0.490), R = 0.86.
- The parallel rule hurts every model not trained exactly through it (V1: 0.805 → 0.847). The rule and the training
  have to match, in both directions.
- Without the steps this model is bad (TTT off: 1.27). It relies on them, and the steps are sequence-specific: with
  another sequence's steps, its parallel-rule loss is 1.151 instead of 0.876 (diagnostics, 4 batches, whole sequence).
- **Cost:** training is V6 `--exact`, one parallel pass with gradients of gradients (0.088 s/step on an L40S, 4.9 GB;
  V1 is sequential). At test time a chunk's step needs only $\phi$ and the chunk, not the steps before it, so the
  steps of a whole prompt can be computed at once.
- **Why it can beat the sequential rule** (THEORY.md section 7): the inner loop is clipped on 90%+ of the chunks, so the
  sequential rule is 16 normalized steps that each move the weights the next one is taken at. The parallel rule is a
  causal linear attention over gradient factors (keys = activations, values = gradients). Exact training through it
  is stable and keeps both the read and the write terms. This matches Liu et al. (2026): trained TTT layers behave as
  learned linear attention.
- **Its control does nothing.** C6 `--exact` (trained with another sequence's steps, exact) is at 0.929 at its best lr
  under the parallel rule, and doesn't recall at all (1.000 the second time). F best on the sequential scale ≈ −1.3.
- **It does not extrapolate in length** (section "seq_len 1024"): trained at 256, it is behind every sequential model at
  1024. Trained at 1024 it gets 0.7364, the best of the 1024-trained models, but the sequential models trained at 256
  and tested at 1024 do better (V1 0.719, V10 0.725, V6 0.727).

## Equal wall-clock (~55 min on an RTX 8000)

V1's 5000 steps take ~60 min. In about that time the cheaper ones train for more steps (same schedule, stretched):

| run | steps | last quarter (×1) | best test lr | TTT off | recall 1st → 2nd (×1) | s/step |
|---|---|---|---|---|---|---|
| V1 | 5000 | 0.8048 | 0.8048 (×1) | 1.0419 | 1.101 → **0.490** | 0.710 |
| V0 | 50000 | 0.8010 | 0.7376 (×0.5) | 0.8107 | 1.049 → 0.652 | 0.061 |
| V8 m=2 | 12500 | 0.7526 | 0.7524 (×0.5) | 0.9565 | 1.047 → 0.529 | 0.227 |
| **V6** | 25000 | **0.7154** | **0.7154 (×1)** | 0.8872 | 1.021 → 0.573 | 0.116 |
| V6 `--exact`, parallel test rule | 12500 | 0.7132 | 0.7132 (×1) | 1.2434 | 1.047 → 0.526 | 0.211 |
| V10 | 20000 | 0.7282 | 0.7282 (×1) | 0.9105 | 1.034 → 0.544 | 0.166 |
| (full attention, 5000 steps) | | 0.7827 | | | 1.101 → 0.756 | |

Validation during these runs (real test-time TTT at ×1):

| step | V0 50k | V6 25k | V8 12.5k |
|---|---|---|---|
| 5000 | 1.0644 | 0.9415 | 0.9129 |
| 10000 | 0.9513 | 0.8702 | 0.8350 |
| 12499 | | | 0.8257 |
| 24999 | | 0.7970 | |
| 49999 | 0.8544 | | |

- **On loss, V6 wins clearly at equal time.**
  - It beats V0 trained for twice as many steps, even with V0 at its best test lr (0.715 vs 0.738).
  - It beats V1 by 0.09, and full attention at 5000 steps by 0.07.
  - The 5000-step models are far from converged; that is why the step count matters this much.
- **On recall, V1 still leads.** V8 is next (0.529), then V6 (0.573), then V0 (0.652).
  - V6 at 25k recalls *worse* than V6 at 5k (0.531). Its base model got much better (first copy 1.021 vs 1.100, TTT off
    0.887 vs 1.024), and it leans less on the updates.
  - V8's exact window keeps the recall.
- The recall numbers move with the test lr: V6 25k recalls 0.500 at ×2. The best lr for loss and the best lr for
  recall differ.
- **V10 sits between V6 and V8**: 0.728 at 20k steps, recall 0.544 (V6 25k: 0.715 / 0.573, V8 12.5k: 0.753 / 0.529).
  Long training erodes V10's recall less than V6's.
- **The parallel-rule model loses its lead at equal time.** With 12.5k steps (~44 min) and the parallel test rule it
  reaches 0.7132, tied with V6's 25k steps (~49 min) with the sequential rule (0.7154). Its recall is better (0.526 vs
  0.573), but V6 also extrapolates to longer sequences and the parallel rule doesn't.

## Longer sequences (seq_len 512: 32 chunks, batch 16, same tokens per step)

Does the parallel proxy hold with twice as many summed steps? F, F best and R are against L512_V0 and L512_V1; last
quarter is positions 384–511.

| run | last quarter | F | F best | TTT off | best test lr | recall 1st → 2nd | R | s/step | GB |
|---|---|---|---|---|---|---|---|---|---|
| L512_V0 | 0.9281 | 0.00 | 0.00 | 0.9748 | 0.8182 (×0.5) | 1.185 → 0.605 | 0.00 | 0.073 | 1.9 |
| L512_C6 | 0.8095 | 0.66 | 0.12 | 0.9822 | 0.8095 (×1) | 1.159 → 0.748 | −2.05 | 0.151 | 3.4 |
| L512_V7_K2 | 0.7696 | 0.88 | 0.69 | 1.0427 | 0.7696 (×1) | 1.134 → 0.597 | 0.12 | 0.231 | 2.7 |
| L512_V8_m2 | 0.7628 | 0.91 | 0.78 | 1.0427 | 0.7628 (×1) | 1.134 → 0.563 | 0.61 | 0.290 | 5.7 |
| **L512_V6** | **0.7587** | **0.94** | **0.84** | 1.0327 | 0.7587 (×1) | 1.131 → 0.582 | 0.34 | **0.148** | **3.4** |
| L512_V1 | 0.7472 | 1.00 | 1.00 | 1.0493 | 0.7472 (×1) | 1.124 → 0.536 | 1.00 | 1.183 | 12.6 |

- **The result holds at twice the length.** V6 again gets F = 0.94 (0.84 at best lr), and its control stays near zero
  (F best 0.12).
- The speedup grows with the number of chunks: **8×** here (0.15 vs 1.18 s/step), against 6× at 256. V1 is
  sequential over 32 chunks; V6 is one parallel pass.
- V8 m=2 again trades a little loss (F 0.91) for recall (R 0.61 vs 0.34).
  - The recall probe is the same [A, F, A] of 256 tokens, which at this length sits at the start of the sequence.
  - The probe has only 10 batches, so R at 512 is noisier: the V0 to V1 gap is only 0.07.
- V7 K=2 is a little behind V6 here (F 0.88). With 31 summed steps, the Picard iteration doesn't help either.

## seq_len 1024, and train short / test long

All rows are evaluated at seq_len 1024 (64 chunks) on the same 40 validation batches of 8 sequences. The last-quarter
loss is positions 768–1023. "Trained at 256" means the 5000-step models of the main table (batch 32), evaluated at 1024
with `eval_checkpoint.py --seq_len 1024`. "Trained at 1024" means 5000 steps with batch 8, the same tokens per step.

| model | trained at | last quarter ×1 | best test lr | TTT off | s/step in training |
|---|---|---|---|---|---|
| V0 | 256 | 0.9113 | 0.7861 (×0.5) | 0.9548 | 0.062 |
| V0 | 1024 | 0.9150 | 0.8032 (×0.5) | 0.9861 | 0.101 |
| C6 | 256 | 0.7977 | 0.7660 (×0.5) | 0.9647 | |
| C6 | 1024 | 0.8136 | 0.8112 (×2) | 1.0117 | 0.220 |
| V6 `--exact`, parallel test rule | 256 | 0.8572 | 0.7623 (×0.5) | 1.2782 | |
| V6 | 1024 | 0.7480 | 0.7480 (×1) | 1.0707 | 0.216 |
| V6 `--exact`, parallel test rule | 1024 | 0.7364 | 0.7364 (×1) | 1.5326 | 0.397 |
| V8 m=2 | 1024 | 0.7422 | 0.7422 (×1) | 1.0654 | |
| V6 | 512 | 0.7391 | 0.7367 (×0.5) | 1.0338 | 0.148 |
| **V6** | **256** | 0.7539 | **0.7265 (×0.5)** | 1.0178 | **0.117** |
| V10 | 256 | 0.7512 | 0.7247 (×0.5) | 1.0242 | 0.168 |
| H6_1000 (V6, then 1000 steps of V1) | 256 | 0.7507 | 0.7241 (×0.5) | 1.0174 | |
| V8 m=2 | 256 | 0.7583 | 0.7233 (×0.5) | 1.0308 | 0.226 |
| V5 k=4 | 256 | 0.7500 | 0.7223 (×0.5) | 1.0259 | 0.621 |
| V1 (TTT-E2E) | 512 | 0.7273 | 0.7194 (×0.5) | 1.0507 | 1.183 |
| V1 (TTT-E2E) | 256 | 0.7489 | 0.7187 (×0.5) | 1.0398 | 0.710 |
| V1 (TTT-E2E) | 1024 | 0.7180 | 0.7180 (×1) | 1.0562 | 2.374 (11× V6 at 1024; 3 h 38 min) |
| **V6, 25k steps** (equal wall-clock) | 256 | **0.6597** | **0.6455 (×0.5)** | 0.8874 | 0.117 |
| V0, 50k steps (equal wall-clock) | 256 | 0.7620 | 0.6765 (×0.5) | 0.8119 | 0.062 |

- **Train short, test long.** Models trained at 256 work at 1024 with half the test-time lr. 64 steps instead of 16
  want smaller steps. They are *better* there than the same models trained at 1024 with the same tokens: V6 0.7265 vs
  0.7480, V8 0.7233 vs 0.7422, V0 0.7861 vs 0.8032. More sequences per batch seem to matter more than seeing long
  sequences in training. And the sequential TTT and the sliding window extrapolate.
- **Training V1 at 1024 buys nothing.** V1 trained at 1024 (3 h 38 min) gets 0.7180. V1 trained at 256 (1 h) and tested
  at 1024 with ×0.5 gets 0.7187.
- **Every cheap model keeps its share of the gain at 1024.**
  - Against the 1024-trained references (V0 at its best lr 0.8032, V1 0.7180), the 256-trained models tested at 1024
    get F best 0.90 (V6), 0.92 (V10), 0.93 (H6_1000), 0.94 (V8 m=2) and 0.95 (V5 k=4).
  - With the 256-trained V0 and V1 as references (0.7861 and 0.7187), the same models get 0.88, 0.91, 0.92, 0.93 and
    0.95, and C6 gets 0.30.
  - The cheap models trained at 1024 get less: F 0.85 / F best 0.65 (V6) and 0.88 / 0.72 (V8). Their control C6 gets
    0.51 / −0.09.
- **The cheapest way to a good long-context model here:** V6 at seq_len 256 for as many steps as the budget allows,
  tested at 1024 with test lr ×0.5. With V1's 1 h budget that gives 0.6455, against 0.7187 for V1 at 256 and 0.7180
  for V1 trained at 1024 for 3.6 h.
- **The parallel test rule does not extrapolate.** V6 `--exact` with the parallel rule is the best model at 256, but at
  1024 it is behind every sequential model. The sum of 63 steps at $\phi$ overshoots, and the sequential rule corrects
  itself. Trained at 1024 it gets 0.7364: the best of the models trained at 1024, but behind the sequential models
  trained at 256 (0.719–0.727), at 0.40 s/step.
- The standard recall probe is 256 tokens long, so it is not in this table. A long-gap version is below.

**Long-range recall.** The recall probe with the second copy 896 tokens after the first: [A (64), F (896), A (64)] at
seq_len 1024. The memory has to survive 56 more TTT steps. 10 batches of 16 (160 sequences), `eval_long_recall.sh`.
Loss on A the first time → the second time:

| model | trained at | TTT off | ×0.5 | ×1 |
|---|---|---|---|---|
| V0 | 256 | 1.112 → 1.315 | 1.114 → 0.733 | 1.148 → 0.683 |
| V0 | 1024 | 1.176 → 1.353 | 1.178 → 0.785 | 1.210 → 0.716 |
| V6 | 1024 | 1.208 → 1.348 | 1.188 → 0.849 | 1.179 → 0.664 |
| V1 | 1024 | 1.184 → 1.317 | 1.155 → 0.800 | 1.146 → 0.638 |
| V6 | 256 | 1.136 → 1.306 | 1.111 → 0.754 | 1.106 → 0.631 |
| V1 | 256 | 1.148 → 1.295 | 1.114 → 0.738 | 1.107 → 0.620 |
| V8 m=2 | 256 | 1.135 → 1.287 | 1.105 → 0.728 | 1.100 → 0.617 |
| **V10** | 256 | 1.140 → 1.294 | 1.111 → 0.716 | 1.106 → **0.596** |
| **H10_1000** | 256 | 1.136 → 1.288 | 1.108 → 0.718 | 1.102 → **0.594** |
| V0, 50k steps | 256 | 1.028 → 1.382 | 1.034 → 0.824 | 1.070 → 0.721 |
| V6, 25k steps | 256 | 1.045 → 1.302 | 1.030 → 0.779 | 1.027 → 0.645 |
| V10, 20k steps | 256 | 1.060 → 1.297 | 1.040 → 0.759 | 1.036 → 0.629 |

- **TTT memory lasts across 56 steps** for every model: the second copy goes from ~1.3 (no TTT) to ~0.6–0.7.
- **V10 recalls at least as well as V1 here** (0.596 vs 0.620), and so does H10. V8 is at V1's level, V6 a bit worse.
  With 160 sequences the noise is roughly ±0.02, so "at least as well" is the safe reading.
- **Training at 1024 doesn't help long-range recall either.** V1 trained at 1024 recalls worse than V1 trained at 256
  (0.638 vs 0.620), and so do V6 and V0.
- Recall prefers ×1, the loss prefers ×0.5 at this length. Longer training lowers both copies' loss, and the gap between
  them shrinks a little (the base model knows more).

**The test-time lr at other lengths.** Models trained at 256 (16 chunks), evaluated at 512 (batch 16), 1024 (batch 8;
table above) and 2048 (batch 4), last-quarter loss at test lr ×m:

| model | length | ×0.25 | ×0.35 | ×0.5 | ×0.7 | ×1 |
|---|---|---|---|---|---|---|
| V0 | 512 | 0.7902 | **0.7886** | 0.8054 | 0.8450 | 0.9207 |
| V1 | 512 | 0.7871 | 0.7591 | 0.7403 | **0.7376** | 0.7555 |
| V6 | 512 | 0.7975 | 0.7706 | 0.7522 | **0.7490** | 0.7657 |
| V10 | 512 | 0.7970 | 0.7701 | 0.7516 | **0.7485** | 0.7652 |
| V0 | 2048 | **0.7178** | 0.7234 | 0.7500 | 0.8002 | 0.8880 |
| V1 | 2048 | 0.6989 | 0.6804 | **0.6750** | 0.6853 | 0.7168 |
| V6 | 2048 | 0.7088 | 0.6884 | **0.6809** | 0.6901 | 0.7207 |
| V10 | 2048 | 0.7057 | 0.6856 | **0.6789** | 0.6890 | 0.7237 |

- Every step is clipped to norm ~1, so after $n$ steps the weights move like $\sqrt n$ if the steps are uncorrelated.
  That predicts a best lr of $\sqrt{16/n}$: ×0.71 at 512 and ×0.5 at 1024, which is what we see. At 2048 it predicts
  ×0.35, but the best is still ×0.5 (×0.35 is close behind).
- Trained at 256 and tested at 512 with ×0.7, the models again beat the ones trained at 512: V1 0.7376 vs 0.7472, V6
  0.7490 vs 0.7587.
- The cheap models keep their share at 8× the training length. F best at 2048, with V0 and V1 at their best lr: V6
  0.86, V10 0.91. At 512: V6 0.78, V10 0.79, where V0 gains the most from a small lr.

## Not done / open

- One seed per run, except V0, V1, V6, V10 and the references, which have two (section "Second seed"). The other small
  gaps (V8 vs V10 on recall, the hybrids) are from single runs.
- V7 `--exact` (K=4) diverged to NaN in the first 50 steps. So did V9 (`ttt_picard_mixed`, K=2, m=4 and m=15: V8's exact
  window on Picard-corrected steps), at 0.30 s/step. Exact gradients through steps taken at Picard-corrected weights
  look unstable here. Not investigated: the idea was another variant of a variant, and V8 m=2 already gets the recall.
- Recall under long training: V6 at 25k steps recalls worse than at 5k, while its loss improves a lot. Whether this is
  the base model taking over, or the probe (a 64-token passage repeated once), is open. V8's exact window keeps recall.
- **Why V1's lead grows with training** (section "20k steps"). The obvious test is a hybrid at 20k: V10 for most of
  the steps, then V1 for the last 1000–4000 (H10_1000 recovered 0.96 of F and all of R at 5000 steps). Then whether the
  missing part is the value half of the write term (V8 at 20k) or the sequential trajectory (V2 at 20k).
- Ideas not tried (from the literature pass, THEORY.md section 7):
  - V10 with a short V1 finish, or V10's keys plus V8's exact recent values. V10 alone already matches V8.
  - Training data with more long-range repeats (Chan et al. 2022: bursty data drives in-context learning). It might
    raise recall, but it risks fitting the probe.
  - Centering or whitening the inputs of the fast matrices, so that plain SGD writes interfere less (ROME's insert
    $W + \Lambda (C^{-1}k)^\top$ is SGD's $\delta u^\top$ only when the key covariance $C \propto I$). This changes the model.
  - Unbiased randomized truncation (ARTBP) for V5: V1's gradient in expectation at V5's cost.
  - The parallel test rule at long lengths: a step size that shrinks with the number of summed steps.
  - Longer contexts beyond 1024, where V1 gets too slow to run at all.
- Summarize the 1024 runs with `python scripts/summarize_results.py --v0 L1024_V0 --v1 L1024_V1 | grep 1024`.
