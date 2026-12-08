# continual-context-learning

Small character-level language models with test-time training (TTT-E2E, [Tandon et al. 2025](https://arxiv.org/abs/2512.23675))
and cheaper variants of its outer loop. This is the `~/CODE/lm_playground` notebooks as a training repo.
What we know so far is in [docs/NOTES.md](docs/NOTES.md), the math of every variant in [docs/THEORY.md](docs/THEORY.md),
and the results in [docs/RESULTS.md](docs/RESULTS.md).

```
train.py               train one model, log to wandb, resume after preemption, final evaluation
eval_checkpoint.py     evaluate a checkpoint (from train.py or the notebooks) like train.py's final evaluation
                       (--seq_len: at another length; --test_rule parallel: TTT with every step at W_0;
                       --recall_gap: the tokens between the two copies of the recall probe)
diagnose.py            diagnostics of trained TTT models: picard gap, gradient alignment, the terms first-order drops
data.py                pycode.txt / animesubs.txt, character tokens, seeded batches
evaluation.py          loss per position on fixed validation batches, ttt_lr sweep
architecture/
  layers.py            the blocks of the notebooks (RoPE, RMSNorm, SwiGLU MLP, sliding-window attention with kv cache)
  transformer.py       transformer: full attention, or sliding window with --window_size     (REF, SWA)
  ttt_e2e.py           ttt_e2e: TTT-E2E as in the paper / ttt_e2e_playground.ipynb          (V1)
  ttt_naive.py         ttt_naive: trained without TTT, TTT at test time                     (V0)
  ttt_truncated.py     ttt_truncated: first-order (--meta_steps 1) or truncated (k)         (V2, V5)
  ttt_one_step.py      ttt_one_step: every chunk gets one step from an earlier chunk        (V4, V3 with --exact)
  ttt_parallel.py      ttt_parallel: every chunk gets the steps of all earlier chunks, at W_0 (V6)
  ttt_picard.py        ttt_picard: ttt_parallel + picard iterations toward the real trajectory (V7)
  ttt_parallel_mixed.py  ttt_parallel_mixed: ttt_parallel, gradient exact through the --meta_steps recent steps (V8)
  ttt_picard_mixed.py  ttt_picard_mixed: ttt_picard + V8's exact window (V9, goes NaN)
  ttt_parallel_keys.py ttt_parallel_keys: ttt_parallel, gradient exact through the keys (inputs) of the steps (V10)
  ttt_*_other_seq.py   the controls: TTT weights / steps from another sequence of the batch (C2, C4, C6, C7, C8)
tests/                 float64 checks of the variants, checks against the notebooks' code and checkpoints
scripts/               sbatch job, submit.sh (runs from a frozen copy of the code), test job, the list of runs, results table
docs/                  THEORY.md, RESULTS.md, NOTES.md, the handoffs, earlier results
```

All TTT architectures are the same model at test time (same parameters, same test-time TTT); only the training differs.
A transformer checkpoint loads into any of them.

## Setup

```
uv sync                                     # .venv with torch 2.13 (cu130) and wandb
```
The data lives in `$SCRATCH/continual-context-learning/data` (`pycode.txt`, `animesubs.txt`). It's tokenized once and cached next to them.
Runs go to `$SCRATCH/continual-context-learning/runs/<run name>`, slurm logs to `$SCRATCH/continual-context-learning/slurm`.
wandb project: `continual-context-learning`.

## Running

Everything runs as sbatch jobs (never on the login node). Submit from the repo root. The job name becomes the run name
(plus the job id). `scripts/submit.sh` first copies the code to `$SCRATCH/continual-context-learning/code/<time>` and runs
the jobs from there, so editing the repo doesn't change queued or running jobs (`SBATCH_OPTS="--gres=gpu:1"`: any GPU):
```
SBATCH_OPTS="--gres=gpu:1" bash scripts/submit.sh <<'RUNS'
V6_parallel python train.py --window_size 32 --arch ttt_parallel
RUNS
sbatch --job-name=V1_e2e scripts/job.sh python train.py --arch ttt_e2e --window_size 32
sbatch --job-name=SWA32 scripts/job.sh python train.py --arch transformer --window_size 32
bash scripts/submit_variants.sh            # all the variants + the notebook checkpoints
SBATCH_OPTS="--gres=gpu:1 --time=1:00:00" bash scripts/submit.sh <<< "tests bash scripts/run_tests.sh"
python scripts/summarize_results.py        # the results table (only reads files)
```
The defaults of `train.py` are the notebooks':
- 5000 steps, batch 32, seq_len 256
- AdamW lr 1e-3 with betas (0.9, 0.95), clip 1
- 10% warmup then cosine
- seed 69

Pass `--window_size 32` for every TTT model. A run is resumed from its `ckpt.pt` (saved every 500 steps) when the same
command runs again. That happens automatically after a preemption on the `long` partition (the job is requeued).

The variants:

| run | command |
|---|---|
| V0 | `--arch ttt_naive --window_size 32` |
| V1 | `--arch ttt_e2e --window_size 32` |
| V2 | `--arch ttt_truncated --window_size 32` |
| V5 | `--arch ttt_truncated --window_size 32 --meta_steps 4` |
| V4 | `--arch ttt_one_step --window_size 32` (`--source_offset k`: the step of chunk t − k, default 3) |
| V3 | `--arch ttt_one_step --window_size 32 --exact` |
| V6 | `--arch ttt_parallel --window_size 32` (`--exact`: through the steps) |
| V7 | `--arch ttt_picard --window_size 32 --picard_iters K` (K = 1 is V6, K = 15 has V2's loss and gradient) |
| V8 | `--arch ttt_parallel_mixed --window_size 32 --meta_steps 2` |
| V10 | `--arch ttt_parallel_keys --window_size 32` |
| hybrid | any arch + `--finish_arch ttt_e2e --finish_steps 500`: the last 500 steps with TTT-E2E's objective |
| C2 / C4 / C6 / C7 / C8 / C10 | `--arch ttt_truncated_other_seq` / `ttt_one_step_other_seq` / `ttt_parallel_other_seq` / `ttt_picard_other_seq` / `ttt_parallel_mixed_other_seq` / `ttt_parallel_keys_other_seq` (+ the options of the variant) |

What gets logged to wandb:
- every step: train loss, lr, gradient norm, step time, tokens/s, peak memory
- every 50 steps: validation loss on 10 fixed batches. For every TTT model this is with the real test-time TTT (not the
  variant's training objective), like the notebooks, so the curves of all variants are comparable.
- at the end, on 40 fixed batches:
  - the loss and the loss per position
  - for TTT: the same with test-time lr × 0 (TTT off), × 0.5 and × 2
  - a generated sample

`results.json` in the run dir has all of it.
