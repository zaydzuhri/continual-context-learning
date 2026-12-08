#!/bin/bash
# the runs of docs/HANDOFF_ONE_STEP.md and the references, one sbatch job each (5000 steps, like the notebooks), and one job
# that evaluates the notebook checkpoints (REF, SWA-32, V0, V1) the same way. from the repo root: bash scripts/submit_variants.sh
# (the first batch ran on rtx8000; any GPU type gives the same float32 math: SBATCH_OPTS="--gres=gpu:1")
cd "$(dirname "$0")/.."
bash scripts/submit.sh <<'RUNS'
# the references, retrained here so every run has the same init, seed and data order (the notebooks' data order differs)
REF_full    python train.py --arch transformer                                    # full attention
SWA32       python train.py --arch transformer --window_size 32
V0_naive    python train.py --window_size 32 --arch ttt_naive                     # no inner loop in training
V1_e2e      python train.py --window_size 32 --arch ttt_e2e                       # TTT-E2E
V2_fo       python train.py --window_size 32 --arch ttt_truncated                 # first-order (Reptile here)
C2          python train.py --window_size 32 --arch ttt_truncated_other_seq       # control for V2
V5_k4       python train.py --window_size 32 --arch ttt_truncated --meta_steps 4  # truncated: exact within 4 inner steps
V4_onestep  python train.py --window_size 32 --arch ttt_one_step                  # one-step, first-order, source chunk t-3
V4_off1     python train.py --window_size 32 --arch ttt_one_step --source_offset 1  # one-step from the previous chunk
V3_exact    python train.py --window_size 32 --arch ttt_one_step --exact          # one-step, exact
C4          python train.py --window_size 32 --arch ttt_one_step_other_seq        # control for V4
V6_parallel python train.py --window_size 32 --arch ttt_parallel                  # all earlier chunks' gradients at W_0, summed
V6_exact    python train.py --window_size 32 --arch ttt_parallel --exact          # same, exact meta-gradient
C6          python train.py --window_size 32 --arch ttt_parallel_other_seq        # control for V6
V7_K2       python train.py --window_size 32 --arch ttt_picard --picard_iters 2           # V6 + 1 picard iteration
V7_K4       python train.py --window_size 32 --arch ttt_picard --picard_iters 4           # V6 + 3 picard iterations
C7_K2       python train.py --window_size 32 --arch ttt_picard_other_seq --picard_iters 2 # control for V7_K2
V8_m1       python train.py --window_size 32 --arch ttt_parallel_mixed --meta_steps 1   # V6, exact through the step of the previous chunk
V8_m2       python train.py --window_size 32 --arch ttt_parallel_mixed --meta_steps 2   # V6, exact through the 2 most recent steps
V8_m4       python train.py --window_size 32 --arch ttt_parallel_mixed --meta_steps 4   # V6, exact through the 4 most recent steps
C8_m2       python train.py --window_size 32 --arch ttt_parallel_mixed_other_seq --meta_steps 2   # control for V8_m2
H6_500      python train.py --window_size 32 --arch ttt_parallel --finish_arch ttt_e2e --finish_steps 500    # V6, then the last 500 steps V1
H8_500      python train.py --window_size 32 --arch ttt_parallel_mixed --meta_steps 2 --finish_arch ttt_e2e --finish_steps 500
H8_1000     python train.py --window_size 32 --arch ttt_parallel_mixed --meta_steps 2 --finish_arch ttt_e2e --finish_steps 1000
C6_exact    python train.py --window_size 32 --arch ttt_parallel_other_seq --exact    # control for V6_exact (judged with --test_rule parallel)
H10_1000    python train.py --window_size 32 --arch ttt_parallel_keys --finish_arch ttt_e2e --finish_steps 1000
V10_keys    python train.py --window_size 32 --arch ttt_parallel_keys                 # V6, exact through the keys X_s of the steps
C10_keys    python train.py --window_size 32 --arch ttt_parallel_keys_other_seq       # control for V10
V9_K2_m4    python train.py --window_size 32 --arch ttt_picard_mixed --picard_iters 2 --meta_steps 4
V9_K2_m15   python train.py --window_size 32 --arch ttt_picard_mixed --picard_iters 2 --meta_steps 15   # every step exact
H6_1000     python train.py --window_size 32 --arch ttt_parallel --finish_arch ttt_e2e --finish_steps 1000   # V6, then the last 1000 steps V1
EVAL_notebooks bash scripts/eval_notebooks.sh
# equal wall-clock: about the ~60 min (rtx8000) of V1's 5000 steps, for the cheaper ones
WC_V6_25k   python train.py --window_size 32 --arch ttt_parallel --steps 25000 --val_interval 250
WC_V8m2_12k python train.py --window_size 32 --arch ttt_parallel_mixed --meta_steps 2 --steps 12500 --val_interval 250
WC_V6exact_12k python train.py --window_size 32 --arch ttt_parallel --exact --steps 12500 --val_interval 250   # judged with --test_rule parallel
WC_V10_20k  python train.py --window_size 32 --arch ttt_parallel_keys --steps 20000 --val_interval 250
WC_V0_50k   python train.py --window_size 32 --arch ttt_naive --steps 50000 --val_interval 500
# longer sequences: 32 chunks of 16 (batch 16, so the same tokens per step)
L512_V0     python train.py --seq_len 512 --batch_size 16 --window_size 32 --arch ttt_naive
L512_V1     python train.py --seq_len 512 --batch_size 16 --window_size 32 --arch ttt_e2e
L512_V6     python train.py --seq_len 512 --batch_size 16 --window_size 32 --arch ttt_parallel
L512_V7_K2  python train.py --seq_len 512 --batch_size 16 --window_size 32 --arch ttt_picard --picard_iters 2
L512_C6     python train.py --seq_len 512 --batch_size 16 --window_size 32 --arch ttt_parallel_other_seq
L512_V8_m2  python train.py --seq_len 512 --batch_size 16 --window_size 32 --arch ttt_parallel_mixed --meta_steps 2
# 64 chunks (batch 8; V1 takes ~3 h, submit with --time=8:00:00)
L1024_V0     python train.py --seq_len 1024 --batch_size 8 --window_size 32 --arch ttt_naive
L1024_V1     python train.py --seq_len 1024 --batch_size 8 --window_size 32 --arch ttt_e2e
L1024_V6     python train.py --seq_len 1024 --batch_size 8 --window_size 32 --arch ttt_parallel
L1024_V8_m2  python train.py --seq_len 1024 --batch_size 8 --window_size 32 --arch ttt_parallel_mixed --meta_steps 2
L1024_V6exact python train.py --seq_len 1024 --batch_size 8 --window_size 32 --arch ttt_parallel --exact   # judged with --test_rule parallel
L1024_C6     python train.py --seq_len 1024 --batch_size 8 --window_size 32 --arch ttt_parallel_other_seq
# second seed (init and data order; the evaluation batches are the same) of the baselines and the two main variants
S2_REF_full python train.py --seed 1 --arch transformer
S2_SWA32    python train.py --seed 1 --arch transformer --window_size 32
S2_V0       python train.py --seed 1 --window_size 32 --arch ttt_naive
S2_V1       python train.py --seed 1 --window_size 32 --arch ttt_e2e
S2_V6       python train.py --seed 1 --window_size 32 --arch ttt_parallel
S2_V10      python train.py --seed 1 --window_size 32 --arch ttt_parallel_keys
# long runs: 20k steps (~1.9 epochs of the training split; 5000 steps is ~0.47). V1 needs SBATCH_OPTS="--time=12:00:00"
LONG_REF_full python train.py --steps 20000 --val_interval 250 --arch transformer
LONG_SWA32    python train.py --steps 20000 --val_interval 250 --arch transformer --window_size 32
LONG_V0       python train.py --steps 20000 --val_interval 250 --window_size 32 --arch ttt_naive
LONG_V1       python train.py --steps 20000 --val_interval 250 --window_size 32 --arch ttt_e2e
LONG_V6       python train.py --steps 20000 --val_interval 250 --window_size 32 --arch ttt_parallel
LONG_V10      python train.py --steps 20000 --val_interval 250 --window_size 32 --arch ttt_parallel_keys
# the same comparison on another dataset (subtitles instead of code)
AS_V0       python train.py --data animesubs --window_size 32 --arch ttt_naive
AS_V1       python train.py --data animesubs --window_size 32 --arch ttt_e2e
AS_V6       python train.py --data animesubs --window_size 32 --arch ttt_parallel
AS_V10      python train.py --data animesubs --window_size 32 --arch ttt_parallel_keys
AS_C10      python train.py --data animesubs --window_size 32 --arch ttt_parallel_keys_other_seq
RUNS
