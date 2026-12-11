#!/bin/bash
# the runs of in-batch learning (the first ones from docs/HANDOFF_IN_BATCH_LEARNING.md section 7). submit a subset with e.g.
#   grep -E "^M[01]_" inbatch/runs.sh | bash scripts/submit.sh
# (lines "<name> <command>"; names <config>_s<seed>, inbatch/summarize.py averages the seeds of a config)
# Phase 1: the main comparison, 3 seeds. M0 and M1_file with the same seed see exactly the same batches
M0_plain_s1   python -m inbatch.train --objective plain --seed 1
M0_plain_s2   python -m inbatch.train --objective plain --seed 2
M0_plain_s3   python -m inbatch.train --objective plain --seed 3
M1_file_s1    python -m inbatch.train --objective inbatch --group_by file --seed 1
M1_file_s2    python -m inbatch.train --objective inbatch --group_by file --seed 2
M1_file_s3    python -m inbatch.train --objective inbatch --group_by file --seed 3
M1_random_s1  python -m inbatch.train --objective inbatch --group_by random --seed 1
M1_random_s2  python -m inbatch.train --objective inbatch --group_by random --seed 2
M1_random_s3  python -m inbatch.train --objective inbatch --group_by random --seed 3
# compute-matched baseline: M1's step is 0.222 s vs M0's 0.061 s (RTX 8000, smoke runs), so 5000 x 3.6 = 18000 steps
M0_plain_long_s1 python -m inbatch.train --objective plain --steps 18000 --seed 1
# Phase 2: ablations of M1_file, seed 1
A_fo_s1         python -m inbatch.train --objective inbatch --grad_mode first_order --seed 1
A_exact_s1      python -m inbatch.train --objective inbatch --grad_mode exact --seed 1
A_no_unrel_s1   python -m inbatch.train --objective inbatch --w_unrel 0 --seed 1
A_fixedG8_s1    python -m inbatch.train --objective inbatch --G_choices 8 --seed 1
A_mean_s1       python -m inbatch.train --objective inbatch --norm mean --seed 1
A_all_blocks_s1 python -m inbatch.train --objective inbatch --plastic_blocks 6 --seed 1
# Phase 2b (not in the handoff): does the frontier move when the in-batch terms dominate the loss? (M1_file, seed 1)
B_wplain0.25_s1 python -m inbatch.train --objective inbatch --w_plain 0.25 --seed 1
B_wplain0_s1    python -m inbatch.train --objective inbatch --w_plain 0 --seed 1
# Phase 3, 20k-step pair only (run although Phase 1 was not clearly positive: does the small effect grow with training?)
P3_M0_plain_20k_s1 python -m inbatch.train --objective plain --steps 20000 --seed 1
P3_M1_file_20k_s1  python -m inbatch.train --objective inbatch --group_by file --steps 20000 --seed 1
# follow-up of Phase 2: fixed G = 8 was the best ablation (1 seed): more seeds, and combined with exact meta-gradients
A_fixedG8_s2    python -m inbatch.train --objective inbatch --G_choices 8 --seed 2
A_fixedG8_s3    python -m inbatch.train --objective inbatch --G_choices 8 --seed 3
C_G8_exact_s1   python -m inbatch.train --objective inbatch --G_choices 8 --grad_mode exact --seed 1
C_G8_exact_s2   python -m inbatch.train --objective inbatch --G_choices 8 --grad_mode exact --seed 2
C_G8_exact_s3   python -m inbatch.train --objective inbatch --G_choices 8 --grad_mode exact --seed 3
# the group size trend (1 seed): fixed G = 4, fixed G = 16 (2 files per batch)
A_fixedG4_s1    python -m inbatch.train --objective inbatch --G_choices 4 --seed 1
A_fixedG16_s1   python -m inbatch.train --objective inbatch --G_choices 16 --seed 1
# the plain-loss control on the same batches as A_fixedG8 (4 files x 8 windows)
M0_G8_s1        python -m inbatch.train --objective plain --G_choices 8 --seed 1
# the best config so far (fixed G = 8, exact meta-gradients): its random-grouping control, and 20k steps
C_G8_exact_random_s1 python -m inbatch.train --objective inbatch --group_by random --G_choices 8 --grad_mode exact --seed 1
C_G8_exact_random_s2 python -m inbatch.train --objective inbatch --group_by random --G_choices 8 --grad_mode exact --seed 2
C_G8_exact_random_s3 python -m inbatch.train --objective inbatch --group_by random --G_choices 8 --grad_mode exact --seed 3
P3_C_G8_exact_20k_s1 python -m inbatch.train --objective inbatch --G_choices 8 --grad_mode exact --steps 20000 --seed 1
# a short in-batch phase on top of a plain-trained model (2000 steps, lr 3e-4, from P3_M0_plain_20k_s1), and its control
# (the same 2000 steps with the plain loss on the same batches). in-batch training costs 4.3x a plain step: is it cheaper
# to add plasticity at the end?
F_C2k_from_M0_20k_s1     python -m inbatch.train --objective inbatch --G_choices 8 --grad_mode exact --steps 2000 --lr 3e-4 --init /network/scratch/z/zuhriz/continual-context-learning/inbatch_runs/P3_M0_plain_20k_s1-12139962/model.pt --seed 1
F_plain2k_from_M0_20k_s1 python -m inbatch.train --objective plain --G_choices 8 --steps 2000 --lr 3e-4 --init /network/scratch/z/zuhriz/continual-context-learning/inbatch_runs/P3_M0_plain_20k_s1-12139962/model.pt --seed 1
# 20k steps: the M1_file lead grew with training (seed 1), so: seeds 2 and 3 of the pair and of C_G8_exact, and the
# random-grouping controls at 20k (seed 1)
P3_M0_plain_20k_s2   python -m inbatch.train --objective plain --steps 20000 --seed 2
P3_M0_plain_20k_s3   python -m inbatch.train --objective plain --steps 20000 --seed 3
P3_M1_file_20k_s2    python -m inbatch.train --objective inbatch --group_by file --steps 20000 --seed 2
P3_M1_file_20k_s3    python -m inbatch.train --objective inbatch --group_by file --steps 20000 --seed 3
P3_C_G8_exact_20k_s2 python -m inbatch.train --objective inbatch --G_choices 8 --grad_mode exact --steps 20000 --seed 2
P3_C_G8_exact_20k_s3 python -m inbatch.train --objective inbatch --G_choices 8 --grad_mode exact --steps 20000 --seed 3
P3_M1_random_20k_s1  python -m inbatch.train --objective inbatch --group_by random --steps 20000 --seed 1
P3_C_G8_exact_random_20k_s1 python -m inbatch.train --objective inbatch --group_by random --G_choices 8 --grad_mode exact --steps 20000 --seed 1
# last round: fixed G = 8 without exact gradients at 20k (which part of C matters with training), seeds 2-3 of the 20k
# random controls, and a 40k pair (does the lead keep growing?)
P3_A_fixedG8_20k_s1  python -m inbatch.train --objective inbatch --G_choices 8 --steps 20000 --seed 1
P3_A_fixedG8_20k_s2  python -m inbatch.train --objective inbatch --G_choices 8 --steps 20000 --seed 2
P3_A_fixedG8_20k_s3  python -m inbatch.train --objective inbatch --G_choices 8 --steps 20000 --seed 3
P3_M1_random_20k_s2  python -m inbatch.train --objective inbatch --group_by random --steps 20000 --seed 2
P3_M1_random_20k_s3  python -m inbatch.train --objective inbatch --group_by random --steps 20000 --seed 3
P3_C_G8_exact_random_20k_s2 python -m inbatch.train --objective inbatch --group_by random --G_choices 8 --grad_mode exact --steps 20000 --seed 2
P3_C_G8_exact_random_20k_s3 python -m inbatch.train --objective inbatch --group_by random --G_choices 8 --grad_mode exact --steps 20000 --seed 3
P4_M0_plain_40k_s1   python -m inbatch.train --objective plain --steps 40000 --seed 1
P4_M1_file_40k_s1    python -m inbatch.train --objective inbatch --group_by file --steps 40000 --seed 1
# bf16 + torch.compile + flash attention (2026-12-09), on Ampere or newer GPUs: the same seed-1 runs as M0_plain, M1_file and
# C_G8_exact, to check the speedups don't change the results
#   SBATCH_OPTS="--gres=gpu:1 --constraint=ampere|lovelace|hopper"
S_M0_plain_s1   python -m inbatch.train --objective plain --seed 1
S_M1_file_s1    python -m inbatch.train --objective inbatch --group_by file --seed 1
S_C_G8_exact_s1 python -m inbatch.train --objective inbatch --G_choices 8 --grad_mode exact --seed 1
# token data (2026-12-09): pycode_tok (scripts/make_pycode_tokens.py, DeepSeek-Coder tokenizer, 413M train tokens), model
# 384 x 6 layers (38.8M parameters with the embeddings), batch 64 x 256 tokens, 24k steps = 393M tokens (half of Chinchilla's
# 20 tokens per parameter, ~0.95 epochs). any 40 GB+ GPU with bf16:
#   SBATCH_OPTS="--gres=gpu:1 --constraint=40gb|80gb --time=8:00:00"   (A100 or better; the first three ran on any Ampere+ GPU)
T_M0_plain_s1   python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --objective plain --seed 1
T_M1_file_s1    python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --objective inbatch --group_by file --seed 1
T_C_G8_exact_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --objective inbatch --G_choices 8 --grad_mode exact --seed 1
# seeds 2-3, and the random-grouping controls (groups of windows from different random files)
T_M0_plain_s2   python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --objective plain --seed 2
T_M0_plain_s3   python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --objective plain --seed 3
T_M1_file_s2    python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --objective inbatch --group_by file --seed 2
T_M1_file_s3    python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --objective inbatch --group_by file --seed 3
T_C_G8_exact_s2 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --objective inbatch --G_choices 8 --grad_mode exact --seed 2
T_C_G8_exact_s3 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --objective inbatch --G_choices 8 --grad_mode exact --seed 3
T_M1_random_s1  python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --objective inbatch --group_by random --seed 1
T_C_G8_exact_random_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --objective inbatch --group_by random --G_choices 8 --grad_mode exact --seed 1

# names from here on say what the run is: <gradients>_<grouping>_<group size>_s<seed>, e.g. keys_file_mixG_s1 (keys gradients,
# same-file groups, group size drawn from 1, 2, 4, 8), exact_file_G8_s1 (exact gradients, same-file groups of 8),
# keys_random_mixG_s1 (random groups), plain_s1 (plain training). the T_ runs above were renamed that way on wandb
# (2026-12-09): T_M0_plain -> plain, T_M1_file -> keys_file_mixG, T_C_G8_exact -> exact_file_G8, T_M1_random ->
# keys_random_mixG, T_C_G8_exact_random -> exact_random_G8. their folders keep the T_ names

# 2026-12-09 evening. plain models with learned step sizes (the fair control for one step size for all 9 matrices): the
# plain weights frozen, only the 9 step sizes trained with the in-batch objective (1000 steps, from 0.001)
plain_learnedeta_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --init /network/scratch/z/zuhriz/continual-context-learning/inbatch_runs/T_M0_plain_s1-12152351/model.pt --train_eta_only --objective inbatch --grad_mode first_order --eta_init 0.001 --lr 0.02 --steps 1000 --seed 1
plain_learnedeta_s2 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --init /network/scratch/z/zuhriz/continual-context-learning/inbatch_runs/T_M0_plain_s2-12152884/model.pt --train_eta_only --objective inbatch --grad_mode first_order --eta_init 0.001 --lr 0.02 --steps 1000 --seed 2
plain_learnedeta_s3 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --init /network/scratch/z/zuhriz/continual-context-learning/inbatch_runs/T_M0_plain_s3-12152885/model.pt --train_eta_only --objective inbatch --grad_mode first_order --eta_init 0.001 --lr 0.02 --steps 1000 --seed 3

# twice as long (48k steps = 786M tokens, 0.8 epochs of pycode_tok_1b: scripts/extend_pycode_tokens.py, the same held-out
# files), one seed, evaluated on pycode_tok's held-out files and identifier counts (like the 24k runs). keys_file_G8 separates
# the base-loss cost of exact from that of the fixed group size 8. allblocks: the MLPs of all 6 blocks plastic
#   SBATCH_OPTS="--gres=gpu:1 --constraint=40gb|80gb --time=12:00:00"
plain_48k_s1             python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 48000 --seed 1 --objective plain
keys_file_mixG_48k_s1    python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 48000 --seed 1 --objective inbatch --group_by file
keys_file_G8_48k_s1      python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 48000 --seed 1 --objective inbatch --group_by file --G_choices 8
exact_file_G8_48k_s1     python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 48000 --seed 1 --objective inbatch --group_by file --G_choices 8 --grad_mode exact
keys_random_mixG_48k_s1  python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 48000 --seed 1 --objective inbatch --group_by random
keys_file_mixG_allblocks_48k_s1 python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 48000 --seed 1 --objective inbatch --group_by file --plastic_blocks 6
# controls for the 48k plain model (after it): learned step sizes for 3 and for all 6 blocks, and its evaluation with all
# 6 blocks plastic (one absolute step size)
plain_learnedeta_48k_s1           python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --init /network/scratch/z/zuhriz/continual-context-learning/inbatch_runs/plain_48k_s1-12156373/model.pt --train_eta_only --objective inbatch --grad_mode first_order --eta_init 0.001 --lr 0.02 --steps 1000 --seed 1
plain_learnedeta_allblocks_48k_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --init /network/scratch/z/zuhriz/continual-context-learning/inbatch_runs/plain_48k_s1-12156373/model.pt --train_eta_only --plastic_blocks 6 --objective inbatch --grad_mode first_order --eta_init 0.001 --lr 0.02 --steps 1000 --seed 1
eval_plain_48k_allblocks          python -m inbatch.evaluate --run_dir /network/scratch/z/zuhriz/continual-context-learning/inbatch_runs/plain_48k_s1-12156373 --data_name pycode_tok --plastic_blocks 6 --out eval_allblocks.json
# the same step-size-only training (same-file groups) on in-batch models: on the random-group models it makes the random
# control comparable to plain_learnedeta (their own step sizes were learned on random groups), on keys_file_mixG it checks
# that 1000 steps of step-size-only training find step sizes as good as the ones learned during the full training
keys_random_mixG_relearned_eta_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --train_eta_only --objective inbatch --grad_mode first_order --eta_init 0.001 --lr 0.02 --steps 1000 --seed 1 --init /network/scratch/z/zuhriz/continual-context-learning/inbatch_runs/T_M1_random_s1-12152891/model.pt
exact_random_G8_relearned_eta_s1  python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --train_eta_only --objective inbatch --grad_mode first_order --eta_init 0.001 --lr 0.02 --steps 1000 --seed 1 --init /network/scratch/z/zuhriz/continual-context-learning/inbatch_runs/T_C_G8_exact_random_s1-12152892/model.pt
keys_file_mixG_relearned_eta_s1   python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --train_eta_only --objective inbatch --grad_mode first_order --eta_init 0.001 --lr 0.02 --steps 1000 --seed 1 --init /network/scratch/z/zuhriz/continual-context-learning/inbatch_runs/T_M1_file_s1-12152352/model.pt
# plain training on exactly the batches of the in-batch runs (same seed, grouping and group sizes), so that every data
# order has a plain run: is a base loss difference from the batches (files per batch: 64 with random groups, 30 on average
# with same-file groups of 1-8, 8 with same-file groups of 8) or from the in-batch objective? plain_48k_s1 already has the
# batches of keys_file_mixG_48k_s1
plain_random_mixG_48k_s1 python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 48000 --seed 1 --objective plain --group_by random
plain_file_G8_48k_s1     python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 48000 --seed 1 --objective plain --group_by file --G_choices 8

# 2026-12-09 night. the attention projections (query, key, value, o) take the step too, in all 6 blocks, besides the MLPs
# (--plastic_attention). keys, same-file groups of 1-8, seed 1: the 24k run has the batches of T_M0_plain_s1 and
# T_M1_file_s1, the 48k run those of plain_48k_s1 and keys_file_mixG_allblocks_48k_s1 (all 6 MLPs, no attention).
# controls: the plain models with learned step sizes for the same matrices
#   SBATCH_OPTS="--gres=gpu:1 --constraint=40gb|80gb --time=12:00:00"
keys_file_mixG_allblocks_attn_s1     python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --objective inbatch --group_by file --seed 1 --plastic_blocks 6 --plastic_attention
keys_file_mixG_allblocks_attn_48k_s1 python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 48000 --seed 1 --objective inbatch --group_by file --plastic_blocks 6 --plastic_attention
plain_learnedeta_allblocks_attn_s1     python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --init /network/scratch/z/zuhriz/continual-context-learning/inbatch_runs/T_M0_plain_s1-12152351/model.pt --train_eta_only --plastic_blocks 6 --plastic_attention --objective inbatch --grad_mode first_order --eta_init 0.001 --lr 0.02 --steps 1000 --seed 1
plain_learnedeta_allblocks_attn_48k_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --init /network/scratch/z/zuhriz/continual-context-learning/inbatch_runs/plain_48k_s1-12156373/model.pt --train_eta_only --plastic_blocks 6 --plastic_attention --objective inbatch --grad_mode first_order --eta_init 0.001 --lr 0.02 --steps 1000 --seed 1
# one-pass in-batch learning (docs/ONE_PASS_IN_BATCH_LEARNING.md), 24k steps, seed 1, top 3 MLPs unless noted.
# within a training step (the same batches as T_M0_plain_s1 and T_M1_file_s1)
onepass_file_mixG_s1          python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --group_by file
onepass_halves_file_mixG_s1   python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --group_by file --onepass_rounds 2
onepass_keys_file_mixG_s1     python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --group_by file --onepass_keys
onepass_unrel_file_mixG_s1    python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --group_by file --onepass_unrel 0.5
onepass_file_mixG_allblocks_attn_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --group_by file --plastic_blocks 6 --plastic_attention
# across training steps (streams), and the plain control on the same batches
onepass_stream_mixG_s1        python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --stream
plain_stream_mixG_s1          python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective plain --stream
plain_stream_learnedeta_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --init /network/scratch/z/zuhriz/continual-context-learning/inbatch_runs/plain_stream_mixG_s1-12161825/model.pt --train_eta_only --objective inbatch --grad_mode first_order --eta_init 0.001 --lr 0.02 --steps 1000 --seed 1
onepass_halves_keys_unrel_file_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --group_by file --onepass_rounds 2 --onepass_keys --onepass_unrel 0.5
onepass_halves_file_mixG_allblocks_attn_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --group_by file --onepass_rounds 2 --plastic_blocks 6 --plastic_attention
onepass_halves_file_mixG_s2 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 2 --objective onepass --group_by file --onepass_rounds 2
onepass_halves_file_mixG_s3 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 3 --objective onepass --group_by file --onepass_rounds 2
onepass_stream_drop0.2_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --stream --onepass_drop 0.2
onepass_stream_drop0.4_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --stream --onepass_drop 0.4
onepass_stream_keys_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --stream --onepass_keys
onepass_stream_keys_drop0.2_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --stream --onepass_keys --onepass_drop 0.2
onepass_halves_keys_file_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --group_by file --onepass_rounds 2 --onepass_keys
onepass_halves_file_mixG_48k_s1 python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 48000 --seed 1 --objective onepass --group_by file --onepass_rounds 2
onepass_halves_file_mixG_allblocks_48k_s1 python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 48000 --seed 1 --objective onepass --group_by file --onepass_rounds 2 --plastic_blocks 6
onepass_stream_staleness_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --stream --staleness_every 250 --no_eval
onepass_halves_attnform_file_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --group_by file --onepass_rounds 2 --onepass_form attention
onepass_write1_attnform_file_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --group_by file --onepass_rounds 2 --onepass_write 1 --onepass_form attention
onepass_stream_half_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --stream --onepass_write half --staleness_every 250
onepass_stream_write1_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --stream --onepass_write 1 --staleness_every 250
onepass_halves_file_G8_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --group_by file --G_choices 8 --onepass_rounds 2
onepass_write1_file_G8_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --group_by file --G_choices 8 --onepass_rounds 2 --onepass_write 1
onepass_halves_file_G8_48k_s1 python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 48000 --seed 1 --objective onepass --group_by file --G_choices 8 --onepass_rounds 2
w768_plain_s1 python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 768 --head_num 12 --layer_num 12 --batch_size 64 --steps 24000 --seed 1 --group_by file --objective plain
w768_keys_file_mixG_s1 python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 768 --head_num 12 --layer_num 12 --batch_size 64 --steps 24000 --seed 1 --group_by file --objective inbatch
w768_onepass_halves_attnform_file_mixG_s1 python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 768 --head_num 12 --layer_num 12 --batch_size 64 --steps 24000 --seed 1 --group_by file --objective onepass --onepass_rounds 2 --onepass_form attention
# (cancelled: every row started its group at the same step; fixed in data.StreamSampler) onepass_stream_half_G8_lockstep_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --stream --onepass_write half --G_choices 8
# (cancelled: every row started its group at the same step; fixed in data.StreamSampler) onepass_stream_half_G16_lockstep_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --stream --onepass_write half --G_choices 16
onepass_stream_half_G8_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --stream --onepass_write half --G_choices 8
onepass_stream_half_G16_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --objective onepass --stream --onepass_write half --G_choices 16
onepass_halves_file_G8_s2 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --objective onepass --seed 2 --group_by file --G_choices 8 --onepass_rounds 2
onepass_halves_file_G8_s3 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --objective onepass --seed 3 --group_by file --G_choices 8 --onepass_rounds 2
onepass_stream_half_mixG_s2 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --objective onepass --seed 2 --stream --onepass_write half
onepass_stream_half_mixG_s3 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --objective onepass --seed 3 --stream --onepass_write half
w768_plain_learnedeta_s1 python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 768 --head_num 12 --layer_num 12 --batch_size 64 --init /network/scratch/z/zuhriz/continual-context-learning/inbatch_runs/w768_plain_s1-12164387/model.pt --train_eta_only --objective inbatch --grad_mode first_order --eta_init 0.001 --lr 0.02 --steps 1000 --seed 1
onepass_halves_attnform_file_G8_allblocks_attn_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --group_by file --G_choices 8 --plastic_blocks 6 --plastic_attention --objective onepass --onepass_rounds 2 --onepass_form attention
keys_file_G8_allblocks_attn_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --group_by file --G_choices 8 --plastic_blocks 6 --plastic_attention --objective inbatch
w768_onepass_halves_attnform_file_G8_s1 python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 768 --head_num 12 --layer_num 12 --batch_size 64 --steps 24000 --seed 1 --group_by file --G_choices 8 --objective onepass --onepass_rounds 2 --onepass_form attention
onepass_halves_attnform_unrel0.25_file_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --group_by file --objective onepass --onepass_rounds 2 --onepass_form attention --onepass_unrel 0.25
onepass_halves_attnform_unrel0.5_file_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --group_by file --objective onepass --onepass_rounds 2 --onepass_form attention --onepass_unrel 0.5
# (cancelled: the unrelated term made halves worse at 384) w768_onepass_halves_attnform_unrel0.33_file_mixG_s1 python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 768 --head_num 12 --layer_num 12 --batch_size 64 --steps 24000 --seed 1 --group_by file --objective onepass --onepass_rounds 2 --onepass_form attention --onepass_unrel 0.33
keys_file_mixG_nounrel_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --objective inbatch --group_by file --seed 1 --w_unrel 0
onepass_halves_attnform_wread2_file_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --group_by file --objective onepass --onepass_rounds 2 --onepass_form attention --onepass_w_read 2
onepass_halves_attnform_wread4_file_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --group_by file --objective onepass --onepass_rounds 2 --onepass_form attention --onepass_w_read 4
onepass_halves_attnform_unrel0.5_wread2_file_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --group_by file --objective onepass --onepass_rounds 2 --onepass_form attention --onepass_unrel 0.5 --onepass_w_read 2
onepass_halves_attnform_unrelpass_file_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --group_by file --objective onepass --onepass_rounds 2 --onepass_form attention --onepass_unrel_pass
w768_onepass_halves_attnform_unrelpass_file_mixG_s1 python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 768 --head_num 12 --layer_num 12 --batch_size 64 --steps 24000 --seed 1 --group_by file --objective onepass --onepass_rounds 2 --onepass_form attention --onepass_unrel_pass
w768_keys_file_mixG_nounrel_s1 python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 768 --head_num 12 --layer_num 12 --batch_size 64 --steps 24000 --seed 1 --group_by file --objective inbatch --w_unrel 0
firstorder_file_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --group_by file --objective inbatch --grad_mode first_order
onepass_halves_attnform_keys_unrelpass_file_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --group_by file --objective onepass --onepass_rounds 2 --onepass_form attention --onepass_keys --onepass_unrel_pass
onepass_halves_attnform_keys_file_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --group_by file --objective onepass --onepass_rounds 2 --onepass_form attention --onepass_keys
onepass_halves_attnform_keys_unrel0.25_file_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --group_by file --objective onepass --onepass_rounds 2 --onepass_form attention --onepass_keys --onepass_unrel 0.25
onepass_halves_attnform_keys_unrel0.5_wread2_file_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --seed 1 --group_by file --objective onepass --onepass_rounds 2 --onepass_form attention --onepass_keys --onepass_unrel 0.5 --onepass_w_read 2
w768_onepass_halves_attnform_keys_unrelpass_file_mixG_s1 python -m inbatch.train --data_name pycode_tok_1b --eval_data_name pycode_tok --embed_size 768 --head_num 12 --layer_num 12 --batch_size 64 --steps 24000 --seed 1 --group_by file --objective onepass --onepass_rounds 2 --onepass_form attention --onepass_keys --onepass_unrel_pass

# 2026-12-10: in-batch learning across training steps (docs/ACROSS_STEPS_IN_BATCH_LEARNING.md). 384 x 6, all linear
# weights plastic, mixed group sizes, 24k steps. only the runs of the kept method and its comparisons; every other run
# of that day (and its code) is in $SCRATCH/continual-context-learning/archive/before_cleanup_2026-12-10
#   SBATCH_OPTS="--gres=gpu:1 --constraint=40gb|80gb --time=2:00:00 --exclude=cn-k001"
# two-pass keys without its plain term (the comparison; keys_file_mixG_allblocks_attn_s1 above is the one with it)
all_keys_file_mixG_noplain_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --group_by file --plastic_blocks 6 --plastic_attention --seed 1 --objective inbatch --w_plain 0
# the plain model (T_M0_plain_s1 above) with learned step sizes for all 42 plastic matrices, the base weights fixed
etaonly_all_plain_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --group_by file --plastic_blocks 6 --plastic_attention --init $SCRATCH/continual-context-learning/inbatch_runs/T_M0_plain_s1-12152351/model.pt --train_eta_only --objective inbatch --grad_mode first_order --eta_init 0.001 --lr 0.02 --steps 1000 --seed 1
# the bucket objective: halves, a quarter writing, per-unit step sizes, both
bucket_file_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --group_by file --plastic_blocks 6 --plastic_attention --objective bucket --seed 1
bucket_file_mixG_s2 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --group_by file --plastic_blocks 6 --plastic_attention --objective bucket --seed 2
bucket_file_mixG_s3 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --group_by file --plastic_blocks 6 --plastic_attention --objective bucket --seed 3
bucket_wfrac0.25_file_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --group_by file --plastic_blocks 6 --plastic_attention --objective bucket --write_frac 0.25 --seed 1
bucket_wfrac0.25_file_mixG_s2 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --group_by file --plastic_blocks 6 --plastic_attention --objective bucket --write_frac 0.25 --seed 2
bucket_wfrac0.25_file_mixG_s3 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --group_by file --plastic_blocks 6 --plastic_attention --objective bucket --write_frac 0.25 --seed 3
bucket_uniteta_file_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --group_by file --plastic_blocks 6 --plastic_attention --objective bucket --unit_eta --seed 1
bucket_uniteta_file_mixG_s2 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --group_by file --plastic_blocks 6 --plastic_attention --objective bucket --unit_eta --seed 2
bucket_uniteta_file_mixG_s3 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --group_by file --plastic_blocks 6 --plastic_attention --objective bucket --unit_eta --seed 3
bucket_uniteta_wfrac0.25_file_mixG_s1 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --group_by file --plastic_blocks 6 --plastic_attention --objective bucket --unit_eta --write_frac 0.25 --seed 1
bucket_uniteta_wfrac0.25_file_mixG_s2 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --group_by file --plastic_blocks 6 --plastic_attention --objective bucket --unit_eta --write_frac 0.25 --seed 2
bucket_uniteta_wfrac0.25_file_mixG_s3 python -m inbatch.train --data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 24000 --group_by file --plastic_blocks 6 --plastic_attention --objective bucket --unit_eta --write_frac 0.25 --seed 3
# stream evaluation with test-time decay of the fast weights (run dirs: <name>-<slurm job id>)
#   python -m inbatch.stream_eval --run_dir $SCRATCH/continual-context-learning/inbatch_runs/<run> --decays 1,0.95,0.9,0.8,0.6
# what the per-unit step sizes learn
#   python -m inbatch.unit_scale_stats --run_dir $SCRATCH/continual-context-learning/inbatch_runs/<run>
# step time and peak memory
timing_384 bash inbatch/tests/timing.sh 384 6 6
