#!/bin/bash
# the runs of in-batch learning (docs/IN_BATCH_LEARNING.md section 7). submit a subset with e.g.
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
