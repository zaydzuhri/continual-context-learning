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
