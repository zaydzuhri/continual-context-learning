#!/bin/bash
# all the checks of the repo, in one job (needs a GPU, ~20 min):
#   sbatch --job-name=tests --time=1:00:00 scripts/job.sh bash scripts/run_tests.sh
# 1. float64 checks of the variants, 2. the models against the notebooks / checkpoints / data, 3. a short training run of every
# architecture (logged to wandb, project continual-context-learning-tests), 4. resuming a run that was killed
set -u
SMOKE=$SCRATCH/continual-context-learning/smoke-$SLURM_JOB_ID
fail=0
python tests/check_variants.py || fail=1
python tests/check_models.py || fail=1
common="--steps 30 --val_interval 10 --eval_steps 2 --ckpt_interval 20 --out_dir $SMOKE --wandb_project continual-context-learning-tests"
for args in "transformer" "transformer --window_size 32" "ttt_e2e --window_size 32" "ttt_naive --window_size 32" \
            "ttt_truncated --window_size 32" "ttt_truncated_other_seq --window_size 32" "ttt_one_step --window_size 32" \
            "ttt_one_step --window_size 32 --exact" "ttt_one_step_other_seq --window_size 32" \
            "ttt_parallel --window_size 32" "ttt_parallel --window_size 32 --exact" "ttt_parallel_other_seq --window_size 32" \
            "ttt_picard --window_size 32" "ttt_picard_other_seq --window_size 32" \
            "ttt_parallel_mixed --window_size 32 --meta_steps 2" "ttt_parallel_mixed_other_seq --window_size 32 --meta_steps 2" \
            "ttt_parallel_keys --window_size 32" "ttt_parallel_keys_other_seq --window_size 32" \
            "ttt_parallel --window_size 32 --finish_arch ttt_e2e --finish_steps 10"; do
    name=$(echo $args | tr ' ' '_' | tr -d '-')
    echo "===== train.py --arch $args"
    python train.py --arch $args --run_name $name $common > $SMOKE.$name.log 2>&1 || { fail=1; echo "FAILED, see $SMOKE.$name.log"; }
    grep -E "^step|^eval|parameters" $SMOKE.$name.log
done
# resume: kill a run after its first checkpoint, run the same command again, it has to continue from the checkpoint
echo "===== resume"
resume="python train.py --arch ttt_naive --window_size 32 --run_name resume --steps 3000 --val_interval 500 --eval_steps 2
        --ckpt_interval 200 --out_dir $SMOKE --wandb_project continual-context-learning-tests"
timeout 90 $resume > $SMOKE.resume1.log 2>&1
ls $SMOKE/resume
$resume > $SMOKE.resume2.log 2>&1 || fail=1
grep "resumed from step" $SMOKE.resume2.log || { fail=1; echo "FAILED: did not resume"; }
grep "^eval" $SMOKE.resume2.log || { fail=1; echo "FAILED: did not finish"; }
[ $fail = 0 ] && echo "ALL TESTS OK" || echo "SOME TESTS FAILED"
exit $fail
