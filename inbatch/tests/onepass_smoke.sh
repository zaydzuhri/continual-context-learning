#!/bin/bash
# one-pass in-batch learning: the float64 check, then 60-step runs on the token data (step time and memory, against plain
# and the two-pass objective). from the repo root:
#   SBATCH_OPTS="--gres=gpu:1 --constraint=40gb|80gb --time=0:40:00" bash scripts/submit.sh <<< "onepass_test bash inbatch/tests/onepass_smoke.sh"
set -u
python -m inbatch.tests.check_onepass
SMOKE=$SCRATCH/continual-context-learning/inbatch_smoke-${SLURM_JOB_ID:-local}
tok="--data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64 --steps 60 --val_interval 20 --log_interval 10 --ckpt_interval 1000 --out_dir $SMOKE --wandb_mode disabled --no_eval"
for args in "--objective onepass" "--objective onepass --onepass_rounds 2" "--objective onepass --onepass_keys --onepass_unrel 0.5" \
            "--objective onepass --stream" "--objective onepass --stream --onepass_keys --onepass_unrel 0.5" \
            "--objective plain --stream" "--objective onepass --plastic_blocks 6 --plastic_attention" \
            "--objective onepass --stream --plastic_blocks 6 --plastic_attention" "--objective plain" "--objective inbatch"; do
    name=$(echo $args | tr ' ' '_' | tr -d '-')
    echo "===== $args"
    python -m inbatch.train $tok $args --run_name $name 2>&1 | grep -E "^step|Error|error|Traceback" | tail -4
    grep -E "mean_step_time|peak_mem" $SMOKE/$name/results.json
done
