#!/bin/bash
# step time of one-pass in-batch learning against plain training and the two-pass objective, at a larger model size
# (60-step runs on the token data, no evaluation). from the repo root, e.g. for 768 x 12:
#   SBATCH_OPTS="--gres=gpu:1 --constraint=80gb --time=1:00:00" bash scripts/submit.sh <<< "timing_768 bash inbatch/tests/onepass_timing.sh 768 12 12"
# (arguments: width, heads, layers, batch size (64), window length (256))
set -u
C=$1; H=$2; L=$3; B=${4:-64}; T=${5:-256}
OUT=$SCRATCH/continual-context-learning/inbatch_smoke-${SLURM_JOB_ID:-local}
tok="--data_name pycode_tok --embed_size $C --head_num $H --layer_num $L --batch_size $B --seq_len $T --steps 60 --val_interval 1000 --log_interval 10 --ckpt_interval 1000 --out_dir $OUT --wandb_mode disabled --no_eval --group_by file"
all="--plastic_blocks $L --plastic_attention"
for args in "--objective plain" "--objective onepass --onepass_rounds 2" "--objective onepass" "--objective onepass --stream" "--objective inbatch" \
            "--objective onepass --onepass_rounds 2 $all" "--objective onepass $all" "--objective onepass --stream $all" "--objective inbatch $all"; do
    name=$(echo $args | tr ' ' '_' | tr -d '-')
    python -m inbatch.train $tok $args --run_name $name 2>&1 | grep -E "Error|error|Traceback" | tail -3
    echo "$C x $L, batch $B x $T | $args | $(grep -oE '"mean_step_time": [0-9.]+|"peak_mem[a-z_]*": [0-9.]+' $OUT/$name/results.json | tr '\n' ' ')"
done
