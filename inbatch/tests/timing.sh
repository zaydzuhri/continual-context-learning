#!/bin/bash
# step time and peak memory of the training steps (validation excluded), compiled, all linear weights plastic: plain
# training, two-pass in-batch learning (keys), and the bucket objective without and with per-unit step sizes and with a
# quarter of every group writing. e.g.:
#   SBATCH_OPTS="--gres=gpu:1 --constraint=80gb --time=1:00:00" bash scripts/submit.sh <<< "timing_384 bash inbatch/tests/timing.sh 384 6 6"
# (arguments: width, heads, layers, batch size (64), window length (256))
set -u
C=$1; H=$2; L=$3; B=${4:-64}; T=${5:-256}
OUT=$SCRATCH/continual-context-learning/inbatch_smoke-${SLURM_JOB_ID:-local}
tok="--data_name pycode_tok --embed_size $C --head_num $H --layer_num $L --batch_size $B --seq_len $T --steps 60 --val_interval 1000 --log_interval 10 --ckpt_interval 1000 --out_dir $OUT --wandb_mode disabled --no_eval --group_by file"
all="--plastic_blocks $L --plastic_attention"
for args in "--objective plain $all --fast_plain" "--objective inbatch $all" "--objective bucket $all" \
            "--objective bucket $all --unit_eta" "--objective bucket $all --unit_eta --write_frac 0.25"; do
    name=$(echo $args | tr ' ' '_' | tr -d '-')
    python -m inbatch.train $tok $args --run_name $name 2>&1 | grep -E "Error|error|Traceback" | tail -3
    echo "$C x $L, batch $B x $T | $args | $(grep -oE '"mean_step_time": [0-9.]+|"peak_mem[a-z_]*": [0-9.]+' $OUT/$name/results.json | tr '\n' ' ')"
done
