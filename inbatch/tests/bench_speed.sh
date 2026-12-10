#!/bin/bash
# speed of the training step with and without bf16 + torch.compile + flash attention, on one GPU (needs Ampere or newer
# for flash attention and bf16). from the repo root:
#   SBATCH_OPTS="--gres=gpu:1 --constraint=ampere|lovelace|hopper --time=1:00:00" bash scripts/submit.sh <<< "IB_bench bash inbatch/tests/bench_speed.sh"
set -u
OUT=$SCRATCH/continual-context-learning/inbatch_bench-${SLURM_JOB_ID:-local}
common="--steps 300 --val_interval 1000 --log_interval 1000 --ckpt_interval 1000 --no_eval --wandb_mode disabled --out_dir $OUT"
for cfg in "plain:--objective plain" "M1_file:--objective inbatch" "C_G8_exact:--objective inbatch --G_choices 8 --grad_mode exact"; do
    name=${cfg%%:*}; args=${cfg#*:}
    for speed in "fp32:--no_amp --no_compile" "bf16:--no_compile" "bf16_compile:"; do
        tag=${speed%%:*}; sargs=${speed#*:}
        python -m inbatch.train $args $sargs $common --run_name ${name}_$tag > $OUT.${name}_$tag.log 2>&1 || echo "FAILED ${name}_$tag, see $OUT.${name}_$tag.log"
        python -c "
import json; r = json.load(open('$OUT/${name}_$tag/results.json'))
print(f\"{'${name}':12s} {'$tag':13s} {r['mean_step_time']:.4f} s/step  peak {r['peak_mem_gb']:.1f} GB  val {r['val']}\")" 2>/dev/null
    done
done
