#!/bin/bash
# one run on one GPU. submit from the repo root, the job name becomes the run name:
#   sbatch --job-name=V1_e2e scripts/job.sh python train.py --arch ttt_e2e --window_size 32
# long partition: preemptible, the job is requeued and train.py resumes from its last checkpoint (every 500 steps)
#SBATCH --partition=long
#SBATCH --gres=gpu:rtx8000:1
# (with --gres=gpu:1: no V100, the torch build for CUDA 13 has no kernels for Volta)
#SBATCH --constraint=turing|ampere|lovelace|hopper
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --output=/network/scratch/z/zuhriz/continual-context-learning/slurm/%x-%j.out
set -e
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONUNBUFFERED=1
echo "$(date) job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), restart ${SLURM_RESTART_COUNT:-0}: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec "$@"
