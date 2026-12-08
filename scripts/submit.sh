#!/bin/bash
# submit runs, one sbatch job each, all from one frozen copy of the code (later edits don't change runs that are pending or
# get requeued). reads lines "<name> <command...>" from stdin, # for comments. extra sbatch options in $SBATCH_OPTS, e.g.
#   SBATCH_OPTS="--gres=gpu:1" bash scripts/submit.sh <<< "V1_e2e python train.py --arch ttt_e2e --window_size 32"
set -e
cd "$(dirname "$0")/.."
snap=$SCRATCH/continual-context-learning/code/$(date +%Y%m%d-%H%M%S)-$$ # (pid: two submits in the same second get two dirs)
mkdir -p $snap && rsync -a --exclude .venv --exclude .git --exclude __pycache__ ./ $snap/ && ln -s $PWD/.venv $snap/.venv
cd $snap
echo "code: $snap"
while read -r name cmd; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    cmd=${cmd%%#*} # (drop a comment at the end of the line)
    echo "$name: $(sbatch --parsable --job-name=$name $SBATCH_OPTS scripts/job.sh $cmd)"
done
