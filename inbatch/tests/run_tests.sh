#!/bin/bash
# all the checks of in-batch learning, in one job (needs a GPU). from the repo root:
#   SBATCH_OPTS="--gres=gpu:1 --time=1:00:00" bash scripts/submit.sh <<< "IB_tests bash inbatch/tests/run_tests.sh"
# 1. float64 exactness / gradient / leakage / sampler / deployment checks, 2. a 30-step run of every configuration
# (wandb project continual-context-learning-tests), one of them with the full evaluation, 3. resuming a killed run
set -u
DATA=$SCRATCH/continual-context-learning/data
SMOKE=$SCRATCH/continual-context-learning/inbatch_smoke-${SLURM_JOB_ID:-local}
fail=0
python -m inbatch.tests.check_exact --data_dir $DATA || fail=1
common="--steps 30 --val_interval 10 --log_interval 5 --ckpt_interval 20 --out_dir $SMOKE --wandb_project continual-context-learning-tests"
for args in "--objective plain" "--objective inbatch" "--group_by random" "--group_by package" "--grad_mode first_order" \
            "--grad_mode exact" "--w_unrel 0" "--G_choices 8" "--norm mean" "--plastic_blocks 6"; do
    name=$(echo $args | tr ' ' '_' | tr -d '-')
    echo "===== inbatch.train $args"
    python -m inbatch.train $args --run_name $name $common --no_eval > $SMOKE.$name.log 2>&1 || { fail=1; echo "FAILED, see $SMOKE.$name.log"; }
    grep -E "^step|parameters|Error|error" $SMOKE.$name.log
    grep -E "mean_step_time|peak_mem" $SMOKE/$name/results.json
done
# the token data (scripts/make_pycode_tokens.py) at the size of the new runs, every form of the step, the fused loss
tok="--data_name pycode_tok --embed_size 384 --head_num 6 --layer_num 6 --batch_size 64"
for args in "--objective plain" "--form chunkwise" "--form attention" "--form attention_naive" "--form copies" \
            "--grad_mode exact --G_choices 8" "--fused_loss" "--grad_mode exact --G_choices 8 --fused_loss" \
            "--plastic_blocks 6 --plastic_attention" "--plastic_blocks 6 --plastic_attention --grad_mode exact --G_choices 8" \
            "--plastic_attention --form attention"; do
    name=tok_$(echo $args | tr ' ' '_' | tr -d '-')
    echo "===== inbatch.train $tok $args"
    python -m inbatch.train $tok $args --run_name $name $common --no_eval > $SMOKE.$name.log 2>&1 || { fail=1; echo "FAILED, see $SMOKE.$name.log"; }
    grep -E "^step|parameters|Error|error" $SMOKE.$name.log
    grep -E "mean_step_time|peak_mem" $SMOKE/$name/results.json
done
echo "===== evaluation of a smoke model on the token data"
python -m inbatch.evaluate --run_dir $SMOKE/tok_form_chunkwise 2>&1 | grep -E "wrote|Error" || fail=1
python -c "
import json; e = json.load(open('$SMOKE/tok_form_chunkwise/eval.json'))
print('eta', e['eta']); print('base', e['base_tune'], e['base_report'])
r = e['report']['x1'].get('4')
print('x1 4', {k: round(r[k], 4) for k in ('same', 'unrel', 'pkg', 'ident', 'ident_shared')}, r['n_files'], r['n_ident_chars'])
" || fail=1
echo "===== evaluation of a smoke model"
/usr/bin/time -v python -m inbatch.evaluate --run_dir $SMOKE/objective_inbatch 2>&1 | grep -E "wrote|Elapsed|Maximum resident|Error" || fail=1
python -c "
import json; e = json.load(open('$SMOKE/objective_inbatch/eval.json'))
print('eta', e['eta']); print('base', e['base_tune'], e['base_report'])
for lab in ('x1', 'abs0.01', 'abs0.1'):
    for n in ('1', '4', '16'):
        r = e['report'][lab].get(n)
        if r: print(lab, n, {k: round(r[k], 4) for k in ('same', 'unrel', 'pkg', 'ident', 'ident_shared')}, r['n_files'], r['n_pkg_files'], r['n_ident_chars'])
print('composition x1', e['composition']['x1'])
" || fail=1
echo "===== resume"
resume="python -m inbatch.train --run_name resume --steps 3000 --val_interval 100 --ckpt_interval 50 --no_eval --out_dir $SMOKE --wandb_project continual-context-learning-tests"
timeout 120 $resume > $SMOKE.resume1.log 2>&1
ls $SMOKE/resume
$resume > $SMOKE.resume2.log 2>&1 || fail=1
grep "resumed from step" $SMOKE.resume2.log || { fail=1; echo "FAILED: did not resume"; }
[ $fail = 0 ] && echo "ALL TESTS OK" || echo "SOME TESTS FAILED"
exit $fail
