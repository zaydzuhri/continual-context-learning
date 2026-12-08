# the validation loss (with test-time TTT, 10 fixed batches) of runs at the same training steps, as a markdown table, from the
# slurm logs ("step N: loss .., val .."). reads files only, fine on the login node:
#   python scripts/val_curves.py V0_naive-12120377 V1_e2e-12120378 ... [--steps 500,1000,2000,3000,4000,4999]
import os
import re
import argparse

SCRATCH = os.environ.get('SCRATCH', '.')
p = argparse.ArgumentParser()
p.add_argument('runs', nargs='+')
p.add_argument('--steps', default='500,1000,1500,2000,3000,4000,4999')
p.add_argument('--slurm_dir', default=os.path.join(SCRATCH, 'continual-context-learning', 'slurm'))
args = p.parse_args()

steps = [int(s) for s in args.steps.split(',')]
vals = {}
for run in args.runs:
    vals[run] = {}
    for line in open(os.path.join(args.slurm_dir, run + '.out')):
        m = re.match(r'step (\d+): loss \S+, val (\S+),', line)
        if m:
            vals[run][int(m.group(1))] = float(m.group(2)) # (a requeued run logs some steps twice: the last one counts)
names = [r.rsplit('-', 1)[0] for r in args.runs]
print('| step | ' + ' | '.join(names) + ' |')
print('|---|' + '---|' * len(names))
for s in steps:
    print(f'| {s} | ' + ' | '.join(f'{vals[r][s]:.4f}' if s in vals[r] else '' for r in args.runs) + ' |')
