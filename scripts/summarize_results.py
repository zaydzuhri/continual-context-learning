# the results of all finished runs (runs/*/results.json) and checkpoint evaluations (evals/*.json) as a markdown table, with the
# fraction of TTT-E2E's gain recovered on the last quarter of the positions: F = (L(V0) - L(x)) / (L(V0) - L(V1)), at the training
# ttt_lr (F), and with every model at its own best test-time ttt_lr of the sweep (F best: V0 is much better at 0.5x than at 1x).
# R is the same fraction for recall: (r(V0) - r(x)) / (r(V0) - r(V1)), r = the loss on the second copy of the passage.
#   python scripts/summarize_results.py [--v0 V0_naive --v1 V1_e2e]      (reads files only, fine on the login node)
import os
import json
import glob
import argparse

SCRATCH = os.environ.get('SCRATCH', '.')
p = argparse.ArgumentParser()
p.add_argument('--root', default=os.path.join(SCRATCH, 'continual-context-learning'))
p.add_argument('--v0', default='V0_naive', help='run name prefix of V0')
p.add_argument('--v1', default='V1_e2e', help='run name prefix of V1')
args = p.parse_args()

rows = {}
for f in glob.glob(os.path.join(args.root, 'runs', '*', 'results.json')):
    r = json.load(open(f))
    rows[os.path.basename(os.path.dirname(f))] = r
for f in glob.glob(os.path.join(args.root, 'evals', '*.json')):
    r = json.load(open(f))
    rows[os.path.basename(f)[:-5]] = r


def best_lq(e):
    return min(r['last_quarter'] for r in e.values())


def find(prefix, best=False):
    names = [k for k in rows if k == prefix or k.startswith(prefix + '-')]
    if not names:
        return None
    e = rows[names[0]]['eval']
    return best_lq(e) if best else e['main']['last_quarter']


def find_recall(prefix):
    names = [k for k in rows if k == prefix or k.startswith(prefix + '-')]
    return rows[names[0]]['eval']['main'].get('recall_second') if names else None


def frac(l0, l1, l):
    return f"{(l0 - l) / (l0 - l1):.2f}" if l0 is not None and l1 is not None and l0 != l1 else ''


l0, l1 = find(args.v0), find(args.v1)
b0, b1 = find(args.v0, True), find(args.v1, True)
r0, r1 = find_recall(args.v0), find_recall(args.v1)
print(f'V0 = {args.v0}: {l0} (best lr {b0}), V1 = {args.v1}: {l1} (best lr {b1})\n')
print('| run | arch | loss | last quarter | F | TTT off (last q.) | best test lr (last q.) | F best | recall 1st → 2nd | R | s/step | GB | GPU |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|')


def gpu(name):
    # the GPU of the run, from the second line of its slurm log (nvidia-smi), if there is one
    try:
        with open(os.path.join(args.root, 'slurm', name + '.out')) as f:
            f.readline()
            return f.readline().split(',')[0].replace('NVIDIA ', '').replace('Quadro ', '')
    except (OSError, IndexError):
        return ''


for name in sorted(rows, key=lambda k: rows[k]['eval']['main']['last_quarter'], reverse=True):
    r = rows[name]
    e = r['eval']
    m = e['main']
    a = r['args']
    arch = a['arch']
    if arch.startswith('ttt_truncated') and a.get('meta_steps', 1) != 1:
        arch += f" k={a['meta_steps']}"
    if arch.startswith('ttt_parallel_mixed'):
        arch += f" m={a.get('meta_steps')}"
    if a.get('source_offset') is not None:
        arch += f" o={a['source_offset']}"
    if arch.startswith('ttt_picard'):
        arch += f" K={a.get('picard_iters')}"
    if a.get('exact'):
        arch += ' exact'
    if a.get('test_rule') == 'parallel':
        arch += ' (parallel test rule)'
    if a.get('finish_arch'):
        arch += f" + {a['finish_steps']} steps of {a['finish_arch']}"
    if a.get('seq_len', 256) != 256:
        arch += f" (seq_len {a['seq_len']}: compare with --v0/--v1 of the same length)"
    F = frac(l0, l1, m['last_quarter'])
    Fb = frac(b0, b1, best_lq(e)) if 'ttt_off' in e else ''
    off = f"{e['ttt_off']['last_quarter']:.4f}" if 'ttt_off' in e else ''
    best = min(e, key=lambda k: e[k]['last_quarter'])
    best = f"{e[best]['last_quarter']:.4f} ({best})" if 'ttt_off' in e else ''
    rec = f"{m['recall_first']:.3f} → {m['recall_second']:.3f}" if 'recall_first' in m else ''
    R = frac(r0, r1, m['recall_second']) if 'ttt_off' in e and r0 is not None else ''
    t = f"{r['mean_step_time']:.3f}" if r.get('mean_step_time') else ''
    gb = f"{r['peak_mem_gb']:.1f}" if r.get('peak_mem_gb') else ''
    print(f"| {name} | {arch} | {m['loss']:.4f} | {m['last_quarter']:.4f} | {F} | {off} | {best} | {Fb} | {rec} | {R} | {t} | {gb} | {gpu(name)} |")
