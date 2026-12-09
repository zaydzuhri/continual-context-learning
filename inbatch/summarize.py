# the results tables of in-batch learning, from the runs' eval.json / results.json (only reads files):
#   python -m inbatch.summarize [--runs_dir ...] [--names M0_plain M1_file ...]
# runs are named <config>_s<seed>-<job id>; the seeds of a config are averaged (mean +- std).
# step size selection (docs/IN_BATCH_LEARNING.md section 6), on the tune files, by the mean delta_same over n_A = 1, 2, 4, 8:
# - the plain model (M0, no trained eta): the best absolute eta; its delta_unrel there is the damage budget
# - in-batch models: the best trained-eta multiplier whose delta_unrel is within the budget of the M0 of the same seed
#   (no M0 of that seed: the mean budget). also reported: the best multiplier without the budget
# everything is then reported on the report files
import os
import re
import json
import glob
import argparse
import statistics

SCRATCH = os.environ.get('SCRATCH', '.')
SELECT_N = ('1', '2', '4', '8')


def load(runs_dir):
    runs = {}
    for d in sorted(glob.glob(os.path.join(runs_dir, '*'))):
        ev, rs = os.path.join(d, 'eval.json'), os.path.join(d, 'results.json')
        if not (os.path.exists(ev) and os.path.exists(rs)):
            continue
        name = os.path.basename(d)
        m = re.match(r'(.+)_s(\d+)(-\d+)?$', name)
        config, seed = (m.group(1), int(m.group(2))) if m else (re.sub(r'-\d+$', '', name), 0)
        runs[name] = {'config': config, 'seed': seed, 'eval': json.load(open(ev)), 'results': json.load(open(rs))}
    return runs


def sel_score(ev, split, lab, key):
    v = [ev[split][lab][n][key] for n in SELECT_N if n in ev[split][lab]]
    return sum(v) / len(v)


def select(runs):
    budgets = {}
    for name, r in runs.items():
        ev = r['eval']
        if r['results']['args']['objective'] == 'plain':
            labs = [l for l in ev['tune'] if l.startswith('abs')]
            best = min(labs, key=lambda l: sel_score(ev, 'tune', l, 'same'))
            r['chosen'] = r['free'] = best
            budgets[r['seed']] = sel_score(ev, 'tune', best, 'unrel')
    mean_budget = statistics.mean(budgets.values()) if budgets else float('inf')
    for name, r in runs.items():
        ev = r['eval']
        if r['results']['args']['objective'] == 'plain':
            continue
        labs = [l for l in ev['tune'] if l.startswith('x')]
        r['free'] = min(labs, key=lambda l: sel_score(ev, 'tune', l, 'same'))
        budget = budgets.get(r['seed'], mean_budget)
        ok = [l for l in labs if sel_score(ev, 'tune', l, 'unrel') <= budget]
        r['chosen'] = min(ok, key=lambda l: sel_score(ev, 'tune', l, 'same')) if ok else None
        r['budget'] = budget
    return budgets


def ms(v, fmt='{:+.4f}'):
    v = [x for x in v if x is not None and x == x]
    if not v:
        return ''
    if len(v) == 1:
        return fmt.format(v[0])
    return fmt.format(statistics.mean(v)) + ' ± ' + fmt.format(statistics.stdev(v)).lstrip('+')


def table(runs, configs, which='chosen'):
    lines = ['| config | seeds | base loss | setting | Δ_same | Δ_ident | Δ_pkg | Δ_unrel | s/step | GB |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for c in configs:
        rs = [r for r in runs.values() if r['config'] == c]
        if not rs:
            continue
        get = lambda r, k, n='4': r['eval']['report'][r[which]][n][k] if r[which] and n in r['eval']['report'][r[which]] else None
        lines.append(f"| {c} | {len(rs)} | {ms([r['eval']['base_report']['read'] for r in rs], '{:.4f}')} | "
                     f"{', '.join(sorted({str(r[which]) for r in rs}))} | {ms([get(r, 'same') for r in rs])} | "
                     f"{ms([get(r, 'ident') for r in rs])} | {ms([get(r, 'pkg') for r in rs])} | {ms([get(r, 'unrel') for r in rs])} | "
                     f"{ms([r['results']['mean_step_time'] for r in rs], '{:.3f}')} | {ms([r['results']['peak_mem_gb'] for r in rs], '{:.1f}')} |")
    return '\n'.join(lines)


def by_n(runs, configs, key, which='chosen'):
    ns = ('1', '2', '4', '8', '16')
    lines = [f'| config ({key}) | ' + ' | '.join(f'n_A={n}' for n in ns) + ' |', '|---|' + '---|' * len(ns)]
    for c in configs:
        rs = [r for r in runs.values() if r['config'] == c and r[which]]
        if rs:
            lines.append(f'| {c} | ' + ' | '.join(ms([r['eval']['report'][r[which]][n][key] for r in rs if n in r['eval']['report'][r[which]]])
                                                   for n in ns) + ' |')
    return '\n'.join(lines)


def composition(runs, configs, which='chosen'):
    lines = ['| config | k=1 | k=4: by steps ago 0, 1, 2, 3 | k=16: steps ago 0, 3, 7, 15 | unrel after k=1, 4, 16 |', '|---|---|---|---|---|']
    for c in configs:
        rs = [r for r in runs.values() if r['config'] == c and r[which]]
        if not rs:
            continue
        comp = lambda r, k: r['eval']['composition'][r[which]].get(str(k))
        k1 = ms([comp(r, 1)['same_by_steps_ago'][0] for r in rs])
        k4 = ' / '.join(ms([comp(r, 4)['same_by_steps_ago'][j] for r in rs]) for j in range(4))
        k16 = ' / '.join(ms([comp(r, 16)['same_by_steps_ago'][j] for r in rs]) for j in (0, 3, 7, 15))
        un = ' / '.join(ms([comp(r, k)['unrel'] for r in rs]) for k in (1, 4, 16))
        lines.append(f'| {c} | {k1} | {k4} | {k16} | {un} |')
    return '\n'.join(lines)


def tradeoff(runs, configs, n='4'):
    # every setting: delta_same and delta_unrel on the report files (mean over seeds)
    out = []
    for c in configs:
        rs = [r for r in runs.values() if r['config'] == c]
        if not rs:
            continue
        labs = list(rs[0]['eval']['report'])
        cells = []
        for l in labs:
            s = [r['eval']['report'][l][n]['same'] for r in rs if n in r['eval']['report'][l]]
            u = [r['eval']['report'][l][n]['unrel'] for r in rs if n in r['eval']['report'][l]]
            i = [r['eval']['report'][l][n]['ident'] for r in rs if n in r['eval']['report'][l]]
            cells.append(f'{l}: {statistics.mean(s):+.3f}/{statistics.mean(i):+.3f}/{statistics.mean(u):+.3f}')
        out.append(f'- {c} (same/ident/unrel, n_A={n}): ' + ', '.join(cells))
    return '\n'.join(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--runs_dir', default=os.path.join(SCRATCH, 'continual-context-learning', 'inbatch_runs'))
    p.add_argument('--configs', nargs='*', default=None)
    a = p.parse_args()
    runs = load(a.runs_dir)
    budgets = select(runs)
    configs = a.configs or sorted({r['config'] for r in runs.values()})
    print('damage budgets (M0 delta_unrel at its chosen eta, tune):', {k: round(v, 4) for k, v in budgets.items()})
    for name, r in sorted(runs.items()):
        print(f"  {name}: chosen {r['chosen']}, free {r['free']}, eta {[round(e, 3) for e in r['eval']['eta']]}")
    print('\n## At the chosen step size (report files, n_A = 4)\n')
    print(table(runs, configs))
    print('\n## At the best step size without the damage budget (report files, n_A = 4)\n')
    print(table(runs, configs, 'free'))
    for key in ('same', 'ident', 'pkg', 'unrel'):
        print(f'\n## Δ_{key} vs n_A (report files, chosen step size)\n')
        print(by_n(runs, configs, key))
    print('\n## Composition (report files, 4 write windows per file, chosen step size)\n')
    print(composition(runs, configs))
    print('\n## Every step size (report files)\n')
    print(tradeoff(runs, configs))
