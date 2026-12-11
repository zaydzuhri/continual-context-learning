# the results tables of in-batch learning, from the runs' eval.json / results.json (only reads files):
#   python -m inbatch.summarize [--runs_dir ...] [--names M0_plain M1_file ...]
# runs are named <config>_s<seed>-<job id>; the seeds of a config are averaged (mean +- std).
# step size selection (docs/IN_BATCH_LEARNING.md section 10), on the tune files, by the mean delta_same over n_A = 1, 2, 4, 8:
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


def load(runs_dir, eval_name='eval.json'):
    # eval_name: a comma-separated list of evaluation files, the first one a run has is used (e.g. a re-evaluation of
    # some runs with a wider grid, then the default)
    runs = {}
    for d in sorted(glob.glob(os.path.join(runs_dir, '*'))):
        evs = [os.path.join(d, e) for e in eval_name.split(',') if os.path.exists(os.path.join(d, e))]
        ev, rs = (evs[0] if evs else None), os.path.join(d, 'results.json')
        if not (ev and os.path.exists(rs)):
            continue
        name = os.path.basename(d)
        m = re.match(r'(.+)_s(\d+)(-\d+)?$', name)
        config, seed = (m.group(1), int(m.group(2))) if m else (re.sub(r'-\d+$', '', name), 0)
        runs[name] = {'config': config, 'seed': seed, 'eval': json.load(open(ev)), 'results': json.load(open(rs))}
    return runs


def sel_score(ev, split, lab, key):
    v = [ev[split][lab][n][key] for n in SELECT_N if n in ev[split][lab]]
    return sum(v) / len(v)


def select(runs, baseline='M0_plain'):
    budgets = {}
    for name, r in runs.items():
        ev = r['eval']
        if r['results']['args']['objective'] == 'plain':
            labs = [l for l in ev['tune'] if l.startswith('abs')]
            best = min(labs, key=lambda l: sel_score(ev, 'tune', l, 'same'))
            r['chosen'] = r['free'] = best
            if r['config'] == baseline or r['seed'] not in budgets: # (the budget comes from the baseline config, e.g. not M0_plain_long)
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


COMP_LEVELS = (0.002, 0.005, 0.01, 0.02)


def comp_frontier(runs, configs, k):
    # continual use at matched damage: chains of k files consolidated one after another; the best mean delta_same over
    # all files of the chain (every position) at any step size whose unrelated damage after the chain is at most a level
    lines = [f'| config (k={k}) | ' + ' | '.join(f'unrel after ≤ {l}' for l in COMP_LEVELS) + ' |', '|---|' + '---|' * len(COMP_LEVELS)]
    for c in configs:
        rs = [r for r in runs.values() if r['config'] == c and 'composition' in r['eval']]
        if not rs:
            continue
        cells = []
        for lev in COMP_LEVELS:
            v = []
            for r in rs:
                ok = [d[str(k)] for d in r['eval']['composition'].values() if str(k) in d and d[str(k)]['unrel'] <= lev]
                v.append(min(statistics.mean(d['same_by_steps_ago']) for d in ok) if ok else None)
            cells.append(ms(v) if all(x is not None for x in v) else '')
        lines.append(f'| {c} | ' + ' | '.join(cells) + ' |')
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



LEVELS = (0.0005, 0.001, 0.002, 0.005)


def at_level(pts, lev, key):
    # pts: one grid's points in order of increasing eta. the best delta reachable with delta_unrel <= lev, interpolating
    # linearly (in (unrel, delta)) on the segment where delta_unrel first crosses lev
    best = min((p[key] for p in pts if p['unrel'] <= lev), default=None)
    for p, q in zip(pts, pts[1:]):
        if p['unrel'] <= lev < q['unrel']:
            t = (lev - p['unrel']) / (q['unrel'] - p['unrel'])
            v = p[key] + t * (q[key] - p[key])
            best = v if best is None else min(best, v)
            break
    return best


def frontier(runs, configs, n='4', key='same', split='report'):
    # matched damage: the best delta (same / ident) at delta_unrel <= level, along each step size grid (absolute, and
    # multiples of the trained eta), interpolated between grid points; per seed, then mean +- std. descriptive (on the
    # report files, every model the same way), not a selection
    lines = [f'| config ({key}, n_A={n}) | ' + ' | '.join(f'Δ_unrel ≤ {l:g}' for l in LEVELS) + ' |', '|---|' + '---|' * len(LEVELS)]
    for c in configs:
        rs = [r for r in runs.values() if r['config'] == c]
        if not rs:
            continue
        cells = []
        for lev in LEVELS:
            v = []
            for r in rs:
                ev = r['eval'][split]
                grids = [[ev[l][n] for l in ev if l.startswith(pre) and n in ev[l]] for pre in ('abs', 'x')]
                vals = [at_level(g, lev, key) for g in grids if g]
                vals = [x for x in vals if x is not None]
                if vals:
                    v.append(min(vals))
            cells.append(ms(v) if len(v) == len(rs) else '-')
        lines.append(f'| {c} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--runs_dir', default=os.path.join(SCRATCH, 'continual-context-learning', 'inbatch_runs'))
    p.add_argument('--configs', nargs='*', default=None)
    p.add_argument('--eval', default='eval.json')
    p.add_argument('--baseline', default='M0_plain', help='the plain config whose delta_unrel is the damage budget')
    a = p.parse_args()
    runs = load(a.runs_dir, a.eval)
    budgets = select(runs, a.baseline)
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
    for n in ('1', '4', '16'):
        for key in ('same', 'ident'):
            print(f'\n## Matched damage: best Δ_{key} with Δ_unrel at most a level (report files, n_A = {n}, any step size)\n')
            print(frontier(runs, configs, n, key))
    print('\n## Composition (report files, 4 write windows per file, chosen step size)\n')
    print(composition(runs, configs))
    for k in (4, 16):
        print(f'\n## Composition at matched damage: best mean Δ_same over a chain of {k} files, with the unrelated damage after the chain at most a level\n')
        print(comp_frontier(runs, configs, k))
    print('\n## Every step size (report files)\n')
    print(tradeoff(runs, configs))
