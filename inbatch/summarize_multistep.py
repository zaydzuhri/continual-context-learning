# the tables of the multi-step evaluation (inbatch/multistep.py), from the runs' multistep.json (only reads files):
#   python -m inbatch.summarize_multistep --runs plain_learnedeta_s1 T_M1_file_s1 ...
# matched damage as in summarize.py (report files, interpolated where delta_unrel crosses the level), along every
# trajectory (one per-step size, K = 1 ... 32 steps) and along every K (the per-step sizes)
import os
import glob
import json
import argparse
from .summarize import at_level

SCRATCH = os.environ.get('SCRATCH', '.')
LEVELS = (0.001, 0.005)


def load(runs_dir, names, fname):
    out = {}
    for nm in names:
        ds = sorted(glob.glob(os.path.join(runs_dir, nm + '-*', fname)))
        if ds:
            out[nm] = json.load(open(ds[-1]))
            out[nm]['dir'] = os.path.dirname(ds[-1])
    return out


def points(res, n, max_k=None):
    # the grids: per setting a list over K, and per K a list over the settings (in increasing step size)
    labs = list(res[n])
    ks = [int(k) for k in res[n][labs[0]]]
    ks = [k for k in ks if max_k is None or k <= max_k]
    by_lab = [[res[n][l][str(k)] for k in ks] for l in labs]
    by_k = [[res[n][l][str(k)] for l in labs] for k in ks]
    return by_lab + by_k


def best(res, n, lev, key, max_k=None):
    vals = [at_level(g, lev, key) for g in points(res, n, max_k)]
    vals = [v for v in vals if v is not None]
    return min(vals) if vals else None


def one_step(run_dir, n, lev, key):
    # the one-step reference from the run's single-step evaluation (evaluate.py: a finer and wider grid, up to x4)
    for e in ('eval_lowmult.json', 'eval_lowgrid.json', 'eval.json'):
        path = os.path.join(run_dir, e)
        if os.path.exists(path):
            ev = json.load(open(path))['report']
            grids = [[ev[l][n] for l in ev if l.startswith(pre) and n in ev[l]] for pre in ('abs', 'x')]
            vals = [at_level(g, lev, key) for g in grids if g]
            vals = [v for v in vals if v is not None]
            return min(vals) if vals else None
    return None


def where(res, n, lev, key):
    # the (setting, K) of the best point that is within the damage level (no interpolation)
    pts = [(res[n][l][k][key], l, k) for l in res[n] for k in res[n][l] if res[n][l][k]['unrel'] <= lev]
    return min(pts)[1:] if pts else None


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--runs_dir', default=os.path.join(SCRATCH, 'continual-context-learning', 'inbatch_runs'))
    p.add_argument('--runs', nargs='+', required=True, help='run names without the job id')
    p.add_argument('--file', default='multistep.json')
    p.add_argument('--trajectory', default='x0.25', help='the per-step size whose trajectory is printed')
    a = p.parse_args()
    runs = load(a.runs_dir, a.runs, a.file)
    fmt = lambda v: f'{v:+.4f}' if v is not None else '-'
    for n in ('1', '4'):
        print(f'\n## Matched damage, n_A = {n} (report files): one step against up to 32 steps on the same windows\n')
        head = []
        for lev in LEVELS:
            head += [f'same, 1 step, ≤{lev:g}', f'same, ≤32 steps, ≤{lev:g}', f'ident, 1 step, ≤{lev:g}',
                     f'ident, ≤32 steps, ≤{lev:g}', f'where (≤{lev:g})']
        # (1 step: from the single-step evaluation, whose grid is finer and goes up to 4 times the trained eta)
        print('| run | ' + ' | '.join(head) + ' |')
        print('|---|' + '---|' * len(head))
        for nm, res in runs.items():
            if n not in res:
                continue
            cells = []
            for lev in LEVELS:
                w = where(res, n, lev, 'same')
                one = {key: [v for v in (one_step(res['dir'], n, lev, key), best(res, n, lev, key, 1)) if v is not None]
                       for key in ('same', 'ident')}
                cells += [fmt(min(one['same'], default=None)), fmt(best(res, n, lev, 'same')),
                          fmt(min(one['ident'], default=None)), fmt(best(res, n, lev, 'ident')),
                          f'{w[0]} K{w[1]}' if w else '-']
            print(f'| {nm} | ' + ' | '.join(cells) + ' |')
        print(f'\n## Trajectories, n_A = {n}, per-step size {a.trajectory} (write / same / ident / unrel after K steps)\n')
        for nm, res in runs.items():
            lab = a.trajectory if a.trajectory in res.get(n, {}) else list(res[n])[len(res[n]) // 2]
            tr = res[n][lab]
            print(f'- {nm} ({lab}): ' + ', '.join(f"K{k} {r['write']:+.3f}/{r['same']:+.4f}/{r['ident']:+.3f}/{r['unrel']:+.4f}"
                                                   for k, r in tr.items()))
        print(f'\n## Memorization, n_A = {n}: the lowest write-window loss change within the damage level, and same there\n')
        print('| run | base write loss | ' + ' | '.join(f'write, ≤{l:g} | same there | where' for l in LEVELS) + ' |')
        print('|---|---|' + '---|---|---|' * len(LEVELS))
        for nm, res in runs.items():
            cells = []
            for lev in LEVELS:
                pts = [(res[n][l][k]['write'], res[n][l][k]['same'], l, k) for l in res[n] for k in res[n][l]
                       if res[n][l][k]['unrel'] <= lev]
                if pts:
                    w, s, l, k = min(pts)
                    cells += [f'{w:+.3f}', f'{s:+.4f}', f'{l} K{k}']
                else:
                    cells += ['-', '-', '-']
            print(f"| {nm} | {res[f'base_{n}']['write']:.3f} | " + ' | '.join(cells) + ' |')
