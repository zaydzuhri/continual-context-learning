# the curves of docs/IN_BATCH_LEARNING_RESULTS.md, from the runs' eval files (needs matplotlib; the repo venv doesn't have it,
# ~/CODE/lm_playground/.venv does):
#   python -m inbatch.plots [--eval eval2.json] [--configs M0_plain M1_file ...] [--out docs/figures] [--prefix inbatch]
# 1. <prefix>_tradeoff.png: delta_same and delta_ident vs delta_unrel along the absolute step size grid (the same etas for
#    every model), n_A = 1, 4, 16 (mean over seeds)
# 2. <prefix>_by_n.png: delta_same and delta_ident vs n_A at matched damage (delta_unrel <= 0.002, interpolated, as in
#    summarize.frontier), and retention: delta_same of each file of a chain of 16 by steps ago, at one shared absolute
#    step size (--retention_setting)
import os
import argparse
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from inbatch.summarize import load, select, at_level, SCRATCH

NS = ('1', '2', '4', '8', '16')
LEVEL = 0.002


def mean_std(v):
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)


def tradeoff(ax, runs, configs, n, key):
    for c in configs:
        rs = [r for r in runs.values() if r['config'] == c]
        if not rs:
            continue
        labs = [l for l in rs[0]['eval']['report'] if l.startswith('abs') and n in rs[0]['eval']['report'][l]]
        u = [statistics.mean([r['eval']['report'][l][n]['unrel'] for r in rs]) for l in labs]
        s = [statistics.mean([r['eval']['report'][l][n][key] for r in rs]) for l in labs]
        # drop the overshooting end of the grid (it only stretches the y axis)
        u, s = zip(*[(x, y) for x, y in zip(u, s) if x <= 0.03])
        ax.plot(u, s, marker='o', ms=3, label=f'{c} ({len(rs)})')
    ax.set_xscale('symlog', linthresh=1e-4)
    ax.set_xlim(-1e-4, 0.03)
    ax.set_xlabel(f'Δ_unrel (n_A={n})')
    ax.set_ylabel(f'Δ_{key} (n_A={n})')
    ax.axhline(0, color='gray', lw=0.5)


def matched(ax, runs, configs, key):
    for c in configs:
        rs = [r for r in runs.values() if r['config'] == c]
        if not rs:
            continue
        ms_, ss_ = [], []
        for n in NS:
            v = []
            for r in rs:
                ev = r['eval']['report']
                grids = [[ev[l][n] for l in ev if l.startswith(pre) and n in ev[l]] for pre in ('abs', 'x')]
                vals = [x for x in (at_level(g, LEVEL, key) for g in grids if g) if x is not None]
                v.append(min(vals))
            m, s = mean_std(v)
            ms_.append(m)
            ss_.append(s)
        ax.errorbar([int(n) for n in NS], ms_, yerr=ss_, marker='o', capsize=3, label=c)
    ax.set_xscale('log', base=2)
    ax.set_xlabel('n_A (write windows of the file)')
    ax.set_ylabel(f'Δ_{key} at Δ_unrel ≤ {LEVEL:g}')
    ax.axhline(0, color='gray', lw=0.5)


def retention(ax, runs, configs, setting, k='16'):
    for c in configs:
        rs = [r for r in runs.values() if r['config'] == c and k in r['eval']['composition'][setting]]
        if not rs:
            continue
        per = [r['eval']['composition'][setting][k]['same_by_steps_ago'] for r in rs]
        # bins of steps ago (16 chains per position is noisy: the files differ)
        bins = [b for b in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16)) if b[0] < len(per[0])]
        m, s = zip(*[mean_std([statistics.mean(p[lo:hi]) for p in per]) for lo, hi in bins])
        ax.errorbar(range(len(bins)), m, yerr=s, marker='o', capsize=3, label=c)
        ax.set_xticks(range(len(bins)), [f'{lo}' if hi == lo + 1 else f'{lo}-{hi - 1}' for lo, hi in bins])
    ax.set_xlabel(f'steps ago (chains of {k} files, 4 write windows each)')
    ax.set_ylabel(f'Δ_same, η = {setting[3:]}')
    ax.axhline(0, color='gray', lw=0.5)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--runs_dir', default=os.path.join(SCRATCH, 'continual-context-learning', 'inbatch_runs'))
    p.add_argument('--configs', nargs='*', default=None)
    p.add_argument('--eval', default='eval.json')
    p.add_argument('--out', default='docs/figures')
    p.add_argument('--prefix', default='inbatch')
    p.add_argument('--retention_setting', default='abs0.2')
    a = p.parse_args()
    runs = load(a.runs_dir, a.eval)
    select(runs)
    configs = a.configs or sorted({r['config'] for r in runs.values()})
    os.makedirs(a.out, exist_ok=True)
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for i, key in enumerate(('same', 'ident')):
        for j, n in enumerate(('1', '4', '16')):
            tradeoff(axs[i, j], runs, configs, n, key)
    axs[0, 0].legend(fontsize=8)
    top = max(float(l[3:]) for r in runs.values() if r['config'] in configs for l in r['eval']['report'] if l.startswith('abs'))
    fig.suptitle('one SGD step on the plastic MLPs (report files): gain on the file vs damage to unrelated text, '
                 f'absolute step sizes 0.003 ... {top:g} (Δ_unrel ≤ 0.03)')
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f'{a.prefix}_tradeoff.png'), dpi=110)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    matched(axs[0], runs, configs, 'same')
    matched(axs[1], runs, configs, 'ident')
    retention(axs[2], runs, configs, a.retention_setting)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f'{a.prefix}_by_n.png'), dpi=110)
    print('wrote', a.out)
