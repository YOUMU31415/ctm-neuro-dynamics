"""Plots/tables for experiment 3 (SHD temporal-structure perturbations).

Stochastic perturbations (scramble / spike jitter) are averaged over the 10-seed sweep
(exp3_seedsweep.json); deterministic ones (deletion, amplitude, reverse) come from the
single run (exp3_shd_perturb.json).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
LABEL = {'clean': 'clean', 'shift1': 'shift 1 bin', 'shift4': 'shift 4 bins',
         'tjitter1': 'spike jitter σ=1', 'tjitter2': 'spike jitter σ=2', 'tjitter4': 'spike jitter σ=4',
         'scramble10': 'scramble 10%', 'scramble25': 'scramble 25%', 'scramble50': 'scramble 50%',
         'scramble100': 'scramble 100%', 'reverse': 'time reverse',
         'amplitude050': 'amplitude 0.5×', 'amplitude150': 'amplitude 1.5×',
         'deletion20': 'deletion 20%', 'deletion50': 'deletion 50%'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--main', type=Path, default=ROOT / 'experiments/neuro_20261205_three_benchmarks/results/exp3_shd_perturb.json')
    ap.add_argument('--sweep', type=Path, default=ROOT / 'experiments/neuro_20261205_three_benchmarks/results/exp3_seedsweep.json')
    ap.add_argument('--out', type=Path, default=ROOT / 'experiments/neuro_20261205_three_benchmarks/results')
    args = ap.parse_args()

    rows = json.loads(args.main.read_text())
    sweep = json.loads(args.sweep.read_text())
    models = [r['model'].replace('shd_', '') for r in rows]
    clean = {r['model'].replace('shd_', ''): r['conditions']['clean']['accuracy'] for r in rows}

    # table with single-run values + sweep mean/sd for stochastic conditions
    path = args.out / 'exp3_shd_table.csv'
    with path.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['condition'] + sum([[f'{m}_acc', f'{m}_drop_pp', f'{m}_spikes'] for m in models], []))
        for c in ['clean', 'shift1', 'shift4', 'tjitter1', 'tjitter2', 'tjitter4',
                  'scramble10', 'scramble25', 'scramble50', 'scramble100', 'reverse',
                  'amplitude050', 'amplitude150', 'deletion20', 'deletion50']:
            line = [LABEL[c]]
            for r in rows:
                m = r['model'].replace('shd_', '')
                d = r['conditions'][c]
                if c in sweep.get(m, {}):
                    v = sweep[m][c]
                    line += [f"{np.mean(v):.4f}±{np.std(v, ddof=1):.4f}",
                             f"{100 * (np.mean(v) - clean[m]):+.1f}",
                             f"{d['spikes_per_example']:.0f}"]
                else:
                    line += [f"{d['accuracy']:.4f}", f"{d['drop_pp']:+.1f}", f"{d['spikes_per_example']:.0f}"]
            w.writerow(line)
    print('wrote', path)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = plt.cm.tab10(np.linspace(0, 1, len(models)))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    # (a) timing noise: single-run curve sigma 0..4
    ax = axes[0]
    xs = [0, 1, 2, 4]
    names = ['clean', 'tjitter1', 'tjitter2', 'tjitter4']
    for i, r in enumerate(rows):
        ax.plot(xs, [r['conditions'][n]['accuracy'] for n in names], marker='o',
                label=models[i], color=colors[i])
    ax.set_xlabel('per-spike jitter σ (bins, 1 bin = 4 ms)')
    ax.set_ylabel('test accuracy')
    ax.set_title('SHD: timing noise (spike count preserved)')
    ax.grid(alpha=.3); ax.legend(fontsize=8); ax.set_ylim(0, 1)

    # (b) order destruction: mean ± sd over 10 perturbation seeds
    ax = axes[1]
    show = ['scramble10', 'scramble25', 'scramble50']
    x = np.arange(len(show)); width = 0.8 / len(models)
    for i, m in enumerate(models):
        means = [np.mean(sweep[m][c]) for c in show]
        sds = [np.std(sweep[m][c], ddof=1) for c in show]
        ax.bar(x + i * width - 0.4 + width / 2, means, width=width, yerr=sds,
               capsize=3, label=m, color=colors[i])
    ax.set_xticks(x); ax.set_xticklabels(['scramble 10%', 'scramble 25%', 'scramble 50%'])
    ax.set_ylabel('test accuracy (mean ± sd over 10 draws)')
    ax.set_title('SHD: destroying temporal order')
    ax.grid(alpha=.3, axis='y'); ax.legend(fontsize=8); ax.set_ylim(0, 1)
    ax.axhline(0.9125, ls=':', lw=1, color='k')

    # (c) reference perturbations
    ax = axes[2]
    show = ['clean', 'deletion20', 'deletion50', 'amplitude050', 'amplitude150']
    x = np.arange(len(show)); width = 0.8 / len(rows)
    for i, r in enumerate(rows):
        ax.bar(x + i * width - 0.4 + width / 2, [r['conditions'][c]['accuracy'] for c in show],
               width=width, label=models[i], color=colors[i])
    ax.set_xticks(x); ax.set_xticklabels([LABEL[c] for c in show], rotation=20, ha='right', fontsize=8)
    ax.set_ylabel('test accuracy'); ax.set_title('SHD: reference perturbations (round 1/2)')
    ax.grid(alpha=.3, axis='y'); ax.legend(fontsize=8); ax.set_ylim(0, 1)

    fig.tight_layout()
    fig_path = args.out / 'exp3_shd_perturb.png'
    fig.savefig(fig_path, dpi=160)
    print('wrote', fig_path)


if __name__ == '__main__':
    main()
