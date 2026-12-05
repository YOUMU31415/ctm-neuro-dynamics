"""Plots/tables for experiment 2 (counterfactual bit flips on parity).

Metrics (see exp2_causal.py):
  S(i) = downstream change rate, over j > i   (a correct sequential algorithm: ~1)
  V(i) = upstream change rate, over j < i     (a correct sequential algorithm: ~0)
  double flip inside/outside = change rate inside / outside [i, k)

Note: S(i) is naturally confounded with where the model's own position accuracy is at
chance (a constant prediction cannot change).  We therefore also report S at fixed early
positions and interpret the decay together with the round-1 position-accuracy profile.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def s_at(r, pos):
    for d in r['single']:
        if d['i'] == pos:
            return d['sensitivity']
    return float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=ROOT / 'experiments/neuro_20261205_three_benchmarks/results')
    args = ap.parse_args()

    data = {L: json.loads((args.out / f'exp2_causal_parity{L}.json').read_text()) for L in (16, 64)}

    path = args.out / 'exp2_causal_table.csv'
    with path.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['length', 'model', 'samples', 'base_accuracy', 'S_i0', 'S_i8', 'S_i16', 'S_i32',
                    'V_mean', 'double_inside', 'double_outside'])
        for L, rows in data.items():
            for r in rows:
                s = r['summary']
                w.writerow([L, r['model'], r['samples'], f"{r['base_accuracy']:.4f}",
                            f"{s_at(r, 0):.3f}", f"{s_at(r, 8):.3f}", f"{s_at(r, 16):.3f}",
                            f"{s_at(r, 32):.3f}", f"{s['upstream_violation_mean']:.4f}",
                            f"{s['double_inside_mean']:.3f}", f"{s['double_outside_mean']:.3f}"])
    print('wrote', path)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    colors = plt.cm.tab10(np.linspace(0, 1, 8))

    for ax, L, ylim in zip(axes, (16, 64), ((0.9, 1.01), (0.0, 0.85))):
        for i, r in enumerate(data[L]):
            xs = [d['i'] for d in r['single']]
            ys = [d['sensitivity'] for d in r['single']]
            ax.plot(xs, ys, marker='o', ms=4, label=r['model'].replace(f'parity{L}_', ''), color=colors[i])
        ax.set_xlabel('flipped position i')
        ax.set_ylabel('S(i): fraction of j > i whose prediction flips')
        ax.set_title(f'parity{L}: propagation of a single-bit flip')
        ax.set_ylim(*ylim)
        ax.grid(alpha=.3)
        ax.legend(fontsize=7)
        vmax = max(r['summary']['upstream_violation_mean'] for r in data[L])
        ax.text(0.02, 0.06, f'upstream violation V(i) ≤ {vmax:.3f}', transform=ax.transAxes, fontsize=8)

    fig.tight_layout()
    fig_path = args.out / 'exp2_causal.png'
    fig.savefig(fig_path, dpi=160)
    print('wrote', fig_path)


if __name__ == '__main__':
    main()
