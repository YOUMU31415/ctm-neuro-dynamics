"""Experiment 1: halting / early-stopping analysis on the parity checkpoints.

The CTM has no learned halting: it always runs all T=25 ticks and certainty is used
*post hoc* to pick a tick.  The paper's "adaptive compute" is threshold-based truncation
(CTM section 3.1, Fig. 2/3): "By halting the internal ticks when an acceptable internal
threshold is met, a form of adaptive compute can be utilized."

One forward pass per model suffices: predictions and certainty are emitted at every tick,
and tick t's output is causal (identical to running only t ticks).

Measured per model
------------------
  * position / exact accuracy by tick
  * t90 = first tick reaching 90% of the model's tick-25 position accuracy
  * max-certainty selected-tick distribution (the protocol used in the reports)
  * risk-coverage of threshold halting: halt at the first tick whose certainty >= tau,
    for a grid of tau; report coverage, accuracy at the halt tick and mean ticks used
  * operating points at coverage 50% / 80% / 95%

Note: certainty is 1 - normalised entropy averaged over the sequence positions.  On
parity64 the maximum certainty is ~0.34, so the paper's absolute thresholds (0.5/0.8/0.95)
are unreachable there; the coverage-based view is the comparable one.

Outputs: per-arm JSON, one combined JSON, a summary CSV, and a 2x2 figure.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'experiments/neuro_20261202_round2/code'))

from evaluate import load_model  # noqa: E402
from neuro_followup import Data   # noqa: E402

ARMS = {64: ['mlp', 'oscillator', 'brf', 'brf_detached', 'brf_adaptive', 'gain'],
        16: ['mlp', 'oscillator', 'brf', 'brf_detached', 'brf_adaptive']}
COVERAGE_TARGETS = [0.5, 0.8, 0.95]


@torch.no_grad()
def collect(model, x, y, batch=128):
    labels_all, conf_all = [], []
    for s in range(0, len(x), batch):
        pred, cert, _ = model(x[s:s + batch])
        B, _, T = pred.shape
        L = pred.shape[1] // 2
        labels_all.append(pred.reshape(B, L, 2, T).argmax(2).cpu())   # (B, L, T)
        conf_all.append(cert[:, 1].cpu())                             # (B, T)
    labels = torch.cat(labels_all)
    conf = torch.cat(conf_all).numpy()
    y = y.cpu()
    correct = (labels == y.unsqueeze(-1)).float()                     # (B, L, T)
    pos_acc = correct.mean(1).numpy()                                 # (B, T)
    position = correct.mean(0).mean(0).numpy()                        # (T,)
    exact = correct.all(1).float().mean(0).numpy()                    # (T,)
    return position, exact, conf, pos_acc


def halt_index(conf, tau):
    """1-based first tick with certainty >= tau; T+1 when never reached."""
    hit = conf >= tau
    first = np.where(hit.any(1), hit.argmax(1) + 1, conf.shape[1] + 1)
    return first, hit.any(1)


def risk_coverage(conf, pos_acc, n_grid=101):
    cmax = conf.max(1)
    qs = np.linspace(0, 1, n_grid)
    taus = np.quantile(cmax, qs)
    rows = []
    for tau in np.unique(taus):
        first, reached = halt_index(conf, tau)
        idx = np.clip(first - 1, 0, conf.shape[1] - 1)
        rows.append(dict(tau=float(tau),
                         coverage=float(reached.mean()),
                         accuracy=float(pos_acc[np.arange(len(pos_acc)), idx][reached].mean()) if reached.any() else float('nan'),
                         mean_ticks=float(first[reached].mean()) if reached.any() else float('nan')))
    return rows


def operating_point(conf, pos_acc, target):
    tau = float(np.quantile(conf.max(1), 1 - target))
    first, reached = halt_index(conf, tau)
    idx = np.clip(first - 1, 0, conf.shape[1] - 1)
    return dict(coverage=float(reached.mean()), tau=tau,
                mean_ticks=float(first[reached].mean()) if reached.any() else float('nan'),
                accuracy=float(pos_acc[np.arange(len(pos_acc)), idx][reached].mean()) if reached.any() else float('nan'))


def t90(position):
    idx = np.where(position >= 0.9 * position[-1])[0]
    return int(idx[0]) + 1 if len(idx) else None


def run(length, arm, outdir):
    mid = f'parity{length}_{arm}'
    cfg = json.loads((ROOT / 'weights' / f'{mid}.json').read_text())
    model = load_model(cfg, ROOT / 'weights' / f'{mid}.safetensors', torch.device('cuda')).eval()
    x, y = Data(length).test
    x, y = x.cuda(), y.cuda()
    position, exact, conf, pos_acc = collect(model, x, y)
    T = len(position)
    selected = conf.argmax(1)
    out = dict(
        model=mid, length=length, samples=int(len(x)), ticks=T,
        position_accuracy=position.tolist(), exact_accuracy=exact.tolist(),
        accuracy_tick25=float(position[-1]),
        accuracy_at_ticks={t: float(position[t - 1]) for t in (5, 10, 15, 20, 25) if t <= T},
        accuracy_max_certainty=float(pos_acc[np.arange(len(pos_acc)), selected].mean()),
        t90=t90(position),
        selected_tick_median=float(np.median(selected) + 1),
        selected_tick_p10=float(np.percentile(selected, 10) + 1),
        selected_tick_p90=float(np.percentile(selected, 90) + 1),
        certainty_max_median=float(np.median(conf.max(1))),
        certainty_max_p99=float(np.percentile(conf.max(1), 99)),
        operating_points=[operating_point(conf, pos_acc, c) for c in COVERAGE_TARGETS],
        risk_coverage=risk_coverage(conf, pos_acc),
    )
    (outdir / f'exp1_halt_parity{length}_{arm}.json').write_text(json.dumps(out, indent=2))
    ops = ' | '.join(f"cov{int(c*100)}: {d['mean_ticks']:.1f}t acc{d['accuracy']:.3f}"
                     for c, d in zip(COVERAGE_TARGETS, out['operating_points']))
    print(f"{mid:24s} acc@25={out['accuracy_tick25']:.4f} acc_sel={out['accuracy_max_certainty']:.4f} "
          f"t90={out['t90']:>2} certmax_med={out['certainty_max_median']:.3f} | {ops}", flush=True)
    return out


def plot(all_rows, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for col, length in enumerate([16, 64]):
        rows = [r for r in all_rows if r['length'] == length]
        ax = axes[0, col]
        for i, r in enumerate(rows):
            ax.plot(np.arange(1, r['ticks'] + 1), r['position_accuracy'],
                    label=r['model'].replace(f'parity{length}_', ''), color=colors[i])
        ax.set_xlabel('internal tick'); ax.set_ylabel('position accuracy')
        ax.set_title(f'parity{length}: accuracy vs tick', fontsize=10); ax.grid(alpha=.3); ax.legend(fontsize=7)

        ax = axes[1, col]
        for i, r in enumerate(rows):
            rc = [d for d in r['risk_coverage'] if d['coverage'] >= 0.02 and d['mean_ticks'] == d['mean_ticks']]
            ax.plot([d['mean_ticks'] for d in rc], [d['accuracy'] for d in rc],
                    label=r['model'].replace(f'parity{length}_', ''), color=colors[i])
            full = [d for d in r['risk_coverage'] if abs(d['coverage'] - 1.0) < 1e-9][0]
            ax.scatter([full['mean_ticks']], [full['accuracy']], marker='*', s=110, color=colors[i],
                       edgecolor='k', linewidth=.4, zorder=6)
            ax.scatter([r['ticks']], [r['accuracy_max_certainty']], color=colors[i], s=18, zorder=5)
        ax.set_xlabel('mean internal ticks used (halt at certainty threshold)')
        ax.set_ylabel('accuracy at halt tick')
        ax.set_title(f'parity{length}: frontier (star = coverage 100%, dot = 25 ticks)', fontsize=10)
        ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout()
    path = outdir / 'exp1_halting.png'
    fig.savefig(path, dpi=160)
    print('wrote', path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lengths', type=int, nargs='*', default=[16, 64])
    ap.add_argument('--arms', nargs='*', default=None)
    ap.add_argument('--out', type=Path, default=ROOT / 'experiments/neuro_20261205_three_benchmarks/results')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for length in args.lengths:
        for arm in (args.arms or ARMS[length]):
            rows.append(run(length, arm, args.out))
    (args.out / 'exp1_halt_all.json').write_text(json.dumps(rows, indent=2))

    with (args.out / 'exp1_halt_summary.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'length', 'acc_tick25', 'acc_max_certainty', 't90',
                    'certmax_median', 'sel_tick_median',
                    'cov50_ticks', 'cov50_acc', 'cov80_ticks', 'cov80_acc',
                    'cov95_ticks', 'cov95_acc', 'cov100_ticks', 'cov100_acc'])
        for r in rows:
            ops = r['operating_points']
            full = [d for d in r['risk_coverage'] if abs(d['coverage'] - 1.0) < 1e-9][0]
            w.writerow([r['model'], r['length'], f"{r['accuracy_tick25']:.4f}",
                        f"{r['accuracy_max_certainty']:.4f}", r['t90'],
                        f"{r['certainty_max_median']:.3f}", f"{r['selected_tick_median']:.0f}",
                        f"{ops[0]['mean_ticks']:.1f}", f"{ops[0]['accuracy']:.4f}",
                        f"{ops[1]['mean_ticks']:.1f}", f"{ops[1]['accuracy']:.4f}",
                        f"{ops[2]['mean_ticks']:.1f}", f"{ops[2]['accuracy']:.4f}",
                        f"{full['mean_ticks']:.1f}", f"{full['accuracy']:.4f}"])
    print('wrote', args.out / 'exp1_halt_summary.csv')
    plot(rows, args.out)


if __name__ == '__main__':
    main()
