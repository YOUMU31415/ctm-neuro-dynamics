"""Experiment 3: temporal-structure perturbations of the SHD spiking networks.

Motivation
----------
The BRF paper (App. A.10 "Noise robustness") probes quantization, input Gaussian noise,
spike deletion and synaptic noise -- on S-MNIST.  Round 1 of this project did spike
deletion, round 2 did input-strength scaling.  Neither separates *how many* spikes arrive
from *when* they arrive.  The mechanism claim under test ("resonating membrane dynamics
can extract frequency patterns within the time domain", BRF abstract) predicts that
destroying temporal order while preserving spike counts hurts in a way that is not
explained by spike loss alone.

Perturbations (applied to the binned test input, never to the model)
  clean
  shift{s}   s in {1,4} bins: whole sample circularly shifted (global-latency control)
  tjitter{s} s in {1,2,4} bins: every spike displaced independently by N(0, s)
  scramble{p} p in {0.1,0.25,0.5,1.0}: permute a random p fraction of the 250 time bins
             (one permutation shared across channels -> per-bin cross-channel pattern and
             total spike count preserved, temporal order destroyed)
  reverse    time axis reversed
  amplitude  0.5x / 1.5x (float input; reference for the round-2 strength sweep)
  deletion   20% / 50% (built-in evaluator; reference for round 1)

The clean row must reproduce the round-1 test accuracies (rf 90.77, brf 90.15,
gain 89.84, fixed 91.25) -- the pipeline sanity check.

Usage
  python exp3_shd_perturb.py --models rf brf gain fixed
"""
import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'experiments/neuro_20261202/code'))

from evaluate import load_model          # noqa: E402  (also sets up sys.path)
# force the round-1 SHD module (the round-2 copy has no brf_official next to it)
sys.path.insert(0, str(ROOT / 'experiments/neuro_20261202/brf_official'))
sys.path.insert(0, str(ROOT / 'experiments/neuro_20261202/code'))
import neuro_shd as shd                  # noqa: E402

shd.ROOT = ROOT / 'experiments/neuro_20261202'
T = 250


def shift_samples(x, s, rng):
    """Circularly shift every whole sample (global latency change)."""
    out = np.empty_like(x)
    deltas = np.clip(np.rint(rng.normal(0, s, size=len(x))).astype(int), -T + 1, T - 1)
    for i, d in enumerate(deltas):
        out[i] = np.roll(x[i], d, axis=0)
    return out


def jitter_spikes(x, s, rng):
    """Displace every spike independently by N(0, s) bins."""
    out = np.zeros_like(x)
    idx = np.argwhere(x)                                  # (n, 3): sample, time, channel
    d = np.rint(rng.normal(0, s, size=len(idx))).astype(int)
    t = idx[:, 1] + d
    ok = (t >= 0) & (t < T)
    out[idx[ok, 0], t[ok], idx[ok, 2]] = 1
    return out


def scramble_bins(x, p, rng):
    """Permute a random p-fraction of time bins (one permutation shared across channels)."""
    out = np.array(x, copy=True)
    n = int(round(p * T))
    if n >= 2:
        idx = rng.choice(T, n, replace=False)
        out[:, idx, :] = out[:, rng.permutation(idx), :]
    return out


def build_conditions(x_test, rng):
    return [
        ('clean', lambda: x_test, 0.0),
        ('shift1', lambda: shift_samples(x_test, 1, rng), 0.0),
        ('shift4', lambda: shift_samples(x_test, 4, rng), 0.0),
        ('tjitter1', lambda: jitter_spikes(x_test, 1, rng), 0.0),
        ('tjitter2', lambda: jitter_spikes(x_test, 2, rng), 0.0),
        ('tjitter4', lambda: jitter_spikes(x_test, 4, rng), 0.0),
        ('scramble10', lambda: scramble_bins(x_test, 0.10, rng), 0.0),
        ('scramble25', lambda: scramble_bins(x_test, 0.25, rng), 0.0),
        ('scramble50', lambda: scramble_bins(x_test, 0.50, rng), 0.0),
        ('scramble100', lambda: scramble_bins(x_test, 1.00, rng), 0.0),
        ('reverse', lambda: np.ascontiguousarray(x_test[:, ::-1, :]), 0.0),
        ('amplitude050', lambda: x_test.astype(np.float32) * 0.5, 0.0),
        ('amplitude150', lambda: x_test.astype(np.float32) * 1.5, 0.0),
        ('deletion20', lambda: x_test, 0.2),
        ('deletion50', lambda: x_test, 0.5),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='*', default=['rf', 'brf', 'gain', 'fixed'])
    ap.add_argument('--seed', type=int, default=412)
    ap.add_argument('--out', type=Path, default=ROOT / 'experiments/neuro_20261205_three_benchmarks/results')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    (_, _), (x_test, y_test) = shd.prepare_data()
    x_test = np.asarray(x_test)
    y_test = np.asarray(y_test)
    indices = np.arange(len(y_test))
    print(f'test samples: {len(indices)}  shape {x_test.shape}', flush=True)

    rng = np.random.default_rng(args.seed)
    conds = build_conditions(x_test, rng)

    results = []
    for arm in args.models:
        cfg = json.loads((ROOT / 'weights' / f'shd_{arm}.json').read_text())
        model = load_model(cfg, ROOT / 'weights' / f'shd_{arm}.safetensors', torch.device('cuda'))
        model.eval()
        row = dict(model=f'shd_{arm}', conditions={})
        for name, factory, deletion in conds:
            xp = factory()
            r = shd.evaluate(model, xp, y_test, indices, deletion=deletion)
            row['conditions'][name] = dict(accuracy=r['accuracy'], loss=r['loss'],
                                           spikes_per_example=r['spikes_per_example'],
                                           deletion=deletion)
            print(f"{arm:6s} {name:12s} acc={r['accuracy']:.4f} loss={r['loss']:.4f} "
                  f"spikes={r['spikes_per_example']:.0f}", flush=True)
            if xp is not x_test:
                del xp
            gc.collect()
        base = row['conditions']['clean']['accuracy']
        for d in row['conditions'].values():
            d['drop_pp'] = 100.0 * (d['accuracy'] - base)
        results.append(row)

    path = args.out / 'exp3_shd_perturb.json'
    path.write_text(json.dumps(results, indent=2))
    print('wrote', path)
    print('sanity (round-1 clean):', '; '.join(f"{r['model']}={r['conditions']['clean']['accuracy']:.4f}"
                                               for r in results))


if __name__ == '__main__':
    main()
