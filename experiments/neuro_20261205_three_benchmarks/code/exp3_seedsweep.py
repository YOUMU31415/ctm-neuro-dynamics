"""Re-draw the stochastic perturbations over many seeds (error bars for exp 3)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'experiments/neuro_20261202/code'))
from evaluate import load_model
sys.path.insert(0, str(ROOT / 'experiments/neuro_20261202/brf_official'))
sys.path.insert(0, str(ROOT / 'experiments/neuro_20261202/code'))
import neuro_shd as shd

shd.ROOT = ROOT / 'experiments/neuro_20261202'
T = 250
N_SEEDS = 10


def jitter_spikes(x, s, rng):
    out = np.zeros_like(x)
    idx = np.argwhere(x)
    d = np.rint(rng.normal(0, s, size=len(idx))).astype(int)
    t = idx[:, 1] + d
    ok = (t >= 0) & (t < T)
    out[idx[ok, 0], t[ok], idx[ok, 2]] = 1
    return out


def scramble_bins(x, p, rng):
    out = np.array(x, copy=True)
    n = int(round(p * T))
    if n >= 2:
        idx = rng.choice(T, n, replace=False)
        out[:, idx, :] = out[:, rng.permutation(idx), :]
    return out


def main():
    (_, _), (x_test, y_test) = shd.prepare_data()
    x_test = np.asarray(x_test)
    y_test = np.asarray(y_test)
    idxs = np.arange(len(y_test))
    out = {}
    for arm in ['rf', 'brf', 'gain', 'fixed']:
        cfg = json.loads((ROOT / 'weights' / f'shd_{arm}.json').read_text())
        model = load_model(cfg, ROOT / 'weights' / f'shd_{arm}.safetensors', torch.device('cuda')).eval()
        out[arm] = {}
        for seed in range(9000, 9000 + N_SEEDS):
            rng = np.random.default_rng(seed)
            for name, xp in [('scramble10', scramble_bins(x_test, .10, rng)),
                             ('scramble25', scramble_bins(x_test, .25, rng)),
                             ('scramble50', scramble_bins(x_test, .50, rng)),
                             ('jitter4', jitter_spikes(x_test, 4, rng))]:
                r = shd.evaluate(model, xp, y_test, idxs)
                out[arm].setdefault(name, []).append(r['accuracy'])
        print(arm, {k: f'{np.mean(v):.4f}±{np.std(v, ddof=1):.4f}' for k, v in out[arm].items()}, flush=True)
    Path(ROOT / 'experiments/neuro_20261205_three_benchmarks/results/exp3_seedsweep.json').write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
