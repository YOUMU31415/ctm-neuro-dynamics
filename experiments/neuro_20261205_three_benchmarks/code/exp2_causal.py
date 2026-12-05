"""Experiment 2: single-/double-bit counterfactual intervention on parity checkpoints.

Question
--------
CTM paper section 8.1 claims "The CTM learns a sequential algorithm."  The paper's
evidence is the training-time accuracy-vs-position curve (Figure 19), not a causal test.
Here we intervene on the *input* and test whether the trained model behaves like a
sequential prefix-parity algorithm.

Definitions (cumulative parity: target_j = parity of bits 0..j)
---------------------------------------------------------------
  flip bit i          -> target parity flips for every j >= i, stays for j < i
  flip bits i and k   -> target parity flips only for i <= j < k

For every sample we keep the tick chosen on the unperturbed input (max certainty), then
score the *pattern* of prediction changes against theory:

  C1(i)     = mean_j [ pred2[j] == pred1[j] XOR (j >= i) ]     1.0 = perfect sequential algorithm
  S(i)      = change rate over j >  i                          (expected ~1)
  V(i)      = change rate over j <  i                          (expected ~0)
  C2(i,k)   = mean_j [ pred2[j] == pred1[j] XOR (i <= j < k) ]
  inside/outside change rates for the double flip              (expected ~1 / ~0)

No training, no new data: inputs come from neuro_followup.Data (deterministic splits),
the checkpoints are the published ones.

Usage
-----
  python exp2_causal.py --length 64 --samples 1024
  python exp2_causal.py --length 16 --samples 2048 --arms mlp brf
"""
import argparse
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


@torch.no_grad()
def forward_labels(model, x, batch=128):
    """Per-position labels (B, L) at each sample's max-certainty tick, plus that tick."""
    outs = []
    for s in range(0, len(x), batch):
        pred, cert, _ = model(x[s:s + batch])
        B, _, T = pred.shape
        L = pred.shape[1] // 2
        labels = pred.reshape(B, L, 2, T).argmax(2)          # (B, L, T)
        chosen = cert[:, 1].argmax(1)                        # (B,)
        picked = labels[torch.arange(B, device=labels.device), :, chosen]  # (B, L)
        outs.append((picked.cpu(), chosen.cpu()))
    return torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs])


def theoretical_flip(length, lo, hi):
    """Boolean mask of positions whose cumulative parity flips when bits in [lo, hi) flip."""
    return torch.arange(length) >= lo if hi is None else \
        ((torch.arange(length) >= lo) & (torch.arange(length) < hi))


@torch.no_grad()
def run_arm(model_id, length, n_samples, positions, n_pairs, seed):
    cfg = json.loads((ROOT / 'weights' / f'{model_id}.json').read_text())
    model = load_model(cfg, ROOT / 'weights' / f'{model_id}.safetensors', torch.device('cuda'))
    model.eval()

    x, y = Data(length).test
    x, y = x[:n_samples].cuda(), y[:n_samples].cuda()
    base, chosen = forward_labels(model, x)
    base_acc = (base == y.cpu()).float().mean().item()
    base_exact = (base == y.cpu()).all(1).float().mean().item()

    rng = np.random.default_rng(seed)
    single = []
    for i in positions:
        xi = x.clone()
        xi[:, i] *= -1
        lab, _ = forward_labels(model, xi)
        changed = (lab != base)
        expected = theoretical_flip(length, i, None).unsqueeze(0)   # (1, L)
        consistency = (lab == base ^ expected).float().mean().item()
        downstream = changed[:, i + 1:].float().mean().item() if i + 1 < length else float('nan')
        upstream = changed[:, :i].float().mean().item() if i > 0 else float('nan')
        single.append(dict(i=int(i), consistency=consistency, sensitivity=downstream,
                           upstream_violation=upstream,
                           self_change=changed[:, i].float().mean().item()))

    all_pairs = [(i, k) for a, i in enumerate(positions) for k in positions[a + 1:]]
    if n_pairs and len(all_pairs) > n_pairs:
        pick = rng.choice(len(all_pairs), n_pairs, replace=False)
        all_pairs = [all_pairs[p] for p in pick]
    pairs = []
    for i, k in all_pairs:
        x2 = x.clone()
        x2[:, i] *= -1
        x2[:, k] *= -1
        lab, _ = forward_labels(model, x2)
        changed = (lab != base)
        mask = theoretical_flip(length, i, k)                        # (L,)
        consistency = (lab == base ^ mask.unsqueeze(0)).float().mean().item()
        pairs.append(dict(i=int(i), k=int(k), consistency=consistency,
                          inside=changed[:, i:k].float().mean().item(),
                          outside=changed[:, torch.cat([torch.arange(0, i), torch.arange(k, length)])].float().mean().item()
                          if (i > 0 or k < length) else float('nan')))

    s = dict(
        consistency_mean=float(np.mean([r['consistency'] for r in single])),
        sensitivity_mean=float(np.nanmean([r['sensitivity'] for r in single])),
        upstream_violation_mean=float(np.nanmean([r['upstream_violation'] for r in single])),
        self_change_mean=float(np.mean([r['self_change'] for r in single])),
        double_consistency_mean=float(np.mean([r['consistency'] for r in pairs])) if pairs else float('nan'),
        double_inside_mean=float(np.mean([r['inside'] for r in pairs])) if pairs else float('nan'),
        double_outside_mean=float(np.mean([r['outside'] for r in pairs])) if pairs else float('nan'),
    )
    return dict(model=model_id, length=length, samples=int(len(x)),
                base_accuracy=base_acc, base_exact=base_exact,
                positions=positions, single=single, pairs=pairs, summary=s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--length', type=int, choices=[16, 64], default=64)
    ap.add_argument('--samples', type=int, default=1024)
    ap.add_argument('--arms', nargs='*', default=None)
    ap.add_argument('--positions', type=int, nargs='*', default=None)
    ap.add_argument('--pairs', type=int, default=32, help='random double-flip pairs (0 = all)')
    ap.add_argument('--seed', type=int, default=412)
    ap.add_argument('--out', type=Path, default=ROOT / 'experiments/neuro_20261205_three_benchmarks/results')
    args = ap.parse_args()

    arms = args.arms or ARMS[args.length]
    positions = args.positions or [i for i in [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48, 56, 63]
                                   if i < args.length]
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for arm in arms:
        mid = f'parity{args.length}_{arm}'
        r = run_arm(mid, args.length, args.samples, positions, args.pairs, args.seed)
        results.append(r)
        s = r['summary']
        print(f"{arm:14s} acc={r['base_accuracy']:.4f} exact={r['base_exact']:.4f} "
              f"C1={s['consistency_mean']:.3f} S={s['sensitivity_mean']:.3f} "
              f"V={s['upstream_violation_mean']:.3f} C2={s['double_consistency_mean']:.3f} "
              f"in/out={s['double_inside_mean']:.3f}/{s['double_outside_mean']:.3f}", flush=True)
    path = args.out / f'exp2_causal_parity{args.length}.json'
    path.write_text(json.dumps(results, indent=2))
    print('wrote', path)


if __name__ == '__main__':
    main()
