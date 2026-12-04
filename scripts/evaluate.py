"""Evaluate a published checkpoint without running training."""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/neuro_20261202_round2/code'))
from models.ctm import ContinuousThoughtMachine
from models.recurrent_neuron import RecurrentNeuron
from neuro_followup import FeedbackNeuron, Data


def load_model(config, weights, device):
    torch.manual_seed(412)
    np.random.seed(412)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(412)
    state = load_file(str(weights), device=str(device))
    arm = config['arm']
    if config['task'] == 'parity':
        cfg = config['model']
        # Preserve the original construction order, including synchronization pairs.
        model = ContinuousThoughtMachine(**cfg).to(device).eval()
        with torch.no_grad():
            model(torch.ones(1, config['length'], device=device))
        if arm != 'mlp':
            if arm in ('brf_detached', 'brf_adaptive'):
                neuron = FeedbackNeuron(cfg['d_model'], adaptive=arm == 'brf_adaptive', detached=arm == 'brf_detached')
            else:
                neuron = RecurrentNeuron(cfg['d_model'], True, gain_alpha=2.0 if arm == 'gain' else 0.0, brf=arm == 'brf')
            model.trace_processor = neuron.to(device)
            model.register_parameter('start_trace', None)
    else:
        if device.type != 'cuda':
            raise ValueError('The original SHD evaluator requires a CUDA/HIP GPU')
        first = ROOT / 'experiments/neuro_20261202'
        sys.path.insert(0, str(first / 'code'))
        sys.path.insert(0, str(first / 'brf_official'))
        import neuro_shd as shd
        if arm == 'rf':
            base = shd.SimpleVanillaRFRNN(**config['kwargs'])
        else:
            base = shd.SimpleResRNN(**config['kwargs'])
            if arm in ('gain', 'fixed'):
                base.hidden = shd.GainRF(base.hidden, adaptive=arm == 'gain', fixed_gain=config['fixed_gain'] or .75)
        model = torch.jit.script(base.to(device))
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.no_grad()
def evaluate(config, model, device, split, shd_root, deletion):
    if config['task'] == 'parity':
        if deletion:
            raise ValueError('--deletion is only supported for SHD')
        data = Data(config['length'])
        x, y = getattr(data, split)
        counts = torch.zeros(config['length'], device=device)
        exact = 0
        ticks = config['model']['iterations']
        for start in range(0, len(x), 128):
            inputs, targets = x[start:start+128].to(device), y[start:start+128].to(device)
            prediction, certainty, _ = model(inputs)
            labels = prediction.reshape(len(inputs), config['length'], 2, ticks).argmax(2)
            chosen = certainty[:, 1].argmax(1)
            correct = labels[torch.arange(len(inputs), device=device), :, chosen] == targets
            counts += correct.sum(0)
            exact += int(correct.all(1).sum())
        position = (counts / len(x)).cpu().tolist()
        return dict(samples=len(x), accuracy=sum(position)/len(position), exact=exact/len(x), position=position)
    if shd_root is None:
        raise ValueError('SHD requires --shd-root DIR with official archives in DIR/data/')
    import neuro_shd as shd
    shd.ROOT = shd_root.resolve()
    (x, y), (xt, yt) = shd.prepare_data()
    if split == 'test':
        # Match the original validation-before-test TorchScript execution order.
        validation_indices = np.random.default_rng(412).permutation(len(y))[7341:]
        shd.evaluate(model, x, y, validation_indices)
        x, y = xt, yt
        indices = np.arange(len(yt))
    else:
        indices = np.random.default_rng(412).permutation(len(y))[7341:]
    return dict(samples=len(indices), **shd.evaluate(model, x, y, indices, deletion))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='Model ID listed in weights/manifest.json')
    parser.add_argument('--weights-dir', type=Path, default=ROOT / 'weights')
    parser.add_argument('--split', choices=['test', 'validation'], default='test')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--shd-root', type=Path)
    parser.add_argument('--deletion', type=float, choices=[0.0, 0.2, 0.5], default=0.0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    manifest = json.loads((args.weights_dir / 'manifest.json').read_text(encoding='utf-8'))
    if args.model not in manifest['models']:
        parser.error('Unknown model; choose: ' + ', '.join(manifest['models']))
    entry = manifest['models'][args.model]
    weights = args.weights_dir / entry['weights']
    config_path = args.weights_dir / entry['config']
    for path, expected in [(weights, entry['sha256']), (config_path, entry['config_sha256'])]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Checksum mismatch: {path.name}')
    config = json.loads(config_path.read_text(encoding='utf-8'))
    device = torch.device(args.device)
    with contextlib.redirect_stdout(sys.stderr):
        model = load_model(config, weights, device)
        result = evaluate(config, model, device, args.split, args.shd_root, args.deletion)
    print(json.dumps(dict(model=args.model, split=args.split, deletion=args.deletion, **result)))


if __name__ == '__main__':
    main()
