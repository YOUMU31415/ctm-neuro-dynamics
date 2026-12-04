"""Train-calibrated BRF-to-oscillator export; validation only, no optimization."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from neuro_followup import Data, build_model, evaluate

root = Path(__file__).resolve().parents[1]
out = root / 'results/oscillator_conversion_v2'
original = root.parent / 'neuro_20261202/results/parity_brf/best.pt'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def models():
    selected = torch.load(original, map_location='cuda', weights_only=False)
    brf, _, digest = build_model(64, 'brf')
    assert digest == selected['config']['common_initial_sha256']
    brf.load_state_dict(selected['model'], strict=True)
    oscillator, _, _ = build_model(64, 'oscillator')
    return selected, brf.eval(), oscillator.eval()


def convert():
    out.mkdir(exist_ok=False)
    before = sha(original)
    selected, brf, oscillator = models()
    intervention = json.loads((root / 'results/intervention_v2/metrics.json').read_text())
    assert before == intervention['checkpoint_sha256']
    profiles = np.load(root / 'results/intervention_v2/profiles.npz')
    q = torch.from_numpy(profiles['matched_neuron_q'].reshape(512)).cuda()
    damping = torch.exp(-0.1 * q)
    state = {key: value.clone() for key, value in selected['model'].items()}
    key = 'trace_processor.radius_logit'
    probability = state[key].sigmoid() * damping
    assert ((probability > 0) & (probability < 1)).all()
    state[key] = torch.logit(probability)
    oscillator.load_state_dict(state, strict=True)
    probe = json.loads((root/'results/oscillator_conversion/rounding_probe.json').read_text())
    assert probe['identical_repeat_max_abs'] == 0
    assert probe['cpu_float64_cell_25tick_max_abs'] < 1e-12
    for expected_coefficient, actual_coefficient in zip(brf.trace_processor.coefficients(), oscillator.trace_processor.coefficients()):
        torch.testing.assert_close(actual_coefficient, expected_coefficient*damping, rtol=1e-6, atol=1e-7)
    assert not oscillator.trace_processor.brf
    assert oscillator.trace_processor.initial_state(torch.zeros(1,512,device='cuda'))[2] is None
    for key, value in selected['model'].items():
        if key != 'trace_processor.radius_logit':
            assert torch.equal(value, oscillator.state_dict()[key])

    data = Data(64)
    baseline = evaluate(brf, *data.validation)
    assert baseline == intervention['results']['original']

    def force_constant(module, args):
        drive, history, coefficients = args
        return drive, (history[0], history[1], q.expand_as(history[0])), coefficients

    hook = brf.trace_processor.register_forward_pre_hook(force_constant)
    try:
        with torch.no_grad():
            expected, expected_certainty, _ = brf(data.validation[0][:128].cuda())
            actual, actual_certainty, _ = oscillator(data.validation[0][:128].cuda())
        assert torch.isfinite(actual).all() and torch.isfinite(actual_certainty).all()
    finally:
        hook.remove()
    exported_result = evaluate(oscillator, *data.validation)
    fixed_result = intervention['results']['constant_neuron_damping']
    assert sha(original) == before
    metadata = dict(source_checkpoint_sha256=before, source_step=selected['progress'],
                    calibration=intervention['calibration'],
                    formula='rho_export = rho_trained * mean_training(exp(-0.1*q)) per neuron',
                    changed_weight='trace_processor.radius_logit only',
                    source_model='BRF-inspired CTM', exported_model='pure oscillator CTM',
                    training_updates=0, test_evaluated=False,
                    dataset='unchanged round1 validation: 2048 examples',
                    validation=dict(original=baseline, fixed_damping=fixed_result, exported=exported_result),
                    equivalence=dict(samples=128, all_ticks=25,
                                     logits_max_abs=float((actual-expected).abs().max()),
                                     certainty_max_abs=float((actual_certainty-expected_certainty).abs().max()),
                                     all_tick_argmax_disagreement_fraction=float((actual.reshape(128,64,2,25).argmax(2)!=expected.reshape(128,64,2,25).argmax(2)).float().mean()),
                                     rounding_probe=probe,
                                     note='Algebraic equivalence verified on CPU float64 cells; float32 coefficient rounding is amplified by CTM recurrence. Exported validation metrics are measured directly, not assumed equal.'),
                    script_sha256=sha(Path(__file__)),
                    parameters=sum(p.numel() for p in oscillator.parameters()),
                    scope='Post-training approximation; demonstrates a reachable oscillator solution, not training-from-scratch superiority.')
    torch.save(dict(model=oscillator.state_dict(), source_config=selected['config'],
                    conversion=metadata), out/'converted.pt')
    metadata['exported_checkpoint'] = dict(bytes=(out/'converted.pt').stat().st_size,
                                          sha256=sha(out/'converted.pt'))
    reloaded = torch.load(out/'converted.pt', map_location='cuda', weights_only=False)
    oscillator.load_state_dict(reloaded['model'], strict=True)
    with torch.no_grad():
        restored, restored_certainty, _ = oscillator(data.validation[0][:128].cuda())
    assert torch.equal(restored, actual) and torch.equal(restored_certainty, actual_certainty)
    (out/'metrics.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata), flush=True)


def benchmark():
    assert (root/'results/pipeline.exit').read_text().strip() == '0'
    metadata = json.loads((out/'metrics.json').read_text())
    assert 'latency' not in metadata
    assert sha(original) == metadata['source_checkpoint_sha256']
    assert sha(out/'converted.pt') == metadata['exported_checkpoint']['sha256']
    _, brf, oscillator = models()
    oscillator.load_state_dict(torch.load(out/'converted.pt',map_location='cuda',weights_only=False)['model'])
    x = Data(64).validation[0][:128].cuda()
    observations = dict(original=[], exported=[])
    with torch.no_grad():
        for _ in range(10):
            brf(x); oscillator(x)
        torch.cuda.synchronize()
        for repeat in range(30):
            pairs = [('original',brf),('exported',oscillator)]
            if repeat % 2: pairs.reverse()
            for name, model in pairs:
                torch.cuda.synchronize()
                started = time.perf_counter()
                model(x)
                torch.cuda.synchronize()
                observations[name].append(1000*(time.perf_counter()-started))
    metadata['latency'] = dict(batch=128, ticks=25, warmup_pairs=10, alternating_repeats=30,
                               device=torch.cuda.get_device_name(),
                               protocol='Synchronized wall time per model forward, resident input, no backward, after the seven training runs finished.',
                               milliseconds=observations,
                               median_ms={key:float(np.median(value)) for key,value in observations.items()})
    metadata['latency']['speedup'] = metadata['latency']['median_ms']['original']/metadata['latency']['median_ms']['exported']
    temporary=out/'metrics.tmp'
    temporary.write_text(json.dumps(metadata,indent=2)+'\n');temporary.replace(out/'metrics.json')
    print(json.dumps(metadata['latency']),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--benchmark',action='store_true')
    args=parser.parse_args();torch.set_num_threads(2)
    if args.benchmark: benchmark()
    else: convert()
