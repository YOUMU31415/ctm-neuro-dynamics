# Evaluate published weights

## Contents

`weights/manifest.json` lists the exported model tensors, minimal model configurations, file checksums, and the SHA-256 of each original validation-selected checkpoint. The safetensors files contain parameters and buffers only. Each exported tensor was compared with the original checkpoint before publication. Optimizer state, training logs, measured results, and datasets are not distributed.

| Task | Model IDs |
|---|---|
| Parity16 | `parity16_mlp`, `parity16_oscillator`, `parity16_brf`, `parity16_brf_detached`, `parity16_brf_adaptive` |
| Parity64 | `parity64_mlp`, `parity64_oscillator`, `parity64_brf`, `parity64_gain`, `parity64_brf_detached`, `parity64_brf_adaptive` |
| SHD | `shd_rf`, `shd_brf`, `shd_gain`, `shd_fixed` |

There are no maze weights in this release. The converted oscillator from the separate calibration experiment is also not included.

For the main comparisons, start with 8 checkpoints: MLP / oscillator / BRF for each Parity length, and RF / BRF for SHD. The remaining 7 checkpoints are feedback-gradient, learnable-adaptation, or input-gain ablations. Every file is the selected best model for a different run; intermediate and latest checkpoints are excluded.

## Environment and commands

Use Python 3.11 and a compatible PyTorch/torchvision build; install `requirements.txt`, including `safetensors`. Original evaluation used PyTorch 2.7.1 with torchvision 0.22.0 on a HIP GPU. HIP also uses the `cuda` device name in PyTorch.

```bash
python scripts/evaluate.py --model parity16_mlp --device cuda
python scripts/evaluate.py --model parity16_oscillator --device cuda
python scripts/evaluate.py --model parity16_brf --device cuda
python scripts/evaluate.py --model parity64_brf --split validation --device cuda
```

The evaluator checks weight/configuration hashes, reconstructs the model, loads tensors with `strict=True`, and prints a JSON result to stdout. It never trains or changes the weights. Redirect stdout to a local file if desired; generated result files are ignored by Git. CTM initialization messages go to stderr.

`--device cpu` is implemented for Parity; full validation was performed on the original GPU platform. Other hardware or PyTorch versions may introduce numerical differences. SHD currently uses the original GPU evaluator and requires `--device cuda`.

## Parity protocol

Both lengths use 25 internal ticks. The target is the cumulative count of negative input values modulo 2. Predictions are taken from the tick with maximum model certainty, rather than automatically taking the last tick.

- Parity16: enumerate all 65,536 input IDs, permute with NumPy seed 412, and split into 52,428 training / 6,554 validation / 6,554 test examples. IDs map to bits in least-significant-first order.
- Parity64: deterministic random validation/test batches use seeds 6052/6053 and contain 2,048/4,096 examples.
- `accuracy` averages correctness across all positions; `exact` requires every position in a sample to be correct. `position` reports the per-position breakdown.

The inputs are available to CTM attention throughout the internal ticks. These checkpoints are not an external streaming model, and separate training at each length is not length-generalization evaluation.

## SHD protocol

Download the official archives from https://zenkelab.org/datasets/shd/ and arrange them as:

```text
YOUR_SHD_ROOT/data/shd_train.h5.gz
YOUR_SHD_ROOT/data/shd_test.h5.gz
```

```bash
python scripts/evaluate.py --model shd_rf --device cuda --shd-root YOUR_SHD_ROOT
python scripts/evaluate.py --model shd_brf --device cuda --shd-root YOUR_SHD_ROOT
python scripts/evaluate.py --model shd_brf --device cuda --shd-root YOUR_SHD_ROOT --deletion 0.5
```

Both archives are required by the existing preparation routine, even for test evaluation. It checks the official archive MD5 values and generates local preprocessing caches under `YOUR_SHD_ROOT/data`. Preserve the original 4 ms bin boundaries, event-time dtype handling, reversed channel order, and exclusion of unit zero. Changing these changes the evaluated input.

The official test split has 2,264 samples. Validation uses the last 815 indices of the training-set permutation with seed 412. Classification averages output logits over time. Hidden spikes are counted per sample. `--deletion` accepts 0, 0.2, or 0.5 and uses the original seeded event-mask protocol. A fresh TorchScript model is evaluated under `no_grad` for every invocation. Before test evaluation, the script runs the original validation pass to reproduce TorchScript profiling/warmup order; skipping that pass can slightly change spike counts even with identical weights.

## Different benchmarks

These checkpoints are trained for the tasks above. To evaluate a new benchmark, first determine whether its input representation and output labels match. Usually a new backbone/output head and training or fine-tuning are required; simply loading Parity or SHD weights does not establish performance on another task.
