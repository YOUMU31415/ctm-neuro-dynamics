# CTM Neuron Dynamics

Source code for replacing the neuron-level MLP in Continuous Thought Machines with damped oscillators, BRF-inspired adaptation, and activity-dependent input gain. Includes separate SHD spiking-network code.

This repository publishes source code, selected tensor-only model weights, minimal evaluation configurations, and usage documentation. Experiment logs, result tables, figures, reports, datasets, and optimizer states are excluded.

## Structure

- `experiments/neuro_20261202/code/`: CTM core, neuron dynamics, initial training and mechanism scripts.
- `experiments/neuro_20261202_round2/code/`: follow-up neuron variants and training scripts.
- `experiments/neuro_20261202/brf_official/`: upstream BRF spiking-network implementation and MIT license.
- `docs/RUNNING.md`: installation, entry points, and adding benchmarks.
- `weights/`: 15 validation-selected checkpoints in safetensors format, matching configurations, and SHA-256 manifest.
- `scripts/evaluate.py`: standalone evaluation without training.

## Evaluate a trained model

Install the dependencies and a compatible PyTorch/torchvision build, then run:

```bash
python scripts/evaluate.py --model parity16_oscillator --device cuda
python scripts/evaluate.py --model parity64_brf --device cuda
```

Parity test inputs are generated deterministically. SHD requires the official dataset separately. See [evaluation instructions](docs/EVALUATION.md) for model IDs, data preparation, CPU/GPU support, and perturbation evaluation. These weights belong to their original tasks; new benchmarks usually require training or fine-tuning.

The upstream task implementations include parity, mazes, image classification, QAMNIST, reinforcement learning, and sorting. Inclusion means source availability, not that these tasks were all evaluated with our modified neurons. Specialized CTM classes for RL/QAMNIST/sorting need their own integration before using the replacement neuron.

See [usage and extension guide](docs/RUNNING.md) and [attribution](docs/ATTRIBUTION.md).
