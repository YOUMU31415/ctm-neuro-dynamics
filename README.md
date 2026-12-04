# CTM Neuron Dynamics

Source code for replacing the neuron-level MLP in Continuous Thought Machines with damped oscillators, BRF-inspired adaptation, and activity-dependent input gain. Includes separate SHD spiking-network code.

This repository publishes source code and usage documentation only. Experimental configurations, metrics, logs, figures, reports, datasets, and checkpoints are excluded.

## Structure

- `experiments/neuro_20261202/code/`: CTM core, neuron dynamics, initial training and mechanism scripts.
- `experiments/neuro_20261202_round2/code/`: follow-up neuron variants and training scripts.
- `experiments/neuro_20261202/brf_official/`: upstream BRF spiking-network implementation and MIT license.
- `docs/RUNNING.md`: installation, entry points, and adding benchmarks.

The upstream task implementations include parity, mazes, image classification, QAMNIST, reinforcement learning, and sorting. Inclusion means source availability, not that these tasks were all evaluated with our modified neurons. Specialized CTM classes for RL/QAMNIST/sorting need their own integration before using the replacement neuron.

See [usage and extension guide](docs/RUNNING.md) and [attribution](docs/ATTRIBUTION.md).
