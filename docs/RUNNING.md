# Running and extending the source

## Environment

Use Python 3.11 and a compatible PyTorch / torchvision pair for your hardware. Install PyTorch separately, then `python -m pip install -r requirements.txt`. GPU experiment drivers use the torch.cuda API (also used by HIP builds). CPU-only operation of those drivers is not implemented. The model itself can be moved to CPU for a separately written small forward/backward check.

## Existing entry points

Run task modules from `experiments/neuro_20261202_round2/code/` so `models` and `utils` can be imported:

```bash
python -m tasks.image_classification.train --help
python -m tasks.mazes.train --help
python -m tasks.parity.train --help
python -m tasks.qamnist.train --help
python -m tasks.rl.train --help
python -m tasks.sort.train --help
```

These commands require the corresponding optional dependencies from requirements.txt. Download the dataset for the chosen task separately; paths and CLI options are defined in its training script. Source files retain their original task APIs.

## Which neuron variants are available?

The main `models.ctm.ContinuousThoughtMachine` constructor accepts:

```python
# Add these keywords to your existing CTM constructor configuration:
neuron_dynamics = 'oscillator'  # mlp / leak / oscillator / brf / brf_trace
gain_alpha = 0.0               # optional input gain, only with oscillator
brf_reset = 0.1                # smooth reset strength for BRF variants
```

The maze training CLI already forwards these options. Other upstream training CLIs may still instantiate the default MLP: add parser options and pass them into the constructor explicitly. Verify the constructed model's `trace_processor` before comparing runs.

`neuro_followup.py` additionally defines `FeedbackNeuron` for detached-feedback and learnable-adaptation variants. These are experiment-specific wrappers, not extra values accepted by the base CTM constructor. Reuse that class explicitly when integrating them into a new task.

Specialized classes in `ctm_rl.py`, `ctm_qamnist.py`, and `ctm_sort.py` have their own neuron update paths. They do not automatically acquire this replacement because the main CTM class was changed. Treat these as extension starting points, not ready-made BRF benchmarks.

## Add a benchmark

1. Implement or select a Dataset/DataLoader with documented input/target shapes and train/validation/test splits.
2. Choose a backbone and positional encoding supported in `models/constants.py`, or implement the feature adapter expected by `models/ctm.py`.
3. Set `out_dims` and `prediction_reshaper` for the new target; select the corresponding loss and metrics. Parity-specific losses cannot be reused for arbitrary classification.
4. Pass the neuron variant to the actual model constructor used by your training script. Keep shared settings fixed for comparisons.
5. Run one forward/backward batch first, then verify checkpoint save/reload and evaluation before full training.

CTM ticks are internal computation steps. A sequence task needs an explicit decision about whether the entire input is visible to attention or arrives incrementally; this implementation is not automatically a streaming model.

## Local outputs and data

Work in a fresh copy when using `neuro_train.py`, `neuro_followup.py`, or `neuro_shd.py`, since these scripts write local results. SHD also requires the `brf_official` directory beside `code` and official SHD archives in `data`. The fixed-gain SHD run depends on a preceding dynamic-gain run.

The published safetensors checkpoints and minimal evaluation configurations are supported by `scripts/evaluate.py`; see EVALUATION.md. Older diagnostic/conversion scripts expect the original training checkpoint format, including metadata, and cannot directly consume these tensor-only files. Experiment outputs and optimizer states remain excluded.

## Validation scope

Publication checks parse all Python files and audit the file inventory. No new benchmark was trained during publication, and the newly included upstream task entry points have not been executed in this environment. Their performance and compatibility with replacement neurons remain to be checked per task.
