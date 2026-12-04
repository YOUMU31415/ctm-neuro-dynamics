"""Evaluate a final trained CTM on the frozen 39x39 tree/loop pairs."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from tasks.mazes.analysis.run import _load_ctm_model

sys.path.append(str(Path(__file__).resolve().parents[3]))
from maze_ood_pilot.evaluate_ood import HERE, predict, route_outcomes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = checkpoint["args"]
    assert checkpoint["iteration"] + 1 == cfg.training_iterations
    assert not cfg.expand_range and (cfg.iterations, cfg.maze_route_length) == (75, 100)
    model = _load_ctm_model(args.checkpoint, device)
    results = {"updates": cfg.training_iterations, "seed": cfg.seed,
               "dynamics": cfg.neuron_dynamics, "gain_alpha": cfg.gain_alpha}
    outputs = {}
    with np.load(HERE / "generated_39x39.npz") as pairs:
        for group in ("tree", "loop"):
            images = pairs[group]
            actions = predict(model, device, images)
            solved, _ = route_outcomes(images, actions)
            outputs[f"{group}_actions"] = actions
            outputs[f"{group}_solved"] = solved
            results[f"{group}_solved"] = int(solved.sum())
        tree, loop = outputs["tree_solved"], outputs["loop_solved"]
        results.update(pairs=len(tree), both_solved=int((tree & loop).sum()),
                       tree_only=int((tree & ~loop).sum()), loop_only=int((~tree & loop).sum()))
    with args.checkpoint.with_name("paired_predictions.npz").open("xb") as file:
        np.savez_compressed(file, **outputs)
    with args.checkpoint.with_name("paired_metrics.json").open("x") as file:
        json.dump(results, file, indent=2)
        file.write("\n")
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
