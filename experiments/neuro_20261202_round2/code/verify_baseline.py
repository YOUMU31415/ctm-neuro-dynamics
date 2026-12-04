"""Compare the reproduced official 39x39 results with the archived predictions."""
import json
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import load_model
import torch

from models.ctm import ContinuousThoughtMachine

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from maze_ood_pilot.evaluate_ood import BASE, HERE, predict, route_outcomes


if __name__ == "__main__":
    device = torch.device(sys.argv[1])
    torch.set_num_threads(2)
    result = Path(sys.argv[2])
    with np.load(BASE / "predictions_5000.npz") as previous, np.load(result / "predictions_5000.npz") as current:
        assert current.files == previous.files
        for field in previous.files:
            np.testing.assert_array_equal(previous[field], current[field], err_msg=field)
    print("PASS: all archived prediction, target, tick and solve arrays match on 5000 official 39x39 cases", flush=True)

    model = ContinuousThoughtMachine(**json.loads((BASE / "config.json").read_text())).to(device).eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, 99, 99, device=device))
    missing, unexpected = load_model(model, str(BASE / "model.safetensors"), strict=True, device=str(device))
    assert not missing and not unexpected
    with np.load(HERE / "generated_39x39.npz") as pairs, np.load(HERE / "predictions.npz") as previous:
        for group in ("tree", "loop"):
            images = pairs[group]
            actions = predict(model, device, images)
            solved, _ = route_outcomes(images, actions)
            np.testing.assert_array_equal(actions, previous[f"{group}_pred"])
            np.testing.assert_array_equal(solved, previous[f"{group}_solved"])
            print(f"PASS {group}: identical actions and {solved.sum()}/{len(solved)} mazes solved", flush=True)
