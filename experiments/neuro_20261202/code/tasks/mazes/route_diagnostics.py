import json
from pathlib import Path
import sys

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[3]))
from official_maze_eval.evaluate import COLORS, MOVES, route_outcomes


def replay(images, actions):
    red = (images == COLORS[2]).all(-1)
    green = (images == COLORS[3]).all(-1)
    walls = (images == COLORS[0]).all(-1)
    b, t, steps = actions.shape
    pos = np.broadcast_to(np.argwhere(red)[:, None, 1:], (b, t, 2)).copy()
    row = np.arange(b)[:, None]
    solved = np.zeros((b, t), dtype=bool)
    illegal = np.zeros((b, t), dtype=np.int16)
    for step in range(steps):
        active = ~solved & (illegal == 0)
        if not active.any():
            break
        nxt = pos + MOVES[actions[:, :, step]]
        valid = ((nxt >= 0) & (nxt < 39)).all(-1)
        y, x = nxt.clip(0, 38).transpose(2, 0, 1)
        legal = valid & ~walls[row, y, x]
        illegal[active & ~legal] = step + 1
        moving = active & legal
        solved |= moving & green[row, y, x]
        pos[moving] = nxt[moving]
    return solved, illegal

def route_batch(inputs, targets, actions, expand_range):
    images = inputs.detach().cpu().numpy().transpose(0, 2, 3, 1)
    if expand_range:
        images = (images + 1) / 2
    images = np.rint(images * 255).astype(np.uint8)
    feasible, _ = route_outcomes(images, targets)
    solved, illegal = replay(images, actions[:, None, :])
    lengths = (targets != 4).sum(axis=1)
    return np.column_stack((lengths, solved[:, 0], illegal[:, 0]))[feasible]


def log_routes(batches, updates, output):
    lengths, solved, illegal = np.concatenate(batches).T
    assert len(lengths) == 391
    row = dict(updates=updates, feasible=len(lengths), solved=int(solved.sum()),
               illegal_count=int((illegal > 0).sum()),
               median_first_illegal=float(np.median(illegal[illegal > 0])) if (illegal > 0).any() else None,
               by_length=[dict(n=int(mask.sum()), solved=int(solved[mask].sum()))
                          for low in range(0, 100, 25) if (mask := (lengths > low) & (lengths <= low+25)).any()])
    with open(output, "a") as f:
        f.write(json.dumps(row) + "\n")
