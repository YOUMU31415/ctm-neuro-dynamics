"""Generate separate, deterministic 15x15 maze PNGs for training smoke tests."""
from collections import deque
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image


def maze(rng):
    rooms = {(y, x) for y in range(1, 15, 2) for x in range(1, 15, 2)}
    start = rng.choice(sorted(rooms))
    stack = [start]
    parent = {start: None}
    image = np.zeros((15, 15, 3), dtype=np.uint8)
    image[start] = 255
    while stack:
        y, x = stack[-1]
        choices = [(y + dy, x + dx) for dy, dx in ((-2, 0), (2, 0), (0, -2), (0, 2))
                   if (y + dy, x + dx) in rooms and (y + dy, x + dx) not in parent]
        if not choices:
            stack.pop()
            continue
        ny, nx = cell = rng.choice(choices)
        parent[cell] = (y, x)
        stack.append(cell)
        image[cell] = image[(y + ny) // 2, (x + nx) // 2] = 255

    paths = []
    for goal in parent:
        path = deque([goal])
        while parent[path[0]] is not None:
            y, x = path[0]
            py, px = parent[y, x]
            path.appendleft(((y + py) // 2, (x + px) // 2))
            path.appendleft((py, px))
        if 5 <= len(path) - 1 <= 50:
            paths.append(path)
    path = rng.choice(paths)
    for cell in path:
        image[cell] = (0, 0, 255)
    image[start] = (255, 0, 0)
    image[path[-1]] = (0, 255, 0)
    return image


if __name__ == "__main__":
    rng = random.Random(6052)
    seen = set()
    for split, count in (("train", 32), ("test", 8)):
        folder = Path(sys.argv[1]) / "small" / split / "0"
        folder.mkdir(parents=True)
        for index in range(count):
            image = maze(rng)
            assert image.tobytes() not in seen
            seen.add(image.tobytes())
            Image.fromarray(image).save(folder / f"{index:03d}.png")
